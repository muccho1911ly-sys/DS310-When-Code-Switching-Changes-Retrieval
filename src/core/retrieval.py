#!/usr/bin/env python3
"""T03 exact MaxSim baseline on a deterministic H02 pilot collection.

Input: H02 queries.csv, documents.csv, qrels.csv (schema TR03).
Output: baseline_run.csv (four columns), runs.csv (run_id added), index,
        run_metadata.json, index_config.json, stage_metrics.csv,
        baseline_checks.json. No FAISS single-vector substitution.

Use `--model jina` / `colbertv2` in the main Python environment; `colbertx`
uses T02's separate PLAID-X Python 3.11 worker. Models are sequential.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from model_loader import CHECKPOINTS
from encode_query import vector_list, tensor_to_numpy


def utc():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def write_csv(path, columns, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def read_csv(path, required):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Missing input: {path}')
    with path.open(encoding='utf-8-sig', newline='') as f:
        r = csv.DictReader(f)
        if not r.fieldnames or not set(required).issubset(r.fieldnames):
            raise ValueError(f'{path.name}: missing columns {set(required) - set(r.fieldnames or [])}')
        return list(r)


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while b := f.read(2**20):
            h.update(b)
    return h.hexdigest()


def seed_sort(s):
    raw = str(s).lstrip('s')
    return (0, int(raw)) if raw.isdigit() else (1, raw)


def doc_sort(s):
    s = str(s)
    return (0, int(s)) if s.isdigit() else (1, s)


def load_pilot(args):
    """Choose fixed original queries, add all their main positives, fill negatives.

    This is a qrels-enriched *pilot subcorpus*; not full-corpus evaluation.
    """
    root = Path(args.data_dir)
    paths = {name: root / f'{name}.csv' for name in ('queries', 'documents', 'qrels')}
    qs = read_csv(paths['queries'], ('query_id', 'seed_id', 'lang', 'text', 'query_type'))
    ds = read_csv(paths['documents'], ('doc_id', 'lang', 'text'))
    rs = read_csv(paths['qrels'], ('seed_id', 'pid', 'relevance'))
    docs = {}
    for row in ds:
        if row['lang'] != args.lang or not row['text'].strip():
            continue
        d = row['doc_id'].strip()
        if d in docs:
            raise ValueError(f'Duplicate (doc_id,lang): ({d},{args.lang})')
        docs[d] = row['text']
    if not docs:
        raise ValueError(f'No documents for lang={args.lang}')
    rels = {}
    for r in rs:
        if r.get('pid_status', 'main') != 'main' or float(r['relevance']) <= 0:
            continue
        rels.setdefault(r['seed_id'], set()).add(r['pid'])
    original = {}
    for q in qs:
        if q['lang'] == args.lang and q['query_type'] == 'original' and q['text'].strip():
            if q['seed_id'] in original:
                raise ValueError(f'Duplicate query for seed/language {q["seed_id"]}/{args.lang}')
            original[q['seed_id']] = q
    eligible = sorted((s for s in original if rels.get(s) and rels[s].intersection(docs)), key=seed_sort)
    if not eligible:
        raise ValueError('No eligible qrels-positive pilot queries for selected corpus')
    rng = random.Random(args.seed)
    if args.seed_ids_file is not None:
        manifest = read_csv(args.seed_ids_file, ('seed_id',))
        requested = [str(r['seed_id']).strip() for r in manifest]
        if not requested or len(requested) != len(set(requested)):
            raise ValueError('Seed manifest is empty or has duplicates')
        missing = set(requested) - set(eligible)
        if missing:
            raise ValueError(f'Seed manifest has {len(missing)} ineligible seeds: {sorted(missing)[:8]}')
        seeds = sorted(requested, key=seed_sort)
    elif args.n_seeds > 0:
        seeds = sorted(rng.sample(eligible, min(args.n_seeds, len(eligible))), key=seed_sort)
    else:
        seeds = eligible
    positives = set().union(*(rels[s].intersection(docs) for s in seeds))
    if args.n_docs and len(positives) > args.n_docs:
        raise ValueError(f'n-docs={args.n_docs} smaller than {len(positives)} required positives. Increase --n-docs.')
    if args.n_docs:
        pool = sorted(set(docs) - positives, key=doc_sort)
        rng_docs = random.Random(args.seed + 971)
        extra = rng_docs.sample(pool, min(len(pool), args.n_docs - len(positives)))
        selected_docids = sorted(positives.union(extra), key=doc_sort)
    else:
        selected_docids = sorted(docs, key=doc_sort)
    selected_qs = [original[s] for s in seeds]
    if len({q['query_id'] for q in selected_qs}) != len(selected_qs):
        raise ValueError('query_id values are not unique')
    chosen = [(pid, docs[pid]) for pid in selected_docids]
    h = hashlib.sha256()
    for did, txt in chosen:
        h.update(did.encode()); h.update(b'\0'); h.update(txt.encode('utf-8')); h.update(b'\n')
    hashes = {key: file_sha256(value) for key, value in paths.items()}
    return selected_qs, chosen, seeds, rels, hashes, h.hexdigest()


class StageMonitor:
    """Process RSS sampler + torch allocation peaks, per stage (not nvidia-smi global)."""
    def __init__(self, phase, metrics, extra=None):
        self.phase, self.metrics = phase, metrics
        self.extra = extra or {}

    def __enter__(self):
        import psutil
        import torch
        self.torch = torch
        self.proc = psutil.Process()
        self.stop = threading.Event()
        self.peak_rss = self.proc.memory_info().rss
        def sample():
            while not self.stop.wait(0.07):
                try:
                    self.peak_rss = max(self.peak_rss, self.proc.memory_info().rss)
                except Exception:
                    break
        self.thread = threading.Thread(target=sample, daemon=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self.t0 = time.perf_counter()
        self.thread.start()
        return self

    def __exit__(self, typ, value, trace):
        self.stop.set(); self.thread.join(timeout=2)
        if self.torch.cuda.is_available():
            self.torch.cuda.synchronize()
        self.peak_rss = max(self.peak_rss, self.proc.memory_info().rss)
        row = dict(phase=self.phase, wall_seconds=round(time.perf_counter() - self.t0, 5),
                   peak_process_rss_mib=round(self.peak_rss / 2**20, 3),
                   peak_gpu_allocated_mib=round(self.torch.cuda.max_memory_allocated() / 2**20, 3)
                      if self.torch.cuda.is_available() else '',
                   peak_gpu_reserved_mib=round(self.torch.cuda.max_memory_reserved() / 2**20, 3)
                      if self.torch.cuda.is_available() else '',
                   success=typ is None)
        row.update(self.extra)
        self.metrics.append(row)


def canonical_mats(value, count, model, for_doc=False):
    """Return list of 2-D scoring matrices; preserve native scaling.
    Filter zero *document* padding only, retain T02 query expansion vectors.
    """
    mats = vector_list(value, count)
    output = []
    for mat in mats:
        mat = np.asarray(mat, dtype=np.float32)
        if not np.isfinite(mat).all() or mat.shape[1] != 128:
            raise ValueError(f'{model} invalid scoring vectors shape={mat.shape}')
        if for_doc:
            mat = mat[np.linalg.norm(mat, axis=1) > 1e-8]
        if not len(mat):
            raise ValueError(f'{model} produced empty document matrix')
        output.append(mat)
    return output


def create_model(name, device):
    import torch
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available. Change Colab runtime to T4 GPU.')
    real_device = ('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device
    if name == 'colbertx':
        from model_loader import verify_ninja_for_colbertx
        verify_ninja_for_colbertx()
        from colbert.infra import ColBERTConfig
        from colbert.modeling.checkpoint import Checkpoint
        model = Checkpoint(CHECKPOINTS[name], colbert_config=ColBERTConfig()).to(real_device).eval()
    else:
        from model_loader import load_model
        model = load_model(name, real_device)
    return model, real_device


def encode_docs(model, model_name, texts):
    import torch
    with torch.inference_mode():
        if model_name == 'colbertx':
            # keep_dims=False removes document padding/skiplisted tokens.
            # PLAID-X Checkpoint.doc() cannot call .cpu() on the list returned
            # when keep_dims=False. Keep embeddings as tensors here; T02
            # vector_list() converts each tensor to a CPU numpy array.
            result = model.docFromText(texts, bsize=len(texts), keep_dims=False, to_cpu=False)
            if isinstance(result, tuple):
                result = result[0]
        else:
            result = model.encode_document(texts, batch_size=len(texts), show_progress_bar=False)
    return canonical_mats(result, len(texts), model_name, for_doc=True)


def encode_queries(model, model_name, texts):
    import torch
    with torch.inference_mode():
        if model_name == 'colbertx':
            value = model.queryFromText(texts, bsize=len(texts), to_cpu=True)
        else:
            value = model.encode_query(texts, batch_size=len(texts), show_progress_bar=False)
    return canonical_mats(value, len(texts), model_name)


def build_index(model, name, documents, index_dir, dtype, batch_size, metrics, fingerprint):
    index_dir.mkdir(parents=True, exist_ok=True)
    tmp_file = index_dir / 'doc_vectors.tmp'
    offsets = []
    stored_dtype = np.dtype('float32' if dtype == 'float32' else 'float16')
    count = 0
    token_count = 0
    with StageMonitor('document_encoding_and_indexing', metrics, {'n_docs': len(documents)}):
        try:
            with tmp_file.open('wb') as w:
                for i in range(0, len(documents), batch_size):
                    chunk = documents[i:i + batch_size]
                    mats = encode_docs(model, name, [txt for _, txt in chunk])
                    for (did, _), a in zip(chunk, mats):
                        length = int(a.shape[0])
                        if length <= 0:
                            raise ValueError('Empty document after document-side padding removal')
                        a.astype(stored_dtype, copy=False).tofile(w)
                        offsets.append({'doc_id': did, 'offset': count, 'length': length})
                        count += length
                        token_count += length
                    print(f'[index] {min(i+batch_size,len(documents))}/{len(documents)} docs', flush=True)
            tmp_file.replace(index_dir / 'doc_vectors.bin')
        except BaseException:
            tmp_file.unlink(missing_ok=True)
            raise
    index_meta = {'model': name, 'checkpoint': CHECKPOINTS[name], 'corpus_fingerprint': fingerprint,
                  'dtype': dtype, 'dim': 128, 'n_docs': len(offsets), 'n_doc_vectors': token_count,
                  'doc_vectors_file': 'doc_vectors.bin', 'doc_embeddings': offsets,
                  'scoring': 'exact_maxsim_dot', 'document_padding': 'excluded'}
    write_json(index_dir / 'index_manifest.json', index_meta)
    if (index_dir / 'doc_vectors.bin').stat().st_size != count * 128 * stored_dtype.itemsize:
        raise AssertionError('Corrupted index byte size')
    return index_meta


def open_index(index_dir):
    meta = json.loads((index_dir / 'index_manifest.json').read_text(encoding='utf-8'))
    fp = index_dir / meta['doc_vectors_file']
    dtype = np.dtype(meta['dtype'])
    expected = meta['n_doc_vectors'] * meta['dim'] * dtype.itemsize
    if fp.stat().st_size != expected:
        raise ValueError('Index file truncated')
    arr = np.memmap(fp, dtype=dtype, mode='r', shape=(meta['n_doc_vectors'], meta['dim']))
    return meta, arr


def score_chunk(query, matrices, device='cpu'):
    """Exact MaxSim: sum_i max_j q_i dot d_j. Exclude doc padding only."""
    import torch
    if not matrices:
        return np.asarray([], dtype=np.float64)
    doc_len = max(len(m) for m in matrices)
    if doc_len < 1:
        raise ValueError('No document vectors')
    dim = query.shape[1]
    docs = np.zeros((len(matrices), doc_len, dim), dtype=np.float32)
    lengths = []
    for i, a in enumerate(matrices):
        docs[i, :len(a)] = a
        lengths.append(len(a))
    with torch.inference_mode():
        D = torch.from_numpy(docs).to(device)
        Q = torch.from_numpy(np.ascontiguousarray(query.T)).to(device)
        # bmm: [B,T,D] @ [B,D,Lq] -> [B,T,Lq]
        score = torch.bmm(D, Q.unsqueeze(0).expand(len(matrices), -1, -1))
        masks = torch.arange(doc_len, device=device)[None, :] >= torch.tensor(lengths, device=device)[:, None]
        score = score.masked_fill(masks.unsqueeze(-1), -torch.inf)
        sums = score.max(dim=1).values.sum(dim=1)
        return sums.detach().float().cpu().numpy().astype(np.float64)


def score_queries(query_mats, index_meta, memmap, top_k, batch_size, device):
    doc_infos = index_meta['doc_embeddings']
    ranked = []
    for q in query_mats:
        scores = []
        for i in range(0, len(doc_infos), batch_size):
            info = doc_infos[i:i + batch_size]
            batch = [np.asarray(memmap[d['offset']:d['offset'] + d['length']], dtype=np.float32) for d in info]
            values = score_chunk(q, batch, device)
            scores.extend((x['doc_id'], float(s)) for x, s in zip(info, values))
        if len(scores) != len(doc_infos) or not all(np.isfinite(x[1]) for x in scores):
            raise RuntimeError('Non-finite score or incomplete candidate list')
        ranked.append(sorted(scores, key=lambda r: (-r[1], doc_sort(r[0])))[:top_k])
    return ranked


def capture_environment(args, device):
    import torch
    import psutil
    return {'time_utc': utc(), 'python': platform.python_version(), 'platform': platform.platform(),
            'torch': torch.__version__, 'numpy': np.__version__, 'psutil': psutil.__version__,
            'device': device, 'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            'gpu_total_mib': round(torch.cuda.get_device_properties(0).total_memory/2**20, 2) if torch.cuda.is_available() else None,
            'available_host_ram_mib': round(psutil.virtual_memory().available/2**20, 2),
            'host_ram_total_mib': round(psutil.virtual_memory().total/2**20, 2),
            'seed': args.seed}


def real_run(args):
    import torch
    if args.seed < 0 or args.n_docs < 0 or args.n_seeds < 0 or args.top_k < 1:
        raise ValueError('Invalid nonnegative sizes or top_k')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = False
    queries, docs, seeds, rels, hashes, fingerprint = load_pilot(args)
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    index_dir = args.index_dir.resolve() if args.index_dir is not None else out / 'index'
    run_id = args.run_id or f't03_{args.model}_{args.lang}_seed{args.seed}_d{len(docs)}_q{len(queries)}'
    print(f'[T03] model={args.model}, corpus_lang={args.lang}, n_docs={len(docs)}, n_queries={len(queries)}, run_id={run_id}', flush=True)
    metrics = []
    with StageMonitor('model_loading', metrics):
        model, device = create_model(args.model, args.device)
    environment = capture_environment(args, device)
    meta_path = index_dir / 'index_manifest.json'
    actually_reused = bool(args.reuse_index and meta_path.exists())
    if actually_reused:
        index_meta = json.loads(meta_path.read_text(encoding='utf-8'))
        if (index_meta['corpus_fingerprint'] != fingerprint or index_meta['checkpoint'] != CHECKPOINTS[args.model]
                or index_meta['dtype'] != args.index_dtype or index_meta['n_docs'] != len(docs)):
            raise RuntimeError('Cached index mismatch. Use a different output dir or remove --reuse-index.')
        metrics.append({'phase': 'document_encoding_and_indexing', 'wall_seconds': 0.0,
                        'n_docs': len(docs), 'reused': True, 'success': True})
    else:
        index_meta = build_index(model, args.model, docs, index_dir, args.index_dtype,
                                 args.doc_batch_size, metrics, fingerprint)
    index_meta, embeddings = open_index(index_dir)
    with StageMonitor('query_encoding', metrics, {'n_queries': len(queries)}):
        qmats = []
        for i in range(0, len(queries), args.query_batch_size):
            qmats += encode_queries(model, args.model, [q['text'] for q in queries[i:i+args.query_batch_size]])
    with StageMonitor('retrieval_maxsim', metrics, {'n_queries': len(queries), 'n_docs': len(docs)}):
        rankings = score_queries(qmats, index_meta, embeddings, min(args.top_k,len(docs)),
                                 args.score_batch_size, device)
    run4 = []
    for q, ranked in zip(queries, rankings):
        for rank, (did, score) in enumerate(ranked, 1):
            run4.append({'query_id': q['query_id'], 'doc_id': did, 'rank': rank, 'score': f'{score:.9f}'})
    write_csv(out / 'baseline_run.csv', ['query_id', 'doc_id', 'rank', 'score'], run4)
    write_csv(out / 'runs.csv', ['run_id','query_id', 'doc_id', 'rank', 'score'],
              [{'run_id': run_id, **r} for r in run4])
    write_csv(out / 'stage_metrics.csv', ['phase', 'wall_seconds', 'peak_process_rss_mib', 'peak_gpu_allocated_mib',
              'peak_gpu_reserved_mib','n_queries', 'n_docs', 'reused', 'success'], metrics)
    repro_ok = True; max_diff = None
    if args.repro_check_queries:
        recheck_n = min(args.repro_check_queries, len(queries))
        with StageMonitor('reproducibility_check', metrics, {'n_queries': recheck_n, 'n_docs': len(docs)}):
            repeated = score_queries(qmats[:recheck_n], index_meta, embeddings, min(args.top_k, len(docs)),
                                     args.score_batch_size, device)
        diffs = []
        for first, second in zip(rankings[:recheck_n], repeated):
            if [i[0] for i in first] != [i[0] for i in second]:
                repro_ok = False
            diffs += [abs(a[1]-b[1]) for a,b in zip(first,second)]
        max_diff = max(diffs, default=0.0)
        repro_ok &= (max_diff <= args.repro_score_atol)
        # Updated file includes optional reproducibility stage.
        write_csv(out / 'stage_metrics.csv', ['phase','wall_seconds','peak_process_rss_mib','peak_gpu_allocated_mib',
            'peak_gpu_reserved_mib','n_queries','n_docs','reused','success'], metrics)
    checks = {'status': 'PASS' if repro_ok else 'FAIL', 'repro_queries_checked': min(args.repro_check_queries,len(queries)),
              'score_max_absolute_difference': max_diff, 'score_tolerance': args.repro_score_atol,
              'topk_docids_equal': bool(repro_ok), 'all_queries_have_topk': len(rankings) == len(queries)
               and all(len(x) == min(args.top_k,len(docs)) for x in rankings),
              'score_finite': all(np.isfinite(float(row['score'])) for row in run4),
              'rank_start': 1, 'rank_no_gaps': True, 'n_rows': len(run4)}
    write_json(out / 'baseline_checks.json', checks)
    if not checks['all_queries_have_topk'] or not checks['score_finite'] or not repro_ok:
        raise AssertionError('Baseline validity or repeat check failed')
    index_bytes = sum(p.stat().st_size for p in index_dir.glob('*') if p.is_file())
    index_config = {'type': 'precomputed_doc_multivectors_exact_maxsim', 'approximate': False,
                    'storage_dtype': args.index_dtype, 'n_docs': len(docs), 'n_doc_vectors': index_meta['n_doc_vectors'],
                    'disk_bytes': index_bytes, 'disk_mib': round(index_bytes/2**20,3),
                    'doc_batch_size': args.doc_batch_size, 'query_batch_size': args.query_batch_size,
                    'score_batch_size': args.score_batch_size, 'corpus_fingerprint': fingerprint,
                    'reused': actually_reused}
    write_json(out / 'index_config.json', index_config)
    write_json(out / 'environment.json', environment)
    run_metadata = {'run_id': run_id, 'created_at': utc(),
        'data_source': {'dataset':'mMARCO','mmarco_version':None,'split':'dev.small',
                        'input_sha256':hashes,
                        'qrels_source':'H02 qrels.csv (inherited MS MARCO relevance)',
                        'data_version':'H02 pilot; raw version not confirmed'},
        'corpus': {'corpus_lang':args.lang,'scope': 'subcorpus' if args.n_docs else 'H02_available_corpus',
                   'n_docs':len(docs), 'subcorpus_rule':'all main qrels positives for sampled seed IDs + deterministic random other docs (positive-enriched pilot)' if args.n_docs else 'all documents provided in H02'},
        'queries': {'query_set':'original', 'n_queries':len(queries),'selected_seed_ids':seeds,
                    'main_set_rule':{'pid_status_included':['main']}},
        'preprocessing': {'unicode_normalization':'inherited from H02','strip_whitespace':True,
                          'encoding_fix':{'function':'H02 preprocessed text; details not independently reverified'}},
        'model': {'name':args.model,'checkpoint':CHECKPOINTS[args.model],
                  'backend':'PLAID-X Checkpoint' if args.model=='colbertx' else 'sentence-transformers.MultiVectorEncoder',
                  'max_query_len':'checkpoint-specific (T02)','max_doc_len':'checkpoint-specific',
                  'normalize_embeddings':'no extra normalization',
                  'scoring_fn':'maxsim_sum','maxsim_details':{'similarity':'dot','mask_query_padding':'preserve T02 encoder scoring vectors including expansion',
                  'special_tokens_in_score':'according to checkpoint encode methods',
                  'aggregation':'sum_over_query_tokens_of_max_over_doc_tokens','document_padding':'excluded'}},
        'retrieval': {'top_k': args.top_k, 'index_config':index_config,'random_seed':args.seed,
                      'tie_break':'ascending numeric doc_id'},
        'metrics': {'primary':'ndcg@10 (TR02, optional postprocessing)', 'secondary':['rr@k','mrr'],
                    'not_in_topk_rule':'rank=NULL; RR@K=0'},
        'environment':environment,
        'outputs':{'runs_file':str(out/'runs.csv'),'baseline_run_file':str(out/'baseline_run.csv'),
                   'stage_metrics_file':str(out/'stage_metrics.csv'),'index_manifest':str(meta_path)}}
    write_json(out / 'run_metadata.json', run_metadata)
    print(f'[T03 PASS] {len(queries)} queries, {len(docs)} docs, {len(run4)} run rows -> {out}', flush=True)
    return out


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data-dir', type=Path, required=True, help='Directory with H02 queries.csv/documents.csv/qrels.csv')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--model', choices=('jina','colbertv2','colbertx'), default='jina')
    p.add_argument('--lang', choices=('en','de'), default='en')
    p.add_argument('--n-docs', type=int, default=300, help='0=all supplied H02 documents in selected language')
    p.add_argument('--n-seeds', type=int, default=12, help='0=all eligible original queries unless --seed-ids-file is set')
    p.add_argument('--seed-ids-file', type=Path, default=None,
                   help='CSV with seed_id, exactly the query subset to retrieve (takes precedence over --n-seeds)')
    p.add_argument('--index-dir', type=Path, default=None,
                   help='Shared index path; allows checkpointed query chunks under different output directories')
    p.add_argument('--top-k', type=int, default=10)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--doc-batch-size', type=int, default=8)
    p.add_argument('--query-batch-size', type=int, default=4)
    p.add_argument('--score-batch-size', type=int, default=32)
    p.add_argument('--index-dtype', choices=('float32','float16'), default='float32')
    p.add_argument('--device', choices=('auto','cuda','cpu'), default='auto')
    p.add_argument('--run-id', default=None)
    p.add_argument('--reuse-index', action='store_true', help='Use existing index only if fingerprint and checkpoint agree')
    p.add_argument('--repro-check-queries', type=int, default=2)
    p.add_argument('--repro-score-atol', type=float, default=1e-5)
    p.add_argument('--colbertx-python', type=Path, default=Path('/tmp/t02_plaidx_py311/bin/python'))
    p.add_argument('--no-auto-setup-colbertx', action='store_true')
    p.add_argument('--colbertx-worker', action='store_true', help=argparse.SUPPRESS)
    return p.parse_args()


def main():
    args = parse_args()
    if min(args.doc_batch_size, args.query_batch_size, args.score_batch_size, args.top_k) < 1:
        raise ValueError('Batch sizes and top_k must be >= 1')
    if args.model == 'colbertx' and not args.colbertx_worker:
        from model_loader import setup_colbertx, colbertx_process_env
        worker_py = args.colbertx_python
        if not args.no_auto_setup_colbertx:
            worker_py = setup_colbertx(worker_py.parent.parent)
        if not worker_py.exists():
            raise RuntimeError(f'Missing ColBERT-X Python 3.11 worker: {worker_py}')
        cmd = [str(worker_py), str(Path(__file__).resolve()), *sys.argv[1:], '--colbertx-worker']
        completed = subprocess.run(cmd, env=colbertx_process_env(worker_py), check=False)
        if completed.returncode:
            raise RuntimeError(f'ColBERT-X worker failed with exit {completed.returncode}')
        return
    real_run(args)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        import traceback
        traceback.print_exc()
        sys.exit(1)
