"""Shared, frozen data contracts for Stage-3 paired retrieval on A/B.

No invented negative relevance judgments. IDs and supplied content remain unchanged.
"""
from __future__ import annotations
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

EXPECTED_INPUT_SHA256 = {
    'cs_gold_main_local_1041.csv': 'af7442f94967938e86577a56c452ec2aabfd39f1f9e52dbcd462222970f7ee47',
    'documents.csv': '5518f9b13630ad59f1afd6c15e8aa0086f959a8a5321217cd6841491ffe5753c',
    'qrels.csv': '29c9e8ec83f20d5d3c4c869fd0991b452dd9b65a6b1a9725d8f9c3fc2eb644bd',
}


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(2**20),b''):
            h.update(b)
    return h.hexdigest()


def read_csv(path):
    with Path(path).open('r',encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path,cols,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(rows)


def write_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sort_docid(pid):
    pid=str(pid)
    return (0,int(pid)) if pid.isdigit() else (1,pid)


def ordered_corpus_hash(rows):
    h=hashlib.sha256()
    for r in sorted(rows,key=lambda x: sort_docid(x['doc_id'])):
        h.update(str(r['doc_id']).encode());h.update(b'\0');h.update(r['text'].encode('utf-8'));h.update(b'\n')
    return h.hexdigest()


def prepare_a(input_dir,output_dir,strict=True):
    inp=Path(input_dir);out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    for filename, expected in EXPECTED_INPUT_SHA256.items():
        if not (inp/filename).is_file(): raise FileNotFoundError(inp/filename)
        if strict and sha256(inp/filename)!=expected:
            raise ValueError(f'{filename}: SHA256 khác bản dataset đã chốt; không tự ý tiếp tục')
    pairs=read_csv(inp/'cs_gold_main_local_1041.csv')
    original_docs=read_csv(inp/'documents.csv')
    source_qrels=read_csv(inp/'qrels.csv')
    if len(pairs)!=1041:raise ValueError(f'Expected 1041 main local pairs, got {len(pairs)}')
    if len({r['seed_id'] for r in pairs})!=1041:raise ValueError('Duplicate seed_id')
    if len({r['query_id_en'] for r in pairs})!=1041:raise ValueError('Duplicate query_id')
    if any(r['is_local_code_switch']!='Yes' or r['decision']!='Accept' for r in pairs):
        raise ValueError('Non-local or non-Accept pair')
    if any(not r['original_query'].strip() or not r['cs_query'].strip() for r in pairs):
        raise ValueError('Missing original or CS query')
    if Counter(p['data_split'] for p in pairs)!= {'exploration':518,'development':210,'confirmation':313}:
        raise ValueError('Unexpected frozen split')
    en=[dict(doc_id=str(d['doc_id']),lang='en',text=d['text']) for d in original_docs if d['lang']=='en']
    if len(en)!=6637 or len({d['doc_id'] for d in en})!=6637:raise ValueError('Expected unique 6637 EN docs')
    en.sort(key=lambda d:sort_docid(d['doc_id']))
    present={d['doc_id'] for d in en}
    byseed=defaultdict(dict)
    for r in source_qrels:
        if r.get('pid_status','main')!='main' or float(r['relevance'])<=0:continue
        byseed[r['seed_id']][str(r['pid'])]=max(int(float(r['relevance'])),byseed[r['seed_id']].get(str(r['pid']),0))
    positives=[];seedset={r['seed_id'] for r in pairs}
    for seed in sorted(seedset):
        if not byseed.get(seed):raise ValueError(f'No positive for {seed}')
        for pid,rel in sorted(byseed[seed].items(),key=lambda item:sort_docid(item[0])):
            if pid not in present:raise ValueError(f'Positive {pid} absent for {seed}')
            positives.append(dict(seed_id=seed,pid=pid,relevance=rel,qrel_status='inherited_unverified'))
    if len(positives)!=1115:raise ValueError(f'Expected 1115 positives, got {len(positives)}')
    qfields=['seed_id','pair_id','query_id_en','query_id_cs','original_query','cs_query',
             'data_split','span_type','switch_position','source_n_words','source_rel_pos',
             'naturalness','three_human_consensus','qrels_semantically_verified']
    queries=[dict(seed_id=r['seed_id'],pair_id=r['pair_id'],query_id_en=r['query_id_en'],
        query_id_cs=r['query_id_en']+'-cs',original_query=r['original_query'],cs_query=r['cs_query'],
        data_split=r['data_split'],span_type=r['span_type'],switch_position=r['switch_position'],
        source_n_words=r['source_n_words'],source_rel_pos=r['source_rel_pos'],
        naturalness=r['naturalness'],three_human_consensus=r.get('three_human_consensus',''),
        qrels_semantically_verified=r.get('qrels_document_semantics_manually_verified','No')) for r in pairs]
    write_csv(out/'documents_A.csv',['doc_id','lang','text'],en)
    write_csv(out/'pairs.csv',qfields,queries)
    write_csv(out/'qrels_inherited_positive.csv',list(positives[0]),positives)
    fp=ordered_corpus_hash(en)
    frozen={'dataset_version':'cs_user_reviewed_v1.0.0','n_pairs':len(queries),
        'splits':dict(Counter(p['data_split'] for p in queries)),
        'n_corpus_A':len(en),'n_inherited_positive_qrels':len(positives),
        'A_fingerprint':fp,'sha256_original_inputs':{n:sha256(inp/n) for n in EXPECTED_INPUT_SHA256},
        'query_labels':'user_reviewed_accept; not all 3-human adjudicated',
        'qrels':'inherited MS MARCO positives; semantic relevance NOT independently verified',
        'negative_labels':'NONE; missing qrel is UNJUDGED (not verified negative)',
        'policy':'one shared EN corpus per benchmark/model/query variant; no per-query corpus'}
    write_json(out/'frozen_inputs_manifest.json',frozen)
    return frozen


def validate_a_manifest(out):
    data=Path(out);m=load_json(data/'frozen_inputs_manifest.json')
    rows=read_csv(data/'documents_A.csv');queries=read_csv(data/'pairs.csv')
    if len(rows)!=m['n_corpus_A'] or ordered_corpus_hash(rows)!=m['A_fingerprint']:
        raise ValueError('Corpus A fingerprint changed')
    if len(queries)!=1041:raise ValueError('query mismatch')
    return m
