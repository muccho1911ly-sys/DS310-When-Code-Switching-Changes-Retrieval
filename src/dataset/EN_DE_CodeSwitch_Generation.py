#!/usr/bin/env python3
"""Phase 2 / Stage 1 / Step 1.2: bilingual alignment & CS candidate generation.

Input: three standalone CSV files from the H03 Full output (Step 1.1).
Output: unverified EN->DE code-switching candidates, alignment audit and run metadata.
NO semantic labels or gold decisions are inferred.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import random
import re
import sys
import traceback
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

CANDIDATE_COLUMNS = [
    'candidate_id','seed_id','query_id_en','query_id_de','original_query',
    'parallel_query_de','cs_query','source_phrase_id','source_span_en',
    'target_span_de','en_char_start','en_char_end','de_char_start','de_char_end',
    'span_type','head_pos','pos_pattern','source_n_words','source_rel_pos',
    'source_entity_label','alignment_method','aligned_en_tokens','aligned_de_tokens',
    'source_coverage','target_span_tokens','target_gap_tokens','boundary_cross_links',
    'alignment_quality_flags','validation_status'
]
AUDIT_COLUMNS = [
    'seed_id','query_id_en','query_id_de','status','source_candidates_considered',
    'cs_candidates_generated','n_alignment_inter','n_alignment_itermax',
    'n_en_tokens','n_de_tokens','error'
]
SPAN_PRIORITY = {'noun_phrase': 0,'named_entity': 1,'content_word': 2,
                 'verb_phrase': 3,'function_word': 4}
DEFAULT_ALLOWED = set(SPAN_PRIORITY)


def load_input(input_dir: Path):
    """Read three exported CSVs from the full H03 linguistic extraction step."""
    paths = {
        'analyzed_queries': input_dir / 'analyzed_queries.csv',
        'phrase_candidates_full': input_dir / 'phrase_candidates_full.csv',
        'token_annotations': input_dir / 'token_annotations.csv',
    }
    missing = [p.name for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f'Missing H03 input CSV(s) in {input_dir}: {missing}')
    a = pd.read_csv(paths['analyzed_queries'])
    p = pd.read_csv(paths['phrase_candidates_full'])
    t = pd.read_csv(paths['token_annotations'])
    for name, df, required in [
        ('analyzed_queries', a, {'query_id','seed_id','lang','text'}),
        ('phrase_candidates_full', p, {'phrase_id','seed_id','lang','char_start','char_end','span_text','span_type','query_id','query_text','head_pos','pos_pattern','n_words','rel_pos'}),
        ('token_annotations',t, {'query_id','seed_id','lang','token_index','text','char_start','char_end','is_punctuation'})
    ]:
        missing = required.difference(df.columns)
        if missing: raise ValueError(f'{name} missing columns: {sorted(missing)}')
    if a.query_id.duplicated().any() or a.duplicated(['seed_id','lang']).any():
        raise ValueError('Input query identifiers are not unique.')
    counts = a.groupby('seed_id').lang.agg(lambda x: sorted(x.tolist()))
    if not counts.map(lambda x: x == ['de','en']).all():
        raise ValueError('All seeds must contain exactly one EN and one DE query.')
    if p.phrase_id.duplicated().any(): raise ValueError('Non-unique phrase_id in H03.')
    if t.duplicated(['query_id','token_index']).any(): raise ValueError('Non-unique token index.')
    p = p.loc[p.lang == 'en'].copy()
    return a, p, t


def token_indices_inside(phrase, tokens):
    s, e = int(phrase['char_start']), int(phrase['char_end'])
    ids = [i for i, x in enumerate(tokens) if int(x['char_start']) >= s and int(x['char_end']) <= e]
    if not ids: return []
    if int(tokens[ids[0]]['char_start']) != s or int(tokens[ids[-1]]['char_end']) != e:
        return []
    if any(int(tokens[ids[j]]['char_end']) > int(tokens[ids[j+1]]['char_start'])
           for j in range(len(ids)-1)):
        return []
    if any(bool(tokens[i]['is_punctuation']) for i in ids):
        return []
    return ids


def normalized_surface(s):
    return re.sub(r'\W+', '', str(s), flags=re.UNICODE).casefold()


def choose_target_alignment(src_idx, de_tokens, aligns, method, max_target_words, min_src_cov):
    pairs = {(int(i),int(j)) for i,j in aligns}
    src_set = set(src_idx)
    targets = sorted({j for i,j in pairs if i in src_set and 0 <= j < len(de_tokens)
                      and not bool(de_tokens[j]['is_punctuation'])})
    if not targets: return None
    aligned_src = {i for i,j in pairs if i in src_set and j in targets}
    coverage = len(aligned_src) / len(src_set)
    if coverage < min_src_cov: return None
    start, end = targets[0], targets[-1]
    segment = de_tokens[start:end+1]
    if len(segment) > max_target_words or any(bool(x['is_punctuation']) for x in segment):
        return None
    gap = len(segment) - len(targets)
    if gap > 2: return None
    outside = len({i for i,j in pairs if start <= j <= end and i not in src_set})
    flags = []
    if coverage < 1: flags.append('partial_source_alignment')
    if gap: flags.append('noncontiguous_word_links')
    if outside: flags.append('cross_boundary_links')
    if method != 'inter': flags.append('itermax_fallback')
    return {'start':start,'end':end,'targets':targets,'coverage':coverage,
            'gap':gap,'outside':outside,'flags':flags,'method':method,
            'aligned_src':len(aligned_src)}


def build_seed_candidates(seed, q_en, q_de, phrases, tokens_en, tokens_de,
                          word_alignments, max_per_seed, max_target_words, min_src_cov):
    src_text, de_text = str(q_en['text']), str(q_de['text'])
    if not tokens_en or not tokens_de: return [], 0
    seen = set()
    raw_candidates = []
    considered = 0
    phrases_sorted = sorted(phrases, key=lambda p: (SPAN_PRIORITY.get(str(p['span_type']),99),
                          -int(p['n_words']),int(p['char_start']),str(p['phrase_id'])))
    for phrase in phrases_sorted:
        if str(phrase['span_type']) not in DEFAULT_ALLOWED: continue
        considered += 1
        s,e = int(phrase['char_start']),int(phrase['char_end'])
        source_str = str(phrase['span_text'])
        if src_text[s:e] != source_str: continue
        if len(source_str.strip()) < 2: continue
        src_idx = token_indices_inside(phrase, tokens_en)
        if not src_idx: continue
        selection = None
        for method in ['inter','itermax']:
            if method not in word_alignments: continue
            selection = choose_target_alignment(src_idx,tokens_de,word_alignments[method],
                                              method,max_target_words,min_src_cov)
            if selection: break
        if not selection: continue
        d0 = int(tokens_de[selection['start']]['char_start'])
        d1 = int(tokens_de[selection['end']]['char_end'])
        target_str = de_text[d0:d1]
        if not target_str.strip() or normalized_surface(target_str) == normalized_surface(source_str):
            continue
        cs_text = src_text[:s] + target_str + src_text[e:]
        if cs_text == src_text: continue
        signature = (s,e,d0,d1)
        if signature in seen: continue
        seen.add(signature)
        flags = list(selection['flags'])
        if str(phrase['span_type']) == 'function_word': flags.append('function_word_context_sensitive')
        if str(phrase['span_type']) == 'named_entity': flags.append('named_entity_translation_sensitive')
        if len(src_idx) == 1: flags.append('single_word_switch')
        if len(target_str.split()) > 1: flags.append('multi_word_target')
        raw_id = f'{seed}|{phrase["phrase_id"]}|{d0}|{d1}'
        cid = 'cs_' + hashlib.sha1(raw_id.encode('utf-8')).hexdigest()[:16]
        raw_candidates.append(dict(
            candidate_id=cid, seed_id=seed, query_id_en=q_en['query_id'],
            query_id_de=q_de['query_id'], original_query=src_text,
            parallel_query_de=de_text, cs_query=cs_text,
            source_phrase_id=phrase['phrase_id'], source_span_en=source_str,
            target_span_de=target_str, en_char_start=s,en_char_end=e,
            de_char_start=d0,de_char_end=d1,span_type=phrase['span_type'],
            head_pos=phrase.get('head_pos',''),pos_pattern=phrase.get('pos_pattern',''),
            source_n_words=int(phrase['n_words']),source_rel_pos=float(phrase['rel_pos']),
            source_entity_label=phrase.get('entity_label',''),alignment_method=selection['method'],
            aligned_en_tokens=selection['aligned_src'],aligned_de_tokens=len(selection['targets']),
            source_coverage=round(selection['coverage'],4),target_span_tokens=selection['end']-selection['start']+1,
            target_gap_tokens=selection['gap'],boundary_cross_links=selection['outside'],
            alignment_quality_flags=';'.join(sorted(set(flags))) or 'none',
            validation_status='candidate_unverified'
        ))
    # Balance types locally, avoid reusing exactly the same source span when possible.
    selected=[]; used_ranges=set(); used_types=set()
    raw_candidates.sort(key=lambda x: (
        x['alignment_method'] != 'inter',
        x['source_coverage'] < 1,
        x['boundary_cross_links'] > 0,
        SPAN_PRIORITY[x['span_type']],
        -x['source_n_words'], x['en_char_start'], x['candidate_id']))
    for require_new_type in (True, False):
        for row in raw_candidates:
            if len(selected) >= max_per_seed: break
            rg=(row['en_char_start'],row['en_char_end'])
            if row['candidate_id'] in {r['candidate_id'] for r in selected}:continue
            if rg in used_ranges:continue
            if require_new_type and row['span_type'] in used_types: continue
            selected.append(row)
            used_ranges.add(rg); used_types.add(row['span_type'])
    return selected, considered


def atomic_csv_write(df: pd.DataFrame, path: Path):
    temp = path.with_suffix(path.suffix+'.tmp')
    df.to_csv(temp,index=False,encoding='utf-8-sig')
    os.replace(temp,path)


def atomic_json_write(obj, path):
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    os.replace(temp,path)


def config_signature(conf):
    return hashlib.sha256(json.dumps(conf,sort_keys=True).encode()).hexdigest()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input-dir',type=Path,required=True,help='Folder containing the 3 H03 input CSV files')
    ap.add_argument('--output-dir',type=Path,required=True)
    ap.add_argument('--n-seeds',type=int,default=0,help='0 means all 5283 seeds')
    ap.add_argument('--max-per-seed',type=int,default=3)
    ap.add_argument('--max-target-words',type=int,default=6)
    ap.add_argument('--min-src-coverage',type=float,default=0.60)
    ap.add_argument('--seed',type=int,default=2026)
    ap.add_argument('--device',choices=['auto','cuda','cpu'],default='auto')
    ap.add_argument('--checkpoint-every',type=int,default=100)
    ap.add_argument('--alignment-model',default='bert',help='SimAlign multilingual BERT alias')
    args=ap.parse_args()
    if args.n_seeds < 0 or args.max_per_seed < 1 or args.max_target_words < 1 or not (0 < args.min_src_coverage <= 1):
        ap.error('Invalid limits/coverage')
    if not args.input_dir.is_dir(): raise NotADirectoryError(args.input_dir)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    conf={
        'source_h03_csv_sha256':{name: hashlib.sha256((args.input_dir/name).read_bytes()).hexdigest()
          for name in ['analyzed_queries.csv','phrase_candidates_full.csv','token_annotations.csv']},
        'n_seeds':args.n_seeds,'max_per_seed':args.max_per_seed,
        'max_target_words':args.max_target_words,'min_src_coverage':args.min_src_coverage,
        'seed':args.seed,'alignment_model':args.alignment_model,
        'direction':'en_to_de', 'alignment_methods':['inter','itermax']
    }
    conf['signature']=config_signature(conf)
    config_path=args.output_dir/'generation_config.json'
    if config_path.exists():
        old=json.loads(config_path.read_text(encoding='utf-8'))
        if old.get('signature') != conf['signature']:
            raise RuntimeError('Output directory belongs to another configuration. Use a new output directory.')
    else: atomic_json_write(conf,config_path)

    queries,phrase_df,token_df=load_input(args.input_dir)
    if len(queries)!=10566 or queries.seed_id.nunique()!=5283:
        raise ValueError('This step expects complete 5283-pair H03 output, not the 200-pair pilot.')
    query_by_seed={seed:{str(r.lang):r._asdict() for r in sub.itertuples(index=False)}
                   for seed,sub in queries.groupby('seed_id',sort=True)}
    phrasemap={str(k):v.to_dict('records') for k,v in phrase_df.groupby('seed_id')}
    tokenmap={str(k):v.sort_values('token_index').to_dict('records')
              for k,v in token_df.groupby('query_id')}
    seed_ids=sorted(query_by_seed)
    if args.n_seeds:
        rng=random.Random(args.seed)
        seed_ids=sorted(rng.sample(seed_ids,min(args.n_seeds,len(seed_ids))))

    out_c=args.output_dir/'cs_candidates.csv';out_a=args.output_dir/'alignment_audit.csv'
    cand=pd.read_csv(out_c,encoding='utf-8-sig') if out_c.exists() else pd.DataFrame(columns=CANDIDATE_COLUMNS)
    audits=pd.read_csv(out_a,encoding='utf-8-sig') if out_a.exists() else pd.DataFrame(columns=AUDIT_COLUMNS)
    processed=set(audits.loc[audits.status.isin(['ok','no_candidate']),'seed_id'].astype(str))
    todo=[s for s in seed_ids if s not in processed]
    print(f'Input: {len(queries)} queries, {len(phrase_df)} EN phrases, {len(seed_ids)} seed pairs',flush=True)
    print(f'Resuming: {len(processed)} complete, {len(todo)} remaining; output {args.output_dir}',flush=True)
    if todo:
        import torch
        from simalign import SentenceAligner
        device='cuda' if args.device=='auto' and torch.cuda.is_available() else ('cpu' if args.device=='auto' else args.device)
        if device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('Requested CUDA but not available')
        print(f'Loading SimAlign ({args.alignment_model}) on {device}',flush=True)
        aligner=SentenceAligner(model=args.alignment_model,token_type='bpe',matching_methods='ai',device=torch.device(device))
        appended_c=[];appended_a=[]
        def checkpoint():
            nonlocal cand,audits,appended_c,appended_a
            if not appended_a:return
            if appended_c:
                cand=pd.concat([cand,pd.DataFrame(appended_c,columns=CANDIDATE_COLUMNS)],ignore_index=True)
                cand=cand.drop_duplicates(subset=['candidate_id']).sort_values(['seed_id','candidate_id'])
            audits=pd.concat([audits,pd.DataFrame(appended_a,columns=AUDIT_COLUMNS)],ignore_index=True)
            audits=audits.drop_duplicates(subset=['seed_id'],keep='last').sort_values('seed_id')
            atomic_csv_write(cand[CANDIDATE_COLUMNS],out_c)
            atomic_csv_write(audits[AUDIT_COLUMNS],out_a)
            appended_c=[];appended_a=[]
            print(f'Checkpoint: processed {len(audits)}/{len(seed_ids)} seed pairs, {len(cand)} candidates',flush=True)
        for j,seed in enumerate(todo,1):
            q=query_by_seed[seed]
            q_en=q['en'];q_de=q['de']
            audit=dict(seed_id=seed,query_id_en=q_en['query_id'],query_id_de=q_de['query_id'],
                       status='error',source_candidates_considered=0,cs_candidates_generated=0,
                       n_alignment_inter=0,n_alignment_itermax=0,
                       n_en_tokens=0,n_de_tokens=0,error='')
            try:
                en_t=tokenmap.get(str(q_en['query_id']),[])
                de_t=tokenmap.get(str(q_de['query_id']),[])
                audit['n_en_tokens']=len(en_t);audit['n_de_tokens']=len(de_t)
                if not en_t or not de_t: raise ValueError('Token annotations missing')
                al=aligner.get_word_aligns([str(x['text']) for x in en_t],
                                           [str(x['text']) for x in de_t])
                audit['n_alignment_inter']=len(al.get('inter',[]))
                audit['n_alignment_itermax']=len(al.get('itermax',[]))
                made,considered=build_seed_candidates(seed,q_en,q_de,phrasemap.get(seed,[]),
                    en_t,de_t,al,args.max_per_seed,args.max_target_words,args.min_src_coverage)
                appended_c.extend(made)
                audit['source_candidates_considered']=considered
                audit['cs_candidates_generated']=len(made)
                audit['status']='ok' if made else 'no_candidate'
            except Exception as exc:
                audit['error']=f'{type(exc).__name__}: {str(exc)[:260]}'
                print(f'[WARN] {seed}: {audit["error"]}',flush=True)
            appended_a.append(audit)
            if j%args.checkpoint_every==0:checkpoint()
        checkpoint()
    if not out_c.exists(): atomic_csv_write(cand[CANDIDATE_COLUMNS],out_c)
    if not out_a.exists(): atomic_csv_write(audits[AUDIT_COLUMNS],out_a)
    cand=pd.read_csv(out_c,encoding='utf-8-sig')
    audits=pd.read_csv(out_a,encoding='utf-8-sig')
    complete=audits[audits.seed_id.isin(seed_ids)]
    summary={
        'status':'PASS_TECHNICAL' if (len(complete)==len(seed_ids) and int((complete.status=='error').sum())==0 and len(cand)>0) else 'INCOMPLETE',
        'scope':'automatic_alignment_and_candidate_generation_ONLY',
        'gold_dataset':False,'human_review_done':False,
        'selected_seed_pairs':len(seed_ids),'processed_seed_pairs':len(complete),
        'n_ok_seeds':int((complete.status=='ok').sum()),
        'n_no_candidate_seeds':int((complete.status=='no_candidate').sum()),
        'n_error_seeds':int((complete.status=='error').sum()),
        'n_candidates_generated':int(len(cand)),
        'candidate_types':{str(k):int(v) for k,v in cand.span_type.value_counts().items()},
        'alignment_methods':{str(k):int(v) for k,v in cand.alignment_method.value_counts().items()},
        'validation_status':'candidate_unverified',
        'generated_utc':datetime.now(timezone.utc).isoformat(),
        'python':platform.python_version()
    }
    if len(cand):
        assert cand.candidate_id.is_unique
        assert (cand.validation_status=='candidate_unverified').all()
        assert not (cand.cs_query==cand.original_query).any()
        for row in cand.itertuples(index=False):
            s,e=int(row.en_char_start),int(row.en_char_end)
            d0,d1=int(row.de_char_start),int(row.de_char_end)
            assert row.original_query[s:e]==row.source_span_en
            assert row.parallel_query_de[d0:d1]==row.target_span_de
            assert row.cs_query==row.original_query[:s]+row.target_span_de+row.original_query[e:]
        preview=cand.head(40)
        atomic_csv_write(preview,args.output_dir/'sample_preview.csv')
    else:
        atomic_csv_write(cand.head(0),args.output_dir/'sample_preview.csv')
    atomic_json_write(summary,args.output_dir/'generation_summary.json')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    if summary['status']!='PASS_TECHNICAL': sys.exit(2)

if __name__=='__main__': main()
