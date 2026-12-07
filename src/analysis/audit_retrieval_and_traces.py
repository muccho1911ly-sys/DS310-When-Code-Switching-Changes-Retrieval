#!/usr/bin/env python3
"""Independent Stage 6 full 1,249,200-row lineage audit from immutable Stage 3 ZIP.
Does not claim a second GPU run or semantic verification of qrels.
"""
from pathlib import Path
import argparse,hashlib,json,csv,zipfile,io,collections

def sha256_file(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()

def csv_from_zip(z,member):
 with z.open(member) as b:
  with io.TextIOWrapper(b,encoding='utf-8-sig',newline='') as f:
   for row in csv.DictReader(f):yield row

def fail(msg):raise AssertionError(msg)

def run(root,output):
 root=Path(root);archive=root/'retrieval_results/Stage3_Paired_Rankings_And_Data.zip'
 gold_file=root/'dataset/cs_gold_main_local_1041.csv';paired_file=root/'retrieval_results/paired_metrics.csv'
 import pandas as pd
 gold=pd.read_csv(gold_file,dtype={'seed_id':str,'pair_id':str});paired=pd.read_csv(paired_file,dtype={'seed_id':str,'pair_id':str})
 assert len(gold)==1041 and gold.seed_id.is_unique and gold.pair_id.is_unique
 assert len(paired)==6246 and not paired[['corpus','model','seed_id']].duplicated().any()
 records=gold.set_index('seed_id')[['pair_id','query_id_en']].to_dict('index')
 check={'query_rows':1041,'paired_rows':6246,'query_variant_expected':2,'models':3,'benchmarks':2,'rank_rows_expected':1249200,
        'metadata_provenance':'original_checkpoint_manifest_and_SHA_in_config',
        'qrels_semantically_verified':False,'independent_gpu_rerun':False}
 with zipfile.ZipFile(archive) as z:
  docs={corpus:{r['doc_id'] for r in csv_from_zip(z,f'prepared/documents_{corpus}.csv')} for corpus in ('A','B')}
  assert len(docs['A'])==6637 and len(docs['B'])==30000 and docs['A'].issubset(docs['B'])
  qrels=collections.defaultdict(set)
  for r in csv_from_zip(z,'prepared/qrels_inherited_positive.csv'):qrels[r['seed_id']].add(r['pid'])
  assert sum(map(len,qrels.values()))==1115 and all(qrels.get(s) for s in records)
  # Stream through 1.249m ranked rows, validate scores, ranks and ID lineage without storing embeddings.
  modelset={'jina','colbertx','colbertv2'};groups=set();count=0;prev=None;prevscore=float('inf');docseen=set();expected_rank=1
  def finish():
   nonlocal docseen,expected_rank
   if prev is not None:
    assert expected_rank==101 and len(docseen)==100,(prev,expected_rank,len(docseen))
    groups.add(prev)
  for r in csv_from_zip(z,'stage3/paired_retrieval.csv'):
   count+=1
   key=(r['corpus'],r['model'],r['seed_id'],r['query_variant'])
   if key!=prev:
    finish();prev=key;prevscore=float('inf');docseen=set();expected_rank=1
   corpus,model,seed,v=key
   if corpus not in docs or model not in modelset or v not in {'original','cs'} or seed not in records:fail(f'bad key {key}')
   if r['pair_id']!=records[seed]['pair_id']:fail('pair_id mismatch')
   if r['query_id']!=(records[seed]['query_id_en'] if v=='original' else records[seed]['query_id_en']+'-cs'):fail('query_id mismatch')
   if r['doc_id'] not in docs[corpus]:fail('doc not in current corpus')
   if r['doc_id'] in docseen:fail('duplicate doc in ranking')
   docseen.add(r['doc_id'])
   if int(r['rank'])!=expected_rank:fail('rank out of order')
   expected_rank+=1
   score=float(r['score'])
   if not (float('-inf')<score<float('inf')):fail('nonfinite score')
   if score>prevscore+1e-6:fail('score increased with rank')
   prevscore=score
   actual_positive=r['doc_id'] in qrels[seed]
   if actual_positive != (r['qrel_status']=='INHERITED_POSITIVE_UNVERIFIED'):fail('qrel_status mismatch')
  finish()
  assert count==1249200 and len(groups)==12492,(count,len(groups))
 check.update(rank_rows_actual=count,ranking_groups=len(groups),n_documents_A=len(docs['A']),n_documents_B=len(docs['B']),qrel_positive_links=sum(map(len,qrels.values())),rank_lineage='PASS',pairs_and_qrels_links='PASS')
 # Check paired deltas
 import numpy as np
 for metric in ['ndcg10','rr10','hit10']:
  a=paired[f'cs_{metric}']-paired[f'original_{metric}']
  if not np.allclose(a,paired[f'delta_{metric}'],atol=1e-12):fail(f'delta {metric} mismatch')
 check['paired_delta_formulas']='PASS';check['stage3_full_zip_sha256']=sha256_file(archive)
 # Stage 4 results keys
 f=root/'analysis/RQ1/tables/rq1_results.csv';x=pd.read_csv(f,dtype={'seed_id':str});assert len(x)==6246
 assert not x[['corpus','model','seed_id']].duplicated().any()
 assert set(zip(x.corpus,x.model,x.seed_id))==set(zip(paired.corpus,paired.model,paired.seed_id))
 check['rq1_6246_join']='PASS'
 # Stage 5 fixed cases and score margin: only logged observations are real; trace is empty until GPU run
 c=pd.read_csv(root/'analysis/RQ2/tables/rq2_case_selection.csv',dtype={'seed_id':str});assert len(c)==36 and c.seed_id.is_unique
 ranks=pd.read_csv(root/'analysis/RQ2/tables/rank_changes.csv');margins=pd.read_csv(root/'analysis/RQ2/tables/score_margin_changes.csv');assert len(ranks)==288 and len(margins)==72
 tracefile=root/'analysis/RQ2/tables/maxsim_trace.csv'
 with tracefile.open(encoding='utf-8-sig') as f:trace_data_rows=max(0,sum(1 for _ in f)-1)
 check.update(rq2_cases=int(len(c)),rq2_rank_rows=int(len(ranks)),rq2_margin_rows=int(len(margins)),rq2_maxsim_trace_rows=trace_data_rows,rq2_mechanistic_status='NOT_MEASURED_GPU_REQUIRED' if trace_data_rows==0 else 'RECHECK_GPU_AUDITS')
 substate='NOT_MEASURED_TOKENIZER_GPU_RUN_REQUIRED';check['rq1_subword_status']=substate
 # Audit figure scripts expected count, no fake preliminary text
 figs=list((root/'analysis/RQ1/figures').glob('*.png'))+list((root/'analysis/RQ2/figures').glob('*.png'))
 check['figure_png_count']=len(figs);assert len(figs)>=9
 check['status']='PASS_COMPUTATIONAL_LINEAGE_WITH_OPEN_RESEARCH_GATES'
 output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
 output.write_text(json.dumps(check,indent=2,ensure_ascii=False),encoding='utf-8')
 print(json.dumps(check,indent=2))

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--root',type=Path,required=True);a.add_argument('--output',type=Path,required=True);args=a.parse_args();run(args.root,args.output)
