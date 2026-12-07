#!/usr/bin/env python3
"""Kaggle controls + rerun, using frozen Stage3 A/B data, exact native MaxSim.
No artificial negative relevance labels; paired nDCG uses original sparse inherited positives.
One model/corpus per invocation (6 settings). Source is Stage3 pipeline retrieval/model loader.
"""
import argparse,csv,json,math,hashlib,time,platform,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from pipeline_core import ordered_corpus_hash,sort_docid,read_csv,write_csv,load_json
from retrieval import create_model,build_index,open_index,encode_queries,score_queries
from model_loader import CHECKPOINTS

MODELS=('jina','colbertv2','colbertx')

def controls(path, pairs, os_enforce_human=False):
 if path is None:return {}
 rows=read_csv(path);selected={}
 for r in rows:
  seed=r['seed_id'].strip(); assert seed in pairs, f'Unknown control seed {seed}'
  assert seed not in selected,'Duplicate control seed'
  if r.get('ai_meaning_preserved_proposal','').strip().lower() != 'yes':
   continue
  if r.get('human_adjudicated_meaning_preserved','').strip().lower() not in ('yes','true','1','accept') and os_enforce_human:
   continue
  txt=r.get('proposed_en_same_language_paraphrase','').strip()
  if not txt or txt.lower()==pairs[seed]['original_query'].strip().lower():
   raise ValueError(f'{seed}: accepted control is empty or identical to original')
  if not r.get('changed_en_span','').strip():
   raise ValueError(f'{seed}: accepted paraphrase missing changed_en_span')
  # Avoid claiming language control when German is left in proposed text.
  selected[seed]=txt
 return selected

def selected_repro(pairs,n_per_split):
 by=defaultdict(list)
 for seed,row in pairs.items():by[row['data_split']].append(seed)
 result=[]
 for split in ('exploration','development','confirmation'):
  group=sorted(by[split],key=lambda s:hashlib.sha256(('G3_REPRO_20261120_'+s).encode()).hexdigest())
  assert len(group)>=n_per_split
  result+=group[:n_per_split]
 return result

def dcg(flags):return sum(1./math.log2(i+2) for i,val in enumerate(flags[:10]) if val)

def metrics(hits, positive):
 hitids=[did for did,s in hits]
 posr=[i+1 for i,d in enumerate(hitids) if d in positive]
 ndcg=dcg([d in positive for d in hitids])/dcg([True]*min(10,len(positive)))
 rr=1./posr[0] if posr and posr[0]<=10 else 0.
 return {'ndcg10_sparse':ndcg,'mrr10_sparse':rr,'hit10_sparse':int(bool(posr and posr[0]<=10)),
         'positive_rank_top100':posr[0] if posr else 101}

def load_reference(path, selected):
 # Only reference selected seeds (15); iterate streamed CSV from extracted Stage3 archive.
 out=defaultdict(dict)
 if not path.is_file():raise FileNotFoundError('Missing reference paired_retrieval.csv')
 with path.open(encoding='utf-8-sig',newline='') as f:
  for r in csv.DictReader(f):
   seed=r['seed_id']
   if seed in selected:
    key=(r['corpus'],r['model'],seed,r['query_variant'])
    out[key][int(r['rank'])]=(r['doc_id'],float(r['score']))
 return out

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--prepared',required=True,type=Path)
 p.add_argument('--reference',required=True,type=Path)
 p.add_argument('--controls',type=Path)
 p.add_argument('--require-human-approval',action='store_true',help='Exclude AI-only proposed paraphrases unless human_adjudicated_meaning_preserved=yes')
 p.add_argument('--out',required=True,type=Path)
 p.add_argument('--corpus',required=True,choices=['A','B'])
 p.add_argument('--model',required=True,choices=MODELS)
 p.add_argument('--n-repro-per-split',type=int,default=5)
 p.add_argument('--topk',type=int,default=100)
 p.add_argument('--score-atol',type=float,default=0.02)
 p.add_argument('--doc-batch',type=int,default=8)
 p.add_argument('--score-batch',type=int,default=64)
 p.add_argument('--device',default='cuda')
 args=p.parse_args();assert args.topk==100, 'Use unchanged Stage3 Top-100'
 assert args.n_repro_per_split>=1
 args.out.mkdir(parents=True,exist_ok=True)
 pairs={r['seed_id']:r for r in read_csv(args.prepared/'pairs.csv')}
 assert len(pairs)==1041
 docs_rows=read_csv(args.prepared/('documents_A.csv' if args.corpus=='A' else 'documents_B.csv'))
 assert len(docs_rows)==(6637 if args.corpus=='A' else 30000)
 assert all(r['lang']=='en' for r in docs_rows)
 manifest=(load_json(args.prepared/'frozen_inputs_manifest.json') if args.corpus=='A' else load_json(args.prepared/'corpus_B_manifest.json'))
 fp=ordered_corpus_hash(docs_rows)
 assert fp==manifest[('A_fingerprint' if args.corpus=='A' else 'corpus_fingerprint')],'CORPUS FINGERPRINT MISMATCH'
 docs=sorted([(r['doc_id'],r['text']) for r in docs_rows],key=lambda x:sort_docid(x[0]))
 rels=defaultdict(set)
 for r in read_csv(args.prepared/'qrels_inherited_positive.csv'):
  if float(r['relevance'])>0:rels[r['seed_id']].add(r['pid'])
 controls_map=controls(args.controls,pairs,args.require_human_approval)
 repro=selected_repro(pairs,args.n_repro_per_split)
 tasks=[]
 # Original/CS rankings already exist for all 1041 seeds in the *frozen* Stage3 result.
 # Re-run those only for deterministic reproducibility subset; score new EN paraphrases.
 for seed in repro:
  for v,key in [('original','original_query'),('cs','cs_query')]:
   tasks.append((seed,v,pairs[seed][key]))
 for seed,txt in controls_map.items():
  tasks.append((seed,'para',txt))
 reference=load_reference(args.reference,set(repro)|set(controls_map))
 for seed in set(repro)|set(controls_map):
  for variant in ('original','cs'):
   key=(args.corpus,args.model,seed,variant)
   if len(reference.get(key,{}))!=100:
    raise ValueError(f'Missing frozen Stage3 Top100: {key}')
 # All model settings use exactly the same seeds/queries and corpus.
 print('START',args.corpus,args.model,'docs',len(docs),'queries',len(tasks),'approved_control_seeds',len(controls_map),'repro_seeds',len(repro),flush=True)
 meta={'model':args.model,'checkpoint':CHECKPOINTS[args.model],'corpus':args.corpus,'fingerprint':fp,'n_docs':len(docs),
       'n_repro_seeds':len(repro),'n_approved_paraphrases':len(controls_map),'n_fresh_queries':len(tasks),'control_review_source':'human_gate_only' if args.require_human_approval else 'single_AI_semantic_proposals_NOT_human_verified','native_scoring':'exact_maxsim_dot',
       'topk':args.topk,'index_dtype':'float32','comment':'New paraphrases freshly scored, original/CS from frozen Stage3 except reproducibility subset, fresh-process rerun not independent implementation.'}
 import torch
 assert torch.cuda.is_available(), 'Enable Kaggle GPU'
 torch.backends.cuda.matmul.allow_tf32=False
 idx=args.out/'index'
 if (idx/'index_manifest.json').exists():
  old=load_json(idx/'index_manifest.json')
  for key,val in [('checkpoint',CHECKPOINTS[args.model]),('corpus_fingerprint',fp),('dtype','float32')]:
   assert old[key]==val,(key,'index mismatch')
  index_meta,embeddings=open_index(idx)
  print('INDEX REUSED',idx,flush=True)
  needs_index=False
 else:needs_index=True
 model,device=create_model(args.model,args.device)
 if needs_index:
  index_meta=build_index(model,args.model,docs,idx,'float32',args.doc_batch,[],fp)
  index_meta,embeddings=open_index(idx)
  print('INDEX BUILT',idx,flush=True)
 qresults={}
 cache=args.out/'task_cache';cache.mkdir(parents=True,exist_ok=True)
 # Checkpoint each *query*; interrupted Kaggle sessions can resume without re-scoring it.
 for i,(seed,v,text) in enumerate(tasks,1):
  keyhash=hashlib.sha256((args.corpus+'|'+args.model+'|'+seed+'|'+v+'|'+text+'|'+fp+'|'+CHECKPOINTS[args.model]).encode()).hexdigest()
  cached=cache/(seed+'_'+v+'.json')
  if cached.exists():
   payload=load_json(cached)
   if payload.get('key_hash')!=keyhash or len(payload.get('ranking',[]))!=100:
    raise ValueError('Cached query result does not match frozen input: '+str(cached))
   ranking=[(str(d),float(sc)) for d,sc in payload['ranking']]
  else:
   mat=encode_queries(model,args.model,[text])[0]
   ranking=score_queries([mat],index_meta,embeddings,args.topk,args.score_batch,device)[0]
   assert len(ranking)==args.topk and len({did for did,_ in ranking})==args.topk
   temp=cached.with_suffix('.json.tmp')
   temp.write_text(json.dumps({'key_hash':keyhash,'ranking':ranking},ensure_ascii=False),encoding='utf8')
   temp.replace(cached)
  qresults[(seed,v)]=ranking
  if i%10==0:print('Completed',i,'of',len(tasks),flush=True)
 # Reuse ORIGINAL and CS from the Stage3 reference for control comparisons.
 for seed in controls_map:
  for v in ('original','cs'):
   if (seed,v) not in qresults:
    old=reference[(args.corpus,args.model,seed,v)]
    qresults[(seed,v)]=[old[rank] for rank in range(1,101)]
 del model
 write_rows=[]
 for (seed,var),hits in qresults.items():
  for rank,(did,score) in enumerate(hits,1):
   write_rows.append({'corpus':args.corpus,'model':args.model,'seed_id':seed,'query_variant':var,'doc_id':did,'rank':rank,'score':f'{score:.9f}',
    'retrieval_source':'GPU_RERUN' if (seed in repro or var=='para') else 'FROZEN_STAGE3'})
 outprefix=f'{args.corpus}_{args.model}'
 write_csv(args.out/f'{outprefix}_rankings_top100.csv',list(write_rows[0]),write_rows)
 # Paraphrase comparison: 96 AI-accepted controls (or human-approved if flag); frozen Stage3 original/CS rankings.
 cont=[]
 for seed,txt in controls_map.items():
  mo=metrics(qresults[(seed,'original')],rels[seed]);mc=metrics(qresults[(seed,'cs')],rels[seed]);mp=metrics(qresults[(seed,'para')],rels[seed]);
  cont.append({'corpus':args.corpus,'model':args.model,'seed_id':seed,'data_split':pairs[seed]['data_split'],
   'original_query':pairs[seed]['original_query'],'cs_query':pairs[seed]['cs_query'],'english_paraphrase':txt,
   'delta_cs_ndcg10':mc['ndcg10_sparse']-mo['ndcg10_sparse'],
   'delta_para_ndcg10':mp['ndcg10_sparse']-mo['ndcg10_sparse'],
   'cs_minus_para_ndcg10':mc['ndcg10_sparse']-mp['ndcg10_sparse'],
   'delta_cs_rr10':mc['mrr10_sparse']-mo['mrr10_sparse'],
   'delta_para_rr10':mp['mrr10_sparse']-mo['mrr10_sparse'],
   'delta_cs_hit10':mc['hit10_sparse']-mo['hit10_sparse'],
   'delta_para_hit10':mp['hit10_sparse']-mo['hit10_sparse'],
   'note':'post-hoc single-AI paraphrase proposal unless require-human-approval flag; sparse inherited qrels; NOT human-controlled evidence'})
 write_csv(args.out/f'{outprefix}_paraphrase_comparison.csv', list(cont[0]) if cont else ['corpus','model','seed_id'], cont)
 # Compare against actual saved Stage3 ranking (not re-scoring reference during check).
 reps=[]
 for seed in repro:
  for var in ('original','cs'):
   key=(args.corpus,args.model,seed,var)
   old=reference.get(key,{})
   assert len(old)==100, f'Missing Stage3 original reference {key}: {len(old)}'
   new=qresults[(seed,var)]
   oldids=[old[i][0] for i in range(1,101)]
   newids=[hit[0] for hit in new]
   common=set(oldids)&set(newids)
   oldscores={did:score for did,score in old.values()}
   newscores={did:score for did,score in new}
   maxerr=max(abs(oldscores[d]-newscores[d]) for d in common) if common else float('inf')
   reps.append({'corpus':args.corpus,'model':args.model,'seed_id':seed,'variant':var,
      'top10_exact_order':int(oldids[:10]==newids[:10]),
      'top10_set_overlap':len(set(oldids[:10])&set(newids[:10]))/10,
      'top100_set_overlap':len(common)/100,
      'common_doc_max_abs_score_diff':maxerr,
      'score_within_tolerance':int(maxerr<=args.score_atol),
      'repro_status':'PASS_STRICT' if oldids[:10]==newids[:10] and maxerr<=args.score_atol else 'REVIEW_DIFFERENCES'})
 write_csv(args.out/f'{outprefix}_repro_comparison.csv',list(reps[0]),reps)
 meta['repro_top10_exact_order_rate']=sum(r['top10_exact_order'] for r in reps)/len(reps)
 meta['repro_max_abs_score_diff']=max(r['common_doc_max_abs_score_diff'] for r in reps)
 meta['repro_strict_pass_all']=all(r['repro_status']=='PASS_STRICT' for r in reps)
 meta['software']={'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__}
 (args.out/f'{outprefix}_audit.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps({k:meta[k] for k in ('model','corpus','n_repro_seeds','n_approved_paraphrases','repro_top10_exact_order_rate','repro_max_abs_score_diff','repro_strict_pass_all')},indent=2))
if __name__=='__main__': main()
