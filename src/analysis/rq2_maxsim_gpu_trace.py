#!/usr/bin/env python3
"""GPU follow-up for Stage 5. Compute actual MaxSim term-by-term on the SAME fixed documents.
Strictly compare summed terms against Stage 3 saved raw scores; failed matches are NOT evidence.
Does not invent negative qrels. Token-offset assignments are explicitly tentative unless verified.
"""
import argparse, csv, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
from model_loader import CHECKPOINTS
from retrieval import create_model, encode_docs, encode_queries


def load_csv(path):
 with open(path,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def write_csv(path,rows,cols):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 with open(path,'w',encoding='utf-8-sig',newline='') as f:
  wr=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');wr.writeheader();wr.writerows(rows)

def get_optional_tokenizer(model,checkpoint):
 """Metadata-only tokenizer; NOT assumed to reproduce checkpoint scoring vector order."""
 try:
  from transformers import AutoTokenizer
  t=AutoTokenizer.from_pretrained(checkpoint,trust_remote_code=True,use_fast=True)
  if getattr(t,'is_fast',False):return t,'HF_fast_checkpoint_tokenizer'
 except Exception:pass
 try:
  for name in ('query_tokenizer','tokenizer'):
   obj=getattr(model,name,None)
   if obj is not None:
    tok=getattr(obj,'tok',obj)
    if getattr(tok,'is_fast',False):return tok,'model_native_fast_tokenizer'
 except Exception:pass
 return None,'tokenizer_offset_mapping_unavailable'

def tentative_offsets(tokenizer,text,span_start,span_end,nvectors):
 if tokenizer is None: return [('',-1,-1,False)]*nvectors,'NO_OFFSET_MAPPING'
 try:
  tok=tokenizer(text,add_special_tokens=True,padding='max_length',max_length=nvectors,truncation=True,return_offsets_mapping=True)
  offs=tok['offset_mapping']
  if len(offs)!=nvectors:return [('',-1,-1,False)]*nvectors,'LENGTH_MISMATCH'
  labels=[]
  for a,b in offs:
   a=int(a);b=int(b)
   overlap=(a<b and b>span_start and a<span_end)
   labels.append((text[a:b] if a<b else '',a,b,overlap))
  return labels,'TENTATIVE_COUNT_MATCH_ONLY_NOT_VECTORS_VERIFIED'
 except Exception:
  return [('',-1,-1,False)]*nvectors,'OFFSETS_FAILED'

def span_bounds(text,span,original=False,orig_start=None):
 if original and orig_start is not None:
  a=int(float(orig_start))
  if text[a:a+len(span)]==span:return a,a+len(span),'GOLD_ORIGINAL_OFFSETS'
 matches=[];cur=0
 while True:
  i=text.find(span,cur)
  if i<0:break
  matches.append(i);cur=i+1
 if len(matches)==1:return matches[0],matches[0]+len(span),'UNIQUE_EXACT_SPAN_TEXT'
 return -1,-1,'AMBIGUOUS_OR_MISSING_SPAN'

def trace_matrix(Q,D):
 Q=np.asarray(Q,dtype=np.float32);D=np.asarray(D,dtype=np.float32)
 assert Q.ndim==2 and D.ndim==2 and Q.shape[1]==D.shape[1]==128
 cosine=Q @ D.T
 argmax=cosine.argmax(axis=1)
 best=cosine[np.arange(len(Q)),argmax]
 return argmax,best,float(best.sum())

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--inputs',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
 ap.add_argument('--model',choices=['jina','colbertv2','colbertx'],required=True)
 ap.add_argument('--device',default='cuda');ap.add_argument('--score-atol',type=float,default=0.15)
 ap.add_argument('--max-cases',type=int,default=0)
 args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
 allrows=load_csv(args.inputs/'rq2_gpu_inputs.csv')
 cases=[r for r in allrows if r['model']==args.model];cases=cases[:args.max_cases] if args.max_cases>0 else cases
 assert cases,'No cases'
 import torch
 if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('GPU is mandatory for this notebook')
 torch.backends.cuda.matmul.allow_tf32=False
 model,device=create_model(args.model,args.device)
 tokenizer,tokenizer_method=get_optional_tokenizer(model,CHECKPOINTS[args.model])
 cols=['case_id','model','seed_id','query_variant','document_role','query_vector_index','doc_vector_argmax_index','raw_maxsim_contribution','raw_score_sum_from_trace','n_query_scoring_vectors','normalized_score_per_query_vector','original_vs_cs_span_mapping_status','query_token_text_IF_VERIFIED','query_token_is_switched_span_IF_VERIFIED','score_reproduction_absolute_error','score_reproduction_PASS','cuda_checkpoint','encoder_version','tokenizer_offset_method','query_token_text_CANDIDATE','query_token_span_overlap_TENTATIVE','token_mapping_warning']
 for k,r in enumerate(cases,1):
  case_id=r['case_id'];target=args.out/f'{case_id}_trace.csv';status=args.out/f'{case_id}_audit.json'
  if target.is_file() and status.is_file():
   old=json.loads(status.read_text(encoding='utf-8'))
   if old.get('status')=='PASS' and old.get('model')==args.model:print('[SKIP validated]',case_id,flush=True);continue
  raw=[];audit={'case_id':case_id,'model':args.model,'checkpoint':CHECKPOINTS[args.model], 'status':'RUNNING','tokenizer_method':tokenizer_method,'score_atol':args.score_atol}
  try:
   qs=[r['original_query'],r['cs_query']]
   docs=[r['positive_text'],r['candidate_text']]
   qmats=encode_queries(model,args.model,qs)
   dmats=encode_docs(model,args.model,docs)
   nvecs={}
   errors=[];mapping=[]
   for iv,v in enumerate(['original','cs']):
    span=r['source_span_en'] if v=='original' else r['target_span_de']
    a,b,span_status=span_bounds(qs[iv],span,original=(v=='original'),orig_start=r['en_char_start'])
    toks,offset_status=tentative_offsets(tokenizer,qs[iv],a,b,len(qmats[iv])) if a>=0 else ([('',-1,-1,False)]*len(qmats[iv]),'SPAN_UNLOCATED')
    mapping.append({'variant':v,'span_status':span_status,'offset_status':offset_status,'span_char_start':a,'span_char_end':b,'n_vectors':len(qmats[iv]),'tentative_overlap_count':sum(bool(t[3]) for t in toks)})
    nvecs[v]=len(qmats[iv])
    for j,role in enumerate(['positive','unjudged_competitor']):
     did=r['positive_doc_id'] if j==0 else r['competitor_doc_id']
     argsbest,best,score=trace_matrix(qmats[iv],dmats[j])
     expected=float(r[('positive_score_' if j==0 else 'candidate_score_')+v])
     err=abs(score-expected);ok=err<=args.score_atol
     errors.append({'variant':v,'role':role,'doc_id':did,'expected':expected,'actual':score,'error':err,'pass':ok})
     for qi,(dj,con) in enumerate(zip(argsbest,best)):
      # Token labels are intentionally blank unless a vector-level alignment has been independently verified.
      raw.append(dict(case_id=case_id,model=args.model,seed_id=r['seed_id'],query_variant=v,document_role=role,
          query_vector_index=qi,doc_vector_argmax_index=int(dj),raw_maxsim_contribution=float(con),
          raw_score_sum_from_trace=score,n_query_scoring_vectors=len(qmats[iv]),normalized_score_per_query_vector=score/len(qmats[iv]),
          original_vs_cs_span_mapping_status=offset_status,query_token_text_IF_VERIFIED='',query_token_is_switched_span_IF_VERIFIED='',
          score_reproduction_absolute_error=err,score_reproduction_PASS=ok,cuda_checkpoint=CHECKPOINTS[args.model],
          encoder_version='ST_MultiVectorEncoder_or_PLAIDX_Checkpoint',tokenizer_offset_method=tokenizer_method,
          query_token_text_CANDIDATE=toks[qi][0], query_token_span_overlap_TENTATIVE=toks[qi][3] if offset_status.startswith('TENTATIVE') else '',
          token_mapping_warning='UNVERIFIED_VECTOR_TO_TEXT_ALIGNMENT; do not infer causal span contribution'))
   audit.update(score_checks=errors,query_alignment_diagnostics=mapping,
     raw_scoring_vector_counts=nvecs,
     max_abs_score_error=max(x['error'] for x in errors),
     maxsim_exact_reproduction=all(x['pass'] for x in errors),
     query_vector_mapping='UNVERIFIED; no content-word attribution allowed',
     fixed_doc_pair_labels='positive inherited unverified; competitor UNJUDGED not verified negative')
   if not audit['maxsim_exact_reproduction']:
    audit['status']='FAIL_SCORE_REPRODUCTION';status.write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')
    print('[FAIL score reproduction]',case_id,audit['max_abs_score_error'],flush=True)
    continue
   write_csv(target,raw,cols);audit['status']='PASS';status.write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')
   np.savez_compressed(args.out/f'{case_id}_embeddings.npz',q_original=qmats[0],q_cs=qmats[1],d_positive=dmats[0],d_unjudged_competitor=dmats[1])
   print(f'[PASS] {k}/{len(cases)} {case_id} score_err={audit["max_abs_score_error"]:.5g} Q lengths: {nvecs}',flush=True)
  except Exception as e:
   audit.update(status='ERROR',error=f'{type(e).__name__}: {e}')
   status.write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')
   raise
 print('Finished model',args.model,flush=True)

if __name__=='__main__':main()
