#!/usr/bin/env python3
"""Checkpoint-tokenizer contextual subword fragmentation on all 1,041 pairs.
Not necessarily the model's scoring vector sequence; explicitly separate tokenizer counts from ColBERT expansion.
"""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
from model_loader import CHECKPOINTS
from rq2_maxsim_gpu_trace import get_optional_tokenizer,span_bounds

def main():
 p=argparse.ArgumentParser();p.add_argument('--model',choices=['jina','colbertv2','colbertx'],required=True)
 p.add_argument('--gold',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
 p.add_argument('--device',default='cuda');args=p.parse_args()
 from retrieval import create_model
 # Prefer tokenizer from published checkpoint; fall back to model-native tokenizer.
 checkpoint=CHECKPOINTS[args.model]
 model=None
 try:
  from transformers import AutoTokenizer
  tokenizer=AutoTokenizer.from_pretrained(checkpoint,trust_remote_code=True,use_fast=True)
  source='AutoTokenizer.from_pretrained '+checkpoint
  if not tokenizer.is_fast:raise RuntimeError('Slow tokenizer offsets are unavailable')
 except Exception:
  model,_=create_model(args.model,args.device)
  tokenizer,source=get_optional_tokenizer(model,checkpoint)
 if tokenizer is None:raise RuntimeError('Could not retrieve a FAST checkpoint tokenizer; refusing to fabricate subword counts')
 with args.gold.open(encoding='utf-8-sig',newline='') as f: gold=list(csv.DictReader(f))
 assert len(gold)==1041
 rows=[]
 for r in gold:
  orig=r['original_query'];cs=r['cs_query'];span_en=r['source_span_en'];span_de=r['target_span_de']
  a,b,src_stat=span_bounds(orig,span_en,original=True,orig_start=r['en_char_start'])
  u,v,tgt_stat=span_bounds(cs,span_de)
  out=dict(seed_id=r['seed_id'],pair_id=r['pair_id'],model=args.model,tokenizer_checkpoint=checkpoint,
           tokenizer_source=source,original_span_status=src_stat,cs_span_status=tgt_stat,source_word_count=len(span_en.split()),target_word_count=len(span_de.split()))
  for vname,text,x,y in [('en',orig,a,b),('de',cs,u,v)]:
   if x<0 or y<=x:
    out[f'{vname}_subword_count']=None;out[f'{vname}_full_query_subword_count']=None;out[f'{vname}_tokenization_status']='SPAN_NOT_LOCATED';continue
   try:
    raw=tokenizer(text,add_special_tokens=True,return_offsets_mapping=True,truncation=False)
    offs=raw['offset_mapping']
    eligible=[(int(s),int(e)) for s,e in offs if e>s]
    n=sum(int(e>x and s<y) for s,e in eligible)
    out[f'{vname}_subword_count']=n;out[f'{vname}_full_query_subword_count']=len(eligible)
    out[f'{vname}_tokenization_status']='PASS_CONTEXTUAL_FAST_OFFSETS' if n>0 else 'ZERO_OVERLAP'
   except Exception as e:
    out[f'{vname}_subword_count']=None;out[f'{vname}_full_query_subword_count']=None;out[f'{vname}_tokenization_status']=f'ERROR_{type(e).__name__}'
  if out.get('en_subword_count') is not None and out.get('de_subword_count') is not None:
   out['subword_count_delta_de_minus_en']=out['de_subword_count']-out['en_subword_count']
   out['subword_fragmentation_en_per_word']=out['en_subword_count']/max(1,out['source_word_count'])
   out['subword_fragmentation_de_per_word']=out['de_subword_count']/max(1,out['target_word_count'])
   out['subword_fragmentation_ratio_de_over_en']=out['subword_fragmentation_de_per_word']/max(out['subword_fragmentation_en_per_word'],1e-6)
  else:
   out['subword_count_delta_de_minus_en']='';out['subword_fragmentation_en_per_word']='';out['subword_fragmentation_de_per_word']='';out['subword_fragmentation_ratio_de_over_en']=''
  rows.append(out)
 args.out.mkdir(parents=True,exist_ok=True)
 output=args.out/f'subword_features_{args.model}.csv'
 with output.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 audit={'model':args.model,'n_expected':1041,'n_records':len(rows),'n_ok':sum(r.get('en_tokenization_status')=='PASS_CONTEXTUAL_FAST_OFFSETS' and r.get('de_tokenization_status')=='PASS_CONTEXTUAL_FAST_OFFSETS' for r in rows), 'tokenization_source':source,'caveat':'Tokenization of full query with fast offset mapping; does NOT prove mapping to late-interaction query scoring vectors or query expansion.'}
 (args.out/f'subword_features_{args.model}.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(audit,indent=2),flush=True)

if __name__=='__main__':main()
