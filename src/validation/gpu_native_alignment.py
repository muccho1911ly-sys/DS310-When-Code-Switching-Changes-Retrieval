"""G3.3: inspect *native* encoder token IDs using forward hooks, compare fresh vector
embeddings to the actual Stage5 NPZ, generate candidate vector-to-token mapping.
Only mapping backed by a demonstrated source-vector correspondence is called
VERIFIED. The conservative default here is CANDIDATE, never automatically verified.
"""
import argparse,csv,json,sys,platform,hashlib,collections
from pathlib import Path
import numpy as np
from pipeline_core import write_csv,write_json,read_csv
from retrieval import create_model,encode_queries,encode_docs
from model_loader import CHECKPOINTS


def choose_tokenizer(model,model_name):
 from transformers import AutoTokenizer
 candidates=[]
 for obj in [model,getattr(model,'query_tokenizer',None),getattr(model,'tokenizer',None)]:
  if obj is None:continue
  for child in [obj,getattr(obj,'tok',None),getattr(obj,'tokenizer',None)]:
   if child is not None and hasattr(child,'convert_ids_to_tokens'):
    candidates.append(child)
 # Preserve model-native priority. Explicit checkpoint HF auto tokenizer is fallback.
 for tok in candidates:
  if getattr(tok,'is_fast',False):return tok,'model_native_fast'
 try:
  t=AutoTokenizer.from_pretrained(CHECKPOINTS[model_name],use_fast=True,trust_remote_code=(model_name=='jina'))
  if getattr(t,'is_fast',False):return t,'HF_checkpoint_fast'
 except Exception as e: print('[WARN HF tokenizer fallback failed]',str(e)[:250],flush=True)
 return (candidates[0],'model_native_slow') if candidates else (None,'unavailable')


def hook_word_ids(model,action):
 """Capture IDs that *actually reached* a learned word embedding layer.
 NOT a reconstruction from separately tokenizing query text.
 """
 import torch
 records=[];handles=[]
 for name,module in model.named_modules():
  if isinstance(module,torch.nn.Embedding) and ('word_embeddings' in name.lower() or ('embed_tokens' in name.lower())):
   def listener(mod,args,name=name):
    if args and isinstance(args[0],torch.Tensor) and args[0].ndim in (1,2):
     ids=args[0].detach().cpu().numpy().reshape(-1).tolist()
     records.append({'module':name,'ids':[int(x) for x in ids]})
   handles.append(module.register_forward_pre_hook(listener))
 try: value=action()
 finally:
  for h in handles:h.remove()
 return value,records


def offsets_map(tok,text,native_ids):
 """Find an exact *unique contiguous* text token ID sequence within captured IDs.
 Prefix/special and query-expansion tokens are left unmapped.
 """
 if not native_ids or tok is None or not getattr(tok,'is_fast',False):return {},'NO_FAST_NATIVE_TOKENIZER'
 try:
  obj=tok(text,add_special_tokens=False,return_offsets_mapping=True,truncation=False)
  items=list(obj['input_ids']);ofs=list(obj['offset_mapping'])
  if not items:return {},'EMPTY_TEXT_TOKENS'
  # Some checkpoint query frontends truncate input text. Match longest prefix >= 2 tokens.
  matched=[]
  for L in range(len(items),1,-1):
   starts=[i for i in range(len(native_ids)-L+1) if native_ids[i:i+L]==items[:L]]
   if len(starts)==1:
    start=starts[0]
    matched=[(start+j,int(a),int(b),int(items[j])) for j,(a,b) in enumerate(ofs[:L])]
    break
  if not matched:return {},'NO_UNIQUE_EXACT_TOKEN_ID_MATCH'
  mapped={i:{'start':a,'end':b,'text':text[a:b],'token_id':tid} for i,a,b,tid in matched}
  status='EXACT_NATIVE_INPUT_ID_SEQUENCE_WITH_OFFSETS' if len(matched)==len(items) else 'TRUNCATED_NATIVE_INPUT_SEQUENCE_MATCH'
  return mapped,status
 except Exception as e:return {},'OFFSET_MAPPING_ERROR:'+type(e).__name__


def get_bounds(text,span,orig=None):
 if orig is not None and str(orig).strip()!='':
  a=int(float(orig));b=a+len(span)
  if text[a:b]==span:return a,b,'GOLD_OFFSETS'
 places=[];st=0
 while True:
  i=text.find(span,st)
  if i<0:break
  places.append(i);st=i+1
 if len(places)==1:return places[0],places[0]+len(span),'UNIQUE_LITERAL'
 return -1,-1,'MISSING_OR_AMBIGUOUS_SPAN'


def best_capture(records,nvec):
 """Require exactly one embedding ID record of scoring-vector length. 
 This is evidence of input tokens, NOT proof of vector order through projection.
 """
 found=[r for r in records if len(r['ids'])==nvec]
 if len(found)==1:return found[0],'ONE_NATIVE_CAPTURE_COUNT_MATCH'
 return None,f'CAPTURE_AMBIGUOUS_OR_MISMATCH_n{len(records)}_matches{len(found)}'


def run(root,out,model_name,max_cases=0):
 root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
 rows=[r for r in read_csv(root/'rq2/rq2_gpu_inputs.csv') if r['model']==model_name]
 if max_cases>0:rows=rows[:max_cases]
 assert rows
 import torch
 assert torch.cuda.is_available(),'Enable Kaggle GPU'
 torch.backends.cuda.matmul.allow_tf32=False
 model,device=create_model(model_name,'cuda')
 tokenizer,tok_source=choose_tokenizer(model,model_name)
 native=[];audits=[]
 for k,r in enumerate(rows,1):
  case=r['case_id']; old=np.load(root/'rq2_embeddings'/model_name/(case+'_embeddings.npz'))
  q_meta={};doc_meta={}
  for variant,key in [('original','original_query'),('cs','cs_query')]:
   text=r[key]
   qs,caps=hook_word_ids(model,lambda text=text: encode_queries(model,model_name,[text])[0])
   oldvec=old['q_original' if variant=='original' else 'q_cs']
   assert qs.shape==oldvec.shape, (case,variant,'different vector shape')
   maxerr=float(np.max(np.abs(qs-oldvec)))
   cosine=np.sum(qs*oldvec,axis=1)/(np.linalg.norm(qs,axis=1)*np.linalg.norm(oldvec,axis=1)+1e-12)
   mincos=float(cosine.min())
   cap,status=best_capture(caps,len(qs))
   ids=cap['ids'] if cap else []
   mapping,offset_status=offsets_map(tokenizer,text,ids)
   span=r['source_span_en'] if variant=='original' else r['target_span_de']
   a,b,spanstatus=get_bounds(text,span,r['en_char_start'] if variant=='original' else None)
   q_meta[variant]={'mat':qs,'ids':ids,'mapping':mapping,'offset_status':offset_status,'capture_status':status,
    'max_abs_diff_vs_stage5':maxerr,'min_cosine_vs_stage5':mincos,'span_start':a,'span_end':b,'span_located':spanstatus}
  for role,field in [('positive','positive_text'),('unjudged_competitor','candidate_text')]:
   text=r[field]
   dm,caps=hook_word_ids(model,lambda text=text: encode_docs(model,model_name,[text])[0])
   oldvec=old['d_positive' if role=='positive' else 'd_unjudged_competitor']
   assert dm.shape==oldvec.shape,(case,role,'different document vectors')
   err=float(np.max(np.abs(dm-oldvec)))
   cap,status=best_capture(caps,len(dm))
   ids=cap['ids'] if cap else []
   mapping,ofs=offsets_map(tokenizer,text,ids)
   doc_meta[role]={'ids':ids,'mapping':mapping,'capture_status':status,'offset_status':ofs,'max_abs_diff_vs_stage5':err}
  audits.append({'case_id':case,'model':model_name,'tokenizer_source':tok_source,
   'original_q_capture_status':q_meta['original']['capture_status'],'cs_q_capture_status':q_meta['cs']['capture_status'],
   'original_q_offset_status':q_meta['original']['offset_status'],'cs_q_offset_status':q_meta['cs']['offset_status'],
   'q_original_vec_max_diff':q_meta['original']['max_abs_diff_vs_stage5'],'q_cs_vec_max_diff':q_meta['cs']['max_abs_diff_vs_stage5'],
   'doc_positive_vec_max_diff':doc_meta['positive']['max_abs_diff_vs_stage5'],'doc_competitor_vec_max_diff':doc_meta['unjudged_competitor']['max_abs_diff_vs_stage5'],
   'verified_vector_to_lexical_token':'NO','reason':'Captured word embedding IDs and vector count are useful diagnostics but no proof that late-interaction projection preserves native ID positions or padding semantics.'})
  for variant,role in [(v,d) for v in ('original','cs') for d in ('positive','unjudged_competitor')]:
   q=q_meta[variant];d=doc_meta[role]
   qmat=q['mat'];dmat=old['d_positive' if role=='positive' else 'd_unjudged_competitor']
   mm=qmat@dmat.T
   best_idx=mm.argmax(axis=1);vals=mm[np.arange(len(qmat)),best_idx]
   for qi,(dj,val) in enumerate(zip(best_idx,vals)):
    item=q['mapping'].get(qi);docitem=d['mapping'].get(int(dj))
    spanflag=('CANDIDATE_YES' if item and item['start']<q['span_end'] and item['end']>q['span_start'] else 'CANDIDATE_NO') if item else 'UNKNOWN'
    native.append({'case_id':case,'model':model_name,'seed_id':r['seed_id'],'variant':variant,'document_role':role,
       'query_vector_index':qi,'doc_vector_argmax_index':int(dj),'raw_maxsim_contribution':float(val),
       'query_native_token_id':q['ids'][qi] if qi<len(q['ids']) else '',
       'query_token_text_CANDIDATE':item['text'] if item else '',
       'query_char_start_CANDIDATE':item['start'] if item else '', 'query_char_end_CANDIDATE':item['end'] if item else '',
       'doc_token_text_CANDIDATE':docitem['text'] if docitem else '',
       'span_overlap_CANDIDATE':spanflag,'query_capture_status':q['capture_status'],
       'query_offset_status':q['offset_status'],'doc_capture_status':d['capture_status'],
       'token_alignment_verified':'NO','relevance_status':'unjudged competitor is NOT verified negative'})
  print(f'[TOKEN TRACE] {model_name} {k}/{len(rows)} {case}',flush=True)
 write_csv(out/f'{model_name}_native_token_candidates.csv',list(native[0]),native)
 write_csv(out/f'{model_name}_alignment_audit.csv',list(audits[0]),audits)
 write_json(out/f'{model_name}_alignment_summary.json',{'model':model_name,'cases_processed':len(audits),'tokenizer_source':tok_source,
  'native_candidate_rows':len(native),'fully_verified_vector_to_token_cases':0,
  'warning':'Do not claim lexical attribution. This dataset is a native-ID/offset candidate for manual or model-architecture verification.',
  'gpu_model':torch.cuda.get_device_name(0),'pytorch':torch.__version__})
 del model
 print('GPU token diagnostics completed',model_name,len(audits),'cases',flush=True)

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--out',required=True);ap.add_argument('--model',required=True,choices=['jina','colbertv2','colbertx']);ap.add_argument('--max-cases',type=int,default=0)
 a=ap.parse_args();run(a.root,a.out,a.model,a.max_cases)
