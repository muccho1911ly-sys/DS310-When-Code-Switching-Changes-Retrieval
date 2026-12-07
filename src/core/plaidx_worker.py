"""Run PLAID-X in an isolated Python environment; JSON interface to the Colab notebook.

The worker deliberately does not import sentence_transformers/pandas/ir_measures.
"""
import os, sys, json, gc, time, traceback
from pathlib import Path
import numpy as np
import torch
import psutil

os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

def save(path, obj):
    p=Path(path)
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    def convert(x):
        if isinstance(x,(np.integer,)): return int(x)
        if isinstance(x,(np.floating,)): return float(x)
        if isinstance(x,np.ndarray): return x.tolist()
        raise TypeError(str(type(x)))
    tmp.write_text(json.dumps(obj,ensure_ascii=False,default=convert),encoding='utf-8')
    tmp.replace(p)

DEVICE='cuda' if torch.cuda.is_available() else 'cpu'

def gpu_sync():
    if DEVICE=='cuda': torch.cuda.synchronize()

def to_np(x):
    return x.detach().float().cpu().numpy() if isinstance(x,torch.Tensor) else np.asarray(x,dtype=np.float32)

def to_vectors(x,n):
    if isinstance(x,tuple) and len(x)==1 and isinstance(x[0],list):x=x[0]
    if isinstance(x,list):
        if len(x)!=n: raise ValueError(f'Vector count {len(x)} != {n}')
        return [to_np(t) for t in x]
    a=to_np(x)
    if a.ndim==3 and a.shape[0]==n:return [a[k] for k in range(n)]
    if a.ndim==2 and n==1:return [a]
    raise ValueError(f'Unexpected vector shape {a.shape} for n={n}')

def mat_maxsim(qv,dv,doc_chunk):
    out=np.empty((len(qv),len(dv)),dtype=np.float32)
    with torch.inference_mode():
        for st in range(0,len(dv),doc_chunk):
            chunk=dv[st:st+doc_chunk]
            maxlen=max(len(v) for v in chunk)
            if maxlen==0:raise ValueError('Empty document vectors')
            dim=chunk[0].shape[-1]
            padded=torch.zeros((len(chunk),maxlen,dim),device=DEVICE,dtype=torch.float32)
            lengths=[]
            for j,v in enumerate(chunk):
                t=torch.as_tensor(v,device=DEVICE,dtype=torch.float32)
                padded[j,:len(t)]=t
                lengths.append(len(t))
            padding=torch.arange(maxlen,device=DEVICE)[None,:]>=torch.tensor(lengths,device=DEVICE)[:,None]
            for i,q in enumerate(qv):
                sims=torch.einsum('qd,bld->bql',torch.as_tensor(q,device=DEVICE,dtype=torch.float32),padded)
                out[i,st:st+len(chunk)]=to_np(sims.masked_fill(padding[:,None,:],float('-inf')).max(-1).values.sum(-1))
    return out

def ndcg(rels,rank,k):
    def dcg(vals): return sum(float(v)/np.log2(i+2) for i,v in enumerate(vals))
    ideal=sorted((float(v) for v in rels.values()),reverse=True)[:k]
    den=dcg(ideal)
    return float(dcg([rels.get(d,0) for d in rank[:k]])/den) if den>0 else float('nan')

def rr(rels,rank,k):
    return next((1.0/i for i,d in enumerate(rank[:k],start=1) if rels.get(d,0)>0),0.0)

def run(cfg,output_path):
    row={'model':cfg['model']['name'],'checkpoint':cfg['model']['checkpoint'],
         'backend':'plaidx-isolated','scope':cfg['model']['scope'],
         'status':'failed','error':'','maxsim_verified':False,
         'hidden_path_observed':False,'token_alignment_verified':False,
         'native_score_validation':'not tested', 'worker_python':sys.version.split()[0],
         'worker_torch':torch.__version__, 'worker_device':DEVICE}
    results={'technical':row,'quality':[],'ranking':[],'pilot_stats':[],'errors':{},'heatmap':None}
    def snapshot():save(output_path,results)
    snapshot()
    try:
        from importlib.metadata import version
        for package,field in [('PLAID-X','worker_plaidx'),('transformers','worker_transformers'),('huggingface-hub','worker_huggingface_hub')]:
            try:row[field]=version(package)
            except Exception:row[field]='unknown'
        from colbert.modeling.checkpoint import Checkpoint
        from colbert.infra import ColBERTConfig
        from colbert.modeling.colbert import colbert_score
        if DEVICE=='cuda':torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        print('[worker] loading checkpoint:',cfg['model']['checkpoint'],flush=True)
        model=Checkpoint(cfg['model']['checkpoint'],colbert_config=ColBERTConfig()).to(DEVICE).eval()
        gpu_sync()
        row['load_s']=time.perf_counter()-start
        row['model_peak_gib']=torch.cuda.max_memory_allocated()/2**30 if DEVICE=='cuda' else float('nan')
        row['model_allocated_gib']=torch.cuda.memory_allocated()/2**30 if DEVICE=='cuda' else float('nan')
        row['params_m']=sum(p.numel() for p in model.parameters())/1e6
        row['score_mode']=str(model.colbert_config.interaction)
        row['model_config_query_maxlen']=int(model.colbert_config.query_maxlen)
        row['model_config_doc_maxlen']=int(model.colbert_config.doc_maxlen)
        try:
            from huggingface_hub import model_info
            info=model_info(cfg['model']['checkpoint'])
            row['revision_sha']=info.sha
        except Exception as e:
            row['metadata_error']=f'{type(e).__name__}: {str(e)[:200]}'

        def encode_q(texts):
            return to_vectors(model.queryFromText(list(texts),bsize=min(cfg['query_batch'],len(texts)),to_cpu=True),len(texts))
        def encode_d(texts):
            # PLAID-X (plaid-x branch) returns a list of CPU tensors directly
            # when keep_dims=False. Passing to_cpu=True triggers a library bug:
            # Checkpoint.doc() calls .cpu() on that list (AttributeError).
            # This call uses the ORIGINAL model checkpoint, mask, and tensor path.
            if not texts:
                return []
            res=model.docFromText(
                list(texts), bsize=min(cfg['doc_batch'],len(texts)),
                keep_dims=False, to_cpu=False
            )
            if isinstance(res,tuple):
                res=res[0]
            vectors=to_vectors(res,len(texts))
            for idx,arr in enumerate(vectors):
                if arr.ndim!=2 or arr.shape[0]==0 or arr.shape[1]!=model.colbert_config.dim:
                    raise ValueError(f'Invalid document vectors[{idx}] shape: {arr.shape}')
                if not np.isfinite(arr).all():
                    raise ValueError(f'Non-finite document vectors[{idx}]')
            return vectors
        def tokenize_stats():
            tok=model.query_tokenizer.tok
            res={}
            for k,t in cfg['tech_queries'].items():
                try:res[k]=len(tok(t,add_special_tokens=False)['input_ids'])
                except Exception:res[k]=None
            return res
        row['raw_subwords']=tokenize_stats()
        # Observe backbone hidden states along the REAL query encoding path.
        bb=model.bert
        hidden={}
        old=getattr(bb.config,'output_hidden_states',None)
        def hook(_module,_inputs,outputs):
            hs=getattr(outputs,'hidden_states',None)
            if hs is not None and len(hs):
                hidden['hidden_layers']=len(hs)-1
                hidden['hidden_dim']=int(hs[-1].shape[-1]);hidden['hidden_seq']=int(hs[-1].shape[-2])
        handle=bb.register_forward_hook(hook)
        try:
            if old is not None:bb.config.output_hidden_states=True
            encode_q([cfg['tech_queries']['cs']]);gpu_sync()
            if hidden:
                row.update(hidden)
                row['hidden_path_observed']=True
                row['hidden_note']='Observed inside real query encoder; scoring alignment not verified'
            else:row['hidden_note']='Hook did not observe hidden_states'
        except Exception as e:row['hidden_note']=f'{type(e).__name__}: {str(e)[:150]}'
        finally:
            handle.remove()
            if old is not None:bb.config.output_hidden_states=old

        # Validate tokenizer indices against the actual scoring-vector path.
        # This is NOT word-span/character-offset alignment; that is a later RQ2 step.
        def check_scoring_token_alignment():
            reports={}
            tokenizer=model.raw_tokenizer
            for kind,text in [('query',cfg['tech_queries']['cs']),
                              ('document',cfg['tech_docs']['de_relevant'])]:
                trace={}
                def collect_ids(_module,args):
                    if args and isinstance(args[0],torch.Tensor):
                        trace['input_ids']=args[0].detach().cpu().clone()
                def collect_projection(_module,_args,output):
                    if isinstance(output,torch.Tensor):
                        trace['projected']=output.detach().float().cpu().clone()
                h_in=bb.register_forward_pre_hook(collect_ids)
                h_proj=model.linear.register_forward_hook(collect_projection)
                try:
                    scored=encode_q([text])[0] if kind=='query' else encode_d([text])[0]
                finally:
                    h_proj.remove();h_in.remove()
                ids=trace.get('input_ids'); proj=trace.get('projected')
                if ids is None or proj is None:
                    raise RuntimeError(f'{kind}: input ids or projection not observed on encoding path')
                if ids.shape[0]!=1 or proj.shape[0]!=1:
                    raise RuntimeError(f'{kind}: expected single-example batch')
                masked=model.mask(ids,skiplist=[] if kind=='query' else model.skiplist)
                mask=torch.tensor(masked,dtype=torch.bool).squeeze(0)
                prediction=torch.nn.functional.normalize(
                    proj[0]*mask[:,None].float(),p=2,dim=-1
                )
                if kind=='document':
                    prediction=prediction[mask]
                expected=prediction.numpy().astype(np.float32)
                observed=np.asarray(scored,dtype=np.float32)
                if expected.shape!=observed.shape:
                    raise AssertionError(f'{kind}: expected {expected.shape}, observed {observed.shape}')
                abs_error=float(np.max(np.abs(expected-observed)))
                matching=bool(np.allclose(expected,observed,rtol=2e-3,atol=2e-3))
                all_tokens=tokenizer.convert_ids_to_tokens(ids[0].tolist())
                score_tokens=[x for x,valid in zip(all_tokens,mask.tolist()) if valid]                     if kind=='document' else all_tokens
                reports[kind]={
                    'matching':matching,'max_abs_error':abs_error,
                    'scoring_vector_count':len(observed),'token_ids':ids[0].tolist(),
                    'scoring_tokens':score_tokens,'positions_kept':np.flatnonzero(mask.numpy()).tolist()
                }
            return reports
        try:
            aligned=check_scoring_token_alignment()
            row['scoring_alignment']=aligned
            row['token_alignment_verified']=all(v['matching'] for v in aligned.values())
            row['token_alignment_scope']='token-id/position -> scoring vectors; NOT character span offsets'
            row['span_offset_alignment_verified']=False
            row['token_alignment_note']='Validated both query and document projection/mask paths' if row['token_alignment_verified'] else 'Scoring vector comparison failed'
        except Exception as e:
            row['token_alignment_verified']=False
            row['token_alignment_note']=f'Not verified: {type(e).__name__}: {str(e)[:180]}'
            results['errors']['alignment_diagnostic']=traceback.format_exc()
        snapshot()
        if DEVICE=='cuda':torch.cuda.reset_peak_memory_stats()
        qtexts=list(cfg['tech_queries'].values());dtexts=list(cfg['tech_docs'].values())
        for _ in range(cfg['warmup']):
            encode_q(qtexts);encode_d(dtexts)
        timings=[]
        for _ in range(cfg['repeats']):
            gpu_sync(); t0=time.perf_counter()
            qvec=encode_q(qtexts);dvec=encode_d(dtexts)
            gpu_sync();timings.append(time.perf_counter()-t0)
        row.update(latency_trials=timings,encode_median_s=float(np.median(timings)),
                   encode_p25_s=float(np.percentile(timings,25)),
                   encode_p75_s=float(np.percentile(timings,75)),
                   encode_peak_gib=torch.cuda.max_memory_allocated()/2**30 if DEVICE=='cuda' else float('nan'),
                   q_tokens={k:len(v) for k,v in zip(cfg['tech_queries'],qvec)},
                   d_tokens={k:len(v) for k,v in zip(cfg['tech_docs'],dvec)},
                   embedding_dim=int(qvec[0].shape[-1]),scores_shape=[len(qvec),len(dvec)],status='loaded')
        score=mat_maxsim(qvec,dvec,cfg['score_doc_chunk'])
        results['heatmap']={'scores':score.tolist(), 'q_keys':list(cfg['tech_queries']),
                            'd_keys':list(cfg['tech_docs']),
                            'token_similarity':(qvec[1]@dvec[1].T)[:30,:40].tolist()}
        # Compare exact native ColBERT scoring with independent MaxSim, including
        # variable document lengths and the official document mask.
        try:
            if str(model.colbert_config.interaction).lower() != 'colbert':
                raise ValueError('Expected ColBERT MaxSim; checkpoint uses '+str(model.colbert_config.interaction))
            q=torch.as_tensor(qvec[0],device=DEVICE,dtype=torch.float32).unsqueeze(0)
            maxlen=max(len(x) for x in dvec)
            dim=q.shape[-1]
            model_dtype=torch.float16 if getattr(model,'use_gpu',False) and DEVICE=='cuda' else torch.float32
            docs=torch.zeros((len(dvec),maxlen,dim),device=DEVICE,dtype=model_dtype)
            mask=torch.zeros((len(dvec),maxlen,1),device=DEVICE,dtype=torch.bool)
            for j,arr in enumerate(dvec):
                docs[j,:len(arr)]=torch.as_tensor(arr,device=DEVICE,dtype=model_dtype)
                mask[j,:len(arr),0]=True
            with torch.inference_mode():
                native=colbert_score(q,docs,mask,model.colbert_config)
            actual=to_np(native).reshape(-1)
            expected=np.asarray(score[0],dtype=np.float32)
            if actual.shape!=expected.shape:
                raise AssertionError(f'Native scorer shape mismatch: {actual.shape} vs {expected.shape}')
            maxerror=float(np.max(np.abs(actual-expected)))
            row['maxsim_abs_error']=maxerror
            row['maxsim_verified']=bool(np.allclose(actual,expected,rtol=2e-3,atol=1e-2))
            row['native_score_validation']='passed' if row['maxsim_verified'] else 'failed'
            row['maxsim_native_scores']=actual.tolist()
            row['maxsim_manual_scores']=expected.tolist()
        except Exception as e:
            row['native_score_validation']=f'unverified: {type(e).__name__}: {str(e)[:120]}'
            results['errors']['native_scoring']=traceback.format_exc()
        row['status']='verified' if (row['maxsim_verified'] and row['hidden_path_observed'] and row['token_alignment_verified']) else 'partial'
        print('[worker] technical:',row['status'],row['native_score_validation'],flush=True)
        row['pilot_datasets_success']=0;row['pilot_datasets_failed']=0
        snapshot()
        for ds in cfg['datasets']:
            print('[worker] benchmark:',ds['name'],flush=True)
            try:
                keys=list(ds['documents']);texts=list(ds['documents'].values())
                qids=list(ds['queries'])
                if DEVICE=='cuda':torch.cuda.reset_peak_memory_stats()
                docs=[];gpu_sync();begin=time.perf_counter()
                for st in range(0,len(keys),cfg['doc_batch']):
                    docs.extend(encode_d(texts[st:st+cfg['doc_batch']]))
                gpu_sync();encode_docs_sec=time.perf_counter()-begin
                # Evaluate all docs in full selected corpus. Only the queries are sampled.
                qtime=0.;stime=0.;num_evaluated=0
                for st in range(0,len(qids),cfg['query_batch']):
                    batch=qids[st:st+cfg['query_batch']]
                    gpu_sync();start=time.perf_counter()
                    qv=encode_q([ds['queries'][qid] for qid in batch])
                    gpu_sync();qtime+=time.perf_counter()-start
                    gpu_sync();start=time.perf_counter()
                    scores=mat_maxsim(qv,docs,cfg['score_doc_chunk'])
                    gpu_sync();stime+=time.perf_counter()-start
                    for pos,qid in enumerate(batch):
                        sc=scores[pos]
                        if not np.all(np.isfinite(sc)):raise ValueError('Non finite score')
                        sorted_ids=np.lexsort((np.array(keys,dtype=str),-sc))
                        ranked=[keys[j] for j in sorted_ids[:cfg['top_k']]]
                        rels=ds['qrels'][qid]
                        if not any(doc in ds['documents'] and v>0 for doc,v in rels.items()):continue
                        res={'model':row['model'],'dataset':ds['name'],'language':ds['language'],
                             'qid':qid,'seed_id':ds['seed_id'][qid],
                             'variant':ds.get('query_meta',{}).get(qid,{}).get('variant','original'),
                             'pair_id':ds.get('query_meta',{}).get(qid,{}).get('pair_id',''),
                             'ndcg10':ndcg(rels,ranked,cfg['top_k']),
                             'rr10':rr(rels,ranked,cfg['top_k']),
                             'n_corpus':len(keys),'label_type':ds['label_type']}
                        results['quality'].append(res)
                        for ix,did in enumerate(ranked):
                            results['ranking'].append({'model':row['model'],'dataset':ds['name'],
                              'qid':qid,'doc_id':did,'rank':ix+1,'score':float(sc[sorted_ids[ix]])})
                        num_evaluated+=1
                results['pilot_stats'].append({'model':row['model'],'dataset':ds['name'],
                    'n_documents':len(keys),'n_queries':num_evaluated,
                    'document_encode_sec':encode_docs_sec,'query_encode_sec':qtime,
                    'scoring_sec':stime,'evaluation_kind':ds['retrieval_mode'],
                    'corpus_complete':True,
                    'peak_vram_gib':torch.cuda.max_memory_allocated()/2**30 if DEVICE=='cuda' else float('nan')})
                row['pilot_datasets_success']+=1
                print('[worker] benchmark done:',ds['name'],num_evaluated,'queries',flush=True)
                snapshot()
            except Exception as ex:
                row['pilot_datasets_failed']+=1
                results['errors'][str(ds['name'])]=traceback.format_exc()
                snapshot()
        results['technical']=row
        snapshot()
        del model
        gc.collect()
        if DEVICE=='cuda':torch.cuda.empty_cache()
    except Exception as exc:
        row['status']='failed';row['error']=f'{type(exc).__name__}: {exc}'[:500]
        results['errors']['worker']=traceback.format_exc()
        snapshot()
    return results

if __name__=='__main__':
    conf_path,out_path=sys.argv[1:3]
    config=json.loads(Path(conf_path).read_text(encoding='utf-8'))
    run(config,out_path)
