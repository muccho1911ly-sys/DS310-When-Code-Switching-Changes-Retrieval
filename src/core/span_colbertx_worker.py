# Worker chạy duy nhất ColBERT-X trong Python 3.11 tách khỏi kernel Colab.
import os,sys,json,traceback
from pathlib import Path
import numpy as np
import torch

INPUT=Path(sys.argv[1]); OUTPUT=Path(sys.argv[2])
cfg=json.loads(INPUT.read_text(encoding='utf-8'))
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'

def write(data): OUTPUT.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
def tonp(t):
    return t.detach().float().cpu().numpy() if isinstance(t,torch.Tensor) else np.asarray(t,dtype=np.float32)

def coverage(text,a,b,offs):
    hit=[];mask=np.zeros(b-a,dtype=bool)
    for i,(s,e) in enumerate(offs):
        s=int(s);e=int(e)
        if max(a,s)<min(b,e):
            hit.append(i);mask[max(a,s)-a:min(b,e)-a]=True
    misses=[i for i,seen in enumerate(mask) if not seen and not text[a+i].isspace()]
    if not hit or misses:raise AssertionError('Offset chưa phủ span: '+str(misses))
    return hit

def main():
    from colbert.modeling.checkpoint import Checkpoint
    from colbert.infra import ColBERTConfig
    from colbert.modeling.colbert import colbert_score
    query=cfg['query'];span=cfg['span'];doc=cfg['document']
    a=query.index(span);b=a+len(span)
    model=Checkpoint(cfg['checkpoint'],colbert_config=ColBERTConfig()).to(DEVICE).eval()
    if str(model.colbert_config.interaction).lower()!='colbert':
        raise AssertionError('Unsupported non-MaxSim interaction')

    # Trace input IDs and projected vectors from the *real query encoding path*.
    trace={}
    def pre_hook(_module,args):
        if args and isinstance(args[0],torch.Tensor):trace['ids']=args[0].detach().cpu().clone()
    def proj_hook(_module,args,output):
        if isinstance(output,torch.Tensor):trace['projection']=output.detach().float().cpu().clone()
    h1=model.bert.register_forward_pre_hook(pre_hook)
    h2=model.linear.register_forward_hook(proj_hook)
    try:
        with torch.inference_mode():
            scored=model.queryFromText([query],bsize=1,to_cpu=True)
        qvec=tonp(scored[0]);ids=trace['ids'][0].numpy().astype(int)
        projected=tonp(trace['projection'][0]);
    finally:
        h1.remove();h2.remove()

    qmask=np.asarray(model.mask(torch.as_tensor(ids[None,:]),skiplist=[])[0],dtype=bool)
    expected=torch.nn.functional.normalize(torch.as_tensor(projected)*torch.as_tensor(qmask[:,None],dtype=torch.float32),p=2,dim=-1).numpy()
    if qvec.shape!=expected.shape or not np.allclose(qvec,expected,rtol=3e-3,atol=3e-3):
        raise AssertionError('Projection/mask không đối chiếu được với queryFromText scoring vectors')

    # Reproduce QueryTokenizer.tensorize: prepend '. ', replace marker at position 1,
    # replace PAD with MASK, with the very same tokenizer and query_maxlen.
    tok=model.query_tokenizer.tok
    if not getattr(tok,'is_fast',False):
        raise RuntimeError('ColBERT-X tokenizer hiện không cung cấp offset_mapping (is_fast=False)')
    qt=tok('. '+query,padding='max_length',truncation=True,
           max_length=int(model.colbert_config.query_maxlen),return_offsets_mapping=True,return_tensors='pt')
    exp=qt['input_ids'].clone()
    exp[:,1]=model.query_tokenizer.Q_marker_token_id
    exp[exp==model.query_tokenizer.pad_token_id]=model.query_tokenizer.mask_token_id
    if not np.array_equal(exp[0].cpu().numpy().astype(int),ids):
        raise AssertionError('Không tái tạo đúng input_ids của query tokenizer ColBERT-X')
    offs=qt['offset_mapping'][0].tolist()
    # Offsets are positions in '. '+query, shift -2. The marker at index 1 is NOT a lexical token.
    shifted=[]
    for ix,(s,e) in enumerate(offs):
        s,e=int(s),int(e)
        if ix<=1 or (s==0 and e==0) or e<=2:
            shifted.append((-1,-1))
        else:
            shifted.append((s-2,e-2))
    matched=coverage(query,a,b,shifted)
    if not all(qmask[i] for i in matched):
        raise AssertionError('Một số subword bị loại khỏi scoring mask')

    # docFromText bsize+keep_dims=False returns list of CPU tensors; to_cpu=True is buggy.
    with torch.inference_mode():
        dout=model.docFromText([doc],bsize=1,keep_dims=False,to_cpu=False)
    if isinstance(dout,tuple):dout=dout[0]
    dvec=tonp(dout[0]) if isinstance(dout,(list,tuple)) else tonp(dout[0])
    if qvec.ndim!=2 or dvec.ndim!=2 or qvec.shape[1]!=dvec.shape[1]:
        raise AssertionError('Shape Q/D vectors không hợp lệ')
    sim=qvec.astype(np.float32)@dvec.astype(np.float32).T
    max_each=sim.max(axis=1)
    manual=float(max_each.sum())
    doc_t=torch.as_tensor(dvec,device=DEVICE)
    Q=torch.as_tensor(qvec,device=DEVICE).unsqueeze(0)
    D=doc_t.unsqueeze(0)
    document_mask=torch.ones((1,len(dvec),1),device=DEVICE,dtype=torch.bool)
    with torch.inference_mode():
        native=float(tonp(colbert_score(Q,D,document_mask,model.colbert_config)).reshape(-1)[0])
    if not np.isclose(manual,native,rtol=3e-3,atol=2e-2):
        raise AssertionError(f'MaxSim manual={manual} != native={native}')
    # The query output keeps every query_maxlen position: 1:1 from qids to scoring vector.
    rows=[]
    tokens=tok.convert_ids_to_tokens(ids.tolist())
    selected=set(matched)
    for j,(token,(s,e),value) in enumerate(zip(tokens,shifted,max_each)):
        rows.append({'model':'ColBERT-X','scoring_idx':j,'encoder_token_idx':j,
                     'token':token,'char_start':s,'char_end':e,
                     'is_span':j in selected,'maxsim_contribution':float(value)})
    span_c=float(sum(row['maxsim_contribution'] for row in rows if row['is_span']))
    rest_c=float(sum(row['maxsim_contribution'] for row in rows if not row['is_span']))
    if not np.isclose(span_c+rest_c,native,rtol=3e-3,atol=2e-2):
        raise AssertionError('Span+rest không bằng điểm MaxSim')
    return {'model':'ColBERT-X','checkpoint':cfg['checkpoint'],'status':'PASS',
            'query':query,'span':span,'document':doc,'char_start':a,'char_end':b,
            'span_tokens':[tokens[i] for i in matched],
            'encoder_token_positions':matched,'scoring_vector_indices':matched,
            'span_vector_count':len(matched),'total_scoring_vectors':len(qvec),
            'span_contribution':span_c,'rest_contribution':rest_c,
            'maxsim_manual':manual,'maxsim_native':native,'maxsim_abs_error':abs(manual-native),
            'mode':'maxsim','note':'PASS trên mẫu; exact input IDs + projection/mask + official scorer'},rows

try:
    summary,rows=main()
    write({'summary':summary,'records':rows})
    print('ColBERT-X: PASS | scoring indices =',summary['scoring_vector_indices'])
except Exception as exc:
    err={'model':'ColBERT-X','checkpoint':cfg['checkpoint'],'status':'UNVERIFIED',
         'error':f'{type(exc).__name__}: {exc}','traceback':traceback.format_exc()}
    write({'summary':err,'records':[]})
    traceback.print_exc()
    sys.exit(1)
