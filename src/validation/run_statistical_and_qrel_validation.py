#!/usr/bin/env python3
"""Phase 3, reproducible POST-HOC validation using *actual* Phase 2/3 outputs.

Inputs are committed CSV files in ../00_inputs. No relevance label is fabricated.
Bootstrap/sign-flip tests use the semantic seed as the sampling unit. All tests
are exploratory/post-hoc (the confirmation partition has already been viewed).
"""
from __future__ import annotations
import csv, json, math, os, hashlib, re, difflib
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
from scipy.stats import spearmanr, norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent.parent
INPUT=ROOT/'00_inputs'; TABLE=ROOT/'01_tables'; FIG=ROOT/'02_figures'; CONFIG=ROOT/'06_configs'
for folder in (TABLE, FIG, CONFIG): folder.mkdir(parents=True,exist_ok=True)
SEED=20261119; RNG=np.random.default_rng(SEED); B=3000; P=6000
MODELS=['jina','colbertx','colbertv2']; CORPORA=['A','B']

def read(name):
 with (INPUT/name).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def write(name,rows,fields=None):
 path=TABLE/name; rows=list(rows)
 if fields is None:
  fields=list(rows[0]) if rows else []
  fields+=sorted({k for r in rows for k in r.keys()}-set(fields))
 with path.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
 return path

def num(v,default=float('nan')):
 try:return float(v)
 except (TypeError,ValueError):return default

def finite(v):return np.isfinite(v)
def ci(values,b=B):
 a=np.array(values,dtype=float);a=a[np.isfinite(a)];n=len(a)
 if n==0:return (float('nan'),float('nan'))
 ix=RNG.integers(0,n,size=(b,n));boots=a[ix].mean(axis=1)
 return tuple(float(x) for x in np.quantile(boots,[0.025,0.975]))
def p_signflip(values,reps=P):
 a=np.array(values,dtype=float);a=a[np.isfinite(a)];n=len(a)
 if n==0:return float('nan')
 observed=abs(a.mean());null=np.abs((RNG.choice([-1.,1.],size=(reps,n))*a).mean(axis=1))
 return float((1+np.count_nonzero(null>=observed-1e-15))/(reps+1))
def bh(values):
 vals=np.array([float(x) if np.isfinite(x) else 1. for x in values]);order=np.argsort(vals);n=len(vals);out=np.empty(n);q=1.0
 for pos in range(n-1,-1,-1):
  idx=order[pos];q=min(q,vals[idx]*n/(pos+1));out[idx]=q
 return out.tolist()
def aggregate(values,label=None,with_p=True):
 a=np.asarray(values,dtype=float);a=a[np.isfinite(a)];n=len(a);lo,hi=ci(a)
 return {'n':n,'mean':float(np.mean(a)) if n else float('nan'),'median':float(np.median(a)) if n else float('nan'),
  'ci95_low':lo,'ci95_high':hi,'p_signflip_two_sided':p_signflip(a) if with_p and n else '',
  'positive_fraction':float(np.mean(a>1e-10)) if n else '', 'negative_fraction':float(np.mean(a<-1e-10)) if n else '',
  'zero_fraction':float(np.mean(np.isclose(a,0,atol=1e-10))) if n else '',
  'interpretation_gate':'LOW_N_EXPLORATORY' if n<20 else 'DESCRIPTIVE_POST_HOC'}
def wn(s): return re.findall(r"\b\w+\b",s.lower(),flags=re.UNICODE)
def jacc(a,b):
 aa=set(wn(a));bb=set(wn(b)); return len(aa&bb)/len(aa|bb) if aa|bb else 1.
def sim(a,b):return difflib.SequenceMatcher(None,a.casefold(),b.casefold()).ratio()
def sv(v):return str(v).strip().lower()

def hc3_ols(X,y):
 X=np.asarray(X,dtype=float);y=np.asarray(y,dtype=float);n,p=X.shape
 coef=np.linalg.lstsq(X,y,rcond=1e-10)[0];res=y-X@coef
 XtXi=np.linalg.pinv(X.T@X,rcond=1e-10)
 hat=np.clip(np.sum((X@XtXi)*X,axis=1),0,0.999999)
 scaled=(res/(1-hat))**2
 covariance=XtXi@((X.T*scaled)@X)@XtXi
 se=np.sqrt(np.maximum(np.diag(covariance),0));z=np.divide(coef,se,out=np.zeros_like(coef),where=se>0)
 pval=2*norm.sf(np.abs(z));y_var=float(np.sum((y-y.mean())**2));r2=1-float(np.sum(res**2))/y_var if y_var>0 else float('nan')
 return coef,se,pval,r2,float(np.linalg.cond(X))

raw=read('rq1_with_subwords.csv'); scenario=read('sensitivity_scenarios.csv'); trace=read('maxsim_trace.csv'); cases=read('rq2_case_selection.csv'); gaps=read('rq2_fixed_document_margins.csv'); reprod=read('rq2_reproduction.csv'); review=read('review_blind_80.csv'); top1=read('unjudged_top1.csv')
assert len(raw)==6246, f'RQ1 rows: {len(raw)}';assert len(scenario)==18738, len(scenario)
assert len(trace)==4608,len(trace);assert len(cases)==36,len(cases);assert len(gaps)==36,len(gaps);assert len(reprod)==144,len(reprod);assert len(review)==80,len(review)
ids={(r['corpus'],r['model'],r['seed_id']) for r in raw};assert len(ids)==len(raw)
assert {r['model'] for r in raw}==set(MODELS) and {r['corpus'] for r in raw}==set(CORPORA)
assert len({r['seed_id'] for r in raw})==1041
for r in raw:
 r['delta_ndcg10_float']=num(r['delta_ndcg10']);r['baseline_ndcg']=num(r['original_ndcg10']);
 r['lexical_char_similarity']=sim(r['original_query'],r['cs_query']);r['lexical_word_jaccard']=jacc(r['original_query'],r['cs_query'])
 r['original_word_len']=len(wn(r['original_query']));r['en_subword_delta']=num(r.get('subword_count_delta_de_minus_en',''))
 r['source_word_len']=num(r['source_n_words']);r['relative_position']=num(r['source_rel_pos']);
 r['baseline_perfect']=r['baseline_ndcg']>=1-1e-10

# 01: full per-seed derived features for downstream RQ1.
cols=['corpus','model','seed_id','pair_id','data_split','original_query','cs_query','span_type','head_pos','ner_label','switch_position','source_span_en','target_span_de','source_n_words','source_rel_pos',
      'original_ndcg10','cs_ndcg10','delta_ndcg10','original_rr10','cs_rr10','delta_rr10','original_hit10','cs_hit10','delta_hit10',
      'top10_jaccard','top1_unjudged_original','top1_unjudged_cs','subword_count_delta_de_minus_en','lexical_char_similarity','lexical_word_jaccard','original_word_len','baseline_perfect']
write('g3_rq1_seed_level_features.csv',raw,cols)

# 02: Paired effect across corpus/model/split and three metric families; seed-level paired inference.
effects=[]
for corpus in CORPORA:
 for model in MODELS:
  for split in ['all','exploration','development','confirmation']:
   subset=[r for r in raw if r['corpus']==corpus and r['model']==model and (split=='all' or r['data_split']==split)]
   for metric in ['ndcg10','rr10','hit10']:
    stats=aggregate([num(r[f'delta_{metric}']) for r in subset]);effects.append(dict(corpus=corpus,model=model,split=split,metric='delta_'+metric,**stats))
write('g3_paired_effects_inference.csv',effects)
# Compact paper-facing table, with methodological status explicitly encoded.
main_rows=[]
for corpus in CORPORA:
 for model in MODELS:
  r=next(x for x in effects if x['corpus']==corpus and x['model']==model and x['split']=='confirmation' and x['metric']=='delta_ndcg10')
  main_rows.append(dict(corpus=corpus,model=model,split='confirmation',n=r['n'],delta_ndcg10=r['mean'],ci95_low=r['ci95_low'],ci95_high=r['ci95_high'],
                        paired_p_signflip=r['p_signflip_two_sided'],qrels='SPARSE_INHERITED_NOT_HUMAN_READJUDICATED',inference='POST_HOC_CONFIRMED_SPLIT_PREVIOUSLY_VIEWED'))
write('g3_main_results_paper.csv',main_rows)

# 03: Paired contrasts across A/B (do NOT treat two sets as independent observations).
corpus_contrasts=[]
for model in MODELS:
 for split in ['all','confirmation','exploration','development']:
  aa={r['seed_id']:r for r in raw if r['model']==model and r['corpus']=='A' and (split=='all' or r['data_split']==split)}
  bb={r['seed_id']:r for r in raw if r['model']==model and r['corpus']=='B' and (split=='all' or r['data_split']==split)}
  assert aa.keys()==bb.keys()
  for metric in ['ndcg10','rr10','hit10']:
   arr=[num(bb[k]['delta_'+metric])-num(aa[k]['delta_'+metric]) for k in sorted(aa)]
   corpus_contrasts.append(dict(model=model,split=split,metric='delta_'+metric,comparison='B_minus_A',**aggregate(arr)))
write('g3_corpus_AB_paired_contrasts.csv',corpus_contrasts)

# 04: paired model contrasts (same seed). BH-FDR across the primary B confirmation nDCG family.
models_contrasts=[]
for corpus in CORPORA:
 for split in ['all','confirmation']:
  lookup={(r['model'],r['seed_id']):r for r in raw if r['corpus']==corpus and (split=='all' or r['data_split']==split)}
  for i,m1 in enumerate(MODELS):
   for m2 in MODELS[i+1:]:
    for metric in ['ndcg10','rr10']:
     common=sorted({k[1] for k in lookup if k[0]==m1}&{k[1] for k in lookup if k[0]==m2})
     d=[num(lookup[(m1,k)]['delta_'+metric])-num(lookup[(m2,k)]['delta_'+metric]) for k in common]
     models_contrasts.append(dict(corpus=corpus,split=split,model_a=m1,model_b=m2,comparison='delta_a_minus_delta_b',metric='delta_'+metric,**aggregate(d)))
focus=[i for i,r in enumerate(models_contrasts) if r['corpus']=='B' and r['split']=='confirmation' and r['metric']=='delta_ndcg10']
for i,q in zip(focus,bh([models_contrasts[i]['p_signflip_two_sided'] for i in focus])):models_contrasts[i]['BH_FDR_primary_family']=q
write('g3_paired_model_contrasts.csv',models_contrasts)

# 05: qrel stress scenarios are ALREADY hypothetical, imported from Stage3 ranking audit; recompute summaries.
scen_map=defaultdict(list)
for r in scenario:
 if r['corpus']=='B' and r['data_split']=='confirmation':scen_map[(r['model'],r['scenario'])].append(num(r['delta_ndcg10']))
scen_out=[]
for (m,s),arr in sorted(scen_map.items()):scen_out.append(dict(corpus='B',split='confirmation',model=m,scenario=s,
                                              scenario_is_hypothetical=s!='sparse_inherited',**aggregate(arr)))
write('g3_qrel_sensitivity_confirmation_B.csv',scen_out)

# 06: baseline hardness group and raw lexical correlations for RQ1, pre-defined predictors.
hardness=[]; lexical=[]; subword=[]
for model in MODELS:
 rows=[r for r in raw if r['corpus']=='B' and r['model']==model and r['data_split']=='confirmation']
 assert len(rows)==313
 for hard,label in [(True,'original_ndcg10_1.0'),(False,'original_ndcg10_less_1.0')]:
  rr=[r for r in rows if r['baseline_perfect']==hard]
  hardness.append(dict(model=model,baseline_bin=label,**aggregate([r['delta_ndcg10_float'] for r in rr])))
 for col in ['lexical_char_similarity','lexical_word_jaccard','en_subword_delta','source_word_len','relative_position']:
  x=np.array([r[col] for r in rows],float);y=np.array([r['delta_ndcg10_float'] for r in rows],float);mask=np.isfinite(x)&np.isfinite(y)
  cor,p=spearmanr(x[mask],y[mask]) if len(set(x[mask]))>1 else (float('nan'),float('nan'))
  lexical.append(dict(model=model,variable=col,n=int(mask.sum()),spearman_rho=float(cor),p_exploratory=float(p)))
 for kind,values in [('minus_2_or_less',lambda d:d<=-2),('minus_1',lambda d:d==-1),('zero',lambda d:d==0),('plus_1',lambda d:d==1),('plus_2_or_more',lambda d:d>=2)]:
  subset=[r for r in rows if np.isfinite(r['en_subword_delta']) and values(r['en_subword_delta'])]
  subword.append(dict(model=model,subword_delta_group=kind,**aggregate([r['delta_ndcg10_float'] for r in subset])))
for r,q in zip(lexical,bh([r['p_exploratory'] for r in lexical])):r['BH_FDR_all_correlations']=q
write('g3_baseline_hardness.csv',hardness);write('g3_rq1_spearman_lexical_subword.csv',lexical);write('g3_rq1_subword_bins.csv',subword)

# 07: span distribution and word overlap descriptive associations: insufficient n receives explicit warning.
span_stats=[]
for model in MODELS:
 rr=[r for r in raw if r['corpus']=='B' and r['model']==model and r['data_split']=='confirmation']
 for variable in ['span_type','switch_position','head_pos','ner_label']:
  groups=defaultdict(list)
  for r in rr:groups[r[variable] or '(missing)'].append(r['delta_ndcg10_float'])
  for g,a in sorted(groups.items(),key=lambda z:-len(z[1])):
   span_stats.append(dict(model=model,feature=variable,level=g,**aggregate(a)))
write('g3_rq1_group_statistics_confirmation_B.csv',span_stats)

# 08: multivariable OLS HC3 for exploratory control; post-selection confirmation => NOT a novel holdout.
reg=[];terms=['Intercept','content_word_vs_function','noun_phrase_vs_function','verb_phrase_vs_function','named_entity_vs_function','switch_start_vs_end','switch_middle_vs_end','source_word_len','original_word_len','baseline_ndcg10','lexical_char_similarity','subword_delta']
for model in MODELS:
 rr=[r for r in raw if r['corpus']=='B' and r['model']==model and r['data_split']=='confirmation'];rows=[];yy=[]
 for r in rr:
  x=[1.,float(r['span_type']=='content_word'),float(r['span_type']=='noun_phrase'),float(r['span_type']=='verb_phrase'),float(r['span_type']=='named_entity'),
    float(r['switch_position']=='start'),float(r['switch_position']=='middle'),r['source_word_len'],float(r['original_word_len']),r['baseline_ndcg'],
    r['lexical_char_similarity'],r['en_subword_delta']]
  if all(np.isfinite(x)):
   rows.append(x);yy.append(r['delta_ndcg10_float'])
 assert len(rows)>=270,('MISSING',model,len(rows))
 b,se,p,r2,cond=hc3_ols(rows,yy)
 for j,term in enumerate(terms):reg.append(dict(model=model,term=term,n=len(rows),coef=float(b[j]),se_hc3=float(se[j]),ci95_low=float(b[j]-1.96*se[j]),ci95_high=float(b[j]+1.96*se[j]),p_hc3=float(p[j]),r2=r2,condition_number=cond,
                scope='B_confirmation_post_hoc_not_independent_confirmation',causality='ASSOCIATION_NOT_CAUSAL'))
idx=[i for i,r in enumerate(reg) if r['term']!='Intercept']
for i,q in zip(idx,bh([reg[i]['p_hc3'] for i in idx])):reg[i]['BH_FDR_33_coefficients']=q
write('g3_rq1_adjusted_OLS_HC3.csv',reg)

# 09: RQ2 vector score decomposition and reliability gates. No invented lexical token alignment.
case_lookup={r['case_id']:r for r in cases};gap_lookup={r['case_id']:r for r in gaps}
trace_groups=defaultdict(list)
for r in trace:trace_groups[(r['case_id'],r['query_variant'],r['document_role'])].append(r)
assert len(trace_groups)==144,len(trace_groups)
case_vec=[];alignment=[]
for (cid,qv,role),grp in sorted(trace_groups.items()):
 vals=np.array([num(r['raw_maxsim_contribution']) for r in grp],float)
 assert np.all(np.isfinite(vals))
 aligned=sum(bool((r.get('query_token_text_IF_VERIFIED') or '').strip()) for r in grp)
 tentative=sum(sv(r.get('query_token_span_overlap_TENTATIVE')) in {'true','yes','1'} for r in grp)
 known=len(grp)
 case_vec.append(dict(case_id=cid,model=case_lookup[cid]['model'],variant=qv,role=role,n_vectors=known,raw_sum=float(vals.sum()),mean_per_vector=float(vals.mean()),median_per_vector=float(np.median(vals)),p90_per_vector=float(np.quantile(vals,0.9)),
                       n_token_text_verified=aligned,n_tentative_span_overlap=tentative,lexical_alignment_verified=(aligned==known),
                       status='SCORING_VECTORS_ONLY_LEXICAL_TOKEN_MAPPING_PENDING'))
 alignment.append(dict(case_id=cid,model=case_lookup[cid]['model'],variant=qv,role=role,n_vectors=known,verified_lexical_tokens=aligned,
                       alignment_coverage=aligned/known,gate='FAIL_LEXICAL_ALIGNMENT' if aligned<known else 'PASS'))
write('g3_rq2_vector_score_decomposition.csv',case_vec);write('g3_rq2_alignment_gate.csv',alignment)

# 10: case-level raw and per-vector normalized fixed-document gaps.
vec_index={(r['case_id'],r['variant'],r['role']):r for r in case_vec}
rq2_cases=[]
for g in gaps:
 cid=g['case_id'];p_orig=vec_index[(cid,'original','positive')];p_cs=vec_index[(cid,'cs','positive')]
 d_orig=vec_index[(cid,'original','unjudged_competitor')];d_cs=vec_index[(cid,'cs','unjudged_competitor')]
 assert p_orig['n_vectors']==d_orig['n_vectors'] and p_cs['n_vectors']==d_cs['n_vectors']
 raw_delta=(p_cs['raw_sum']-d_cs['raw_sum'])-(p_orig['raw_sum']-d_orig['raw_sum'])
 ref_delta=num(g['delta_fixed_doc_gap_from_trace'])
 if abs(raw_delta-ref_delta)>1e-4:raise AssertionError((cid,raw_delta,ref_delta))
 norm_delta=(p_cs['mean_per_vector']-d_cs['mean_per_vector'])-(p_orig['mean_per_vector']-d_orig['mean_per_vector'])
 rq2_cases.append(dict(case_id=cid,model=g['model'],seed_id=g['seed_id'],effect_category=g['effect_category'],delta_ndcg10=num(g['delta_ndcg10']),
       n_vectors_original=p_orig['n_vectors'],n_vectors_cs=p_cs['n_vectors'],n_vectors_delta=p_cs['n_vectors']-p_orig['n_vectors'],
       original_gap_raw=p_orig['raw_sum']-d_orig['raw_sum'],cs_gap_raw=p_cs['raw_sum']-d_cs['raw_sum'],delta_gap_raw=raw_delta,
       original_gap_normalized=p_orig['mean_per_vector']-d_orig['mean_per_vector'],cs_gap_normalized=p_cs['mean_per_vector']-d_cs['mean_per_vector'],delta_gap_normalized=norm_delta,
       competitor_relevance='UNJUDGED_NOT_VERIFIED_NEGATIVE',token_mapping='TENTATIVE_NOT_VERIFIED'))
write('g3_rq2_case_mechanism_diagnostics.csv',rq2_cases)
role_shifts=[]
for c in rq2_cases:
 cid=c['case_id']
 for role in ['positive','unjudged_competitor']:
  before=vec_index[(cid,'original',role)];after=vec_index[(cid,'cs',role)]
  role_shifts.append(dict(case_id=cid,model=c['model'],effect_category=next(x['effect_category'] for x in rq2_cases if x['case_id']==cid),document_role=role,
      original_mean=before['mean_per_vector'],cs_mean=after['mean_per_vector'],delta_mean=after['mean_per_vector']-before['mean_per_vector'],
      original_sum=before['raw_sum'],cs_sum=after['raw_sum'],delta_raw=after['raw_sum']-before['raw_sum'],
      status='DESCRIPTIVE_SCORING_VECTOR_NO_VERIFIED_LEXICAL_ALIGNMENT'))
write('g3_rq2_role_contribution_shifts.csv',role_shifts)
score_errs=np.array([num(r['max_abs_error']) for r in reprod],float);score_pass=sum(sv(r.get('pass_score')) in {'true','1','yes'} for r in reprod)
audit={'expected_6246_rq1_rows':len(raw),'independent_seeds':len({r['seed_id'] for r in raw}),'sensitivity_scenario_rows':len(scenario),
       'rq2_cases':len(cases),'rq2_trace_rows':len(trace),'rq2_trace_groups':len(trace_groups),'rq2_reproduced':score_pass,
       'rq2_reproduction_checks':len(reprod),'rq2_max_reconstruction_error':float(max(score_errs)),
       'lexical_alignment_verified_groups':sum(r['gate']=='PASS' for r in alignment),
       'human_adjudicated_rows':sum(bool(r['adjudicated_relevance_original'].strip()) and bool(r['adjudicated_relevance_cs'].strip()) for r in review),
       'relevance_labels_created_automatically':0,
       'statistical_tests_posthoc':True,'confirmation_previously_examined':True,'random_seed':SEED,'bootstrap_replicates':B,'signflip_replicates':P,
       'limitations':['Inherited qrels sparse and not independently semantically validated','Confirmation split already observed','Most token-to-vector mappings only tentative', 'Unjudged competitors not proven negative', 'No same-language paraphrase control results'],
       'environment':{'numpy':np.__version__,'matplotlib':matplotlib.__version__}}
(CONFIG/'automated_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')

# 11: figures from actual computed statistics. Plotting defaults used, no synthetic quantitative findings.
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':125,'savefig.dpi':180})
def savefig(name):
 plt.tight_layout();plt.savefig(FIG/(name+'.png'),bbox_inches='tight');plt.savefig(FIG/(name+'.svg'),bbox_inches='tight');plt.close()
# fig1: sensitivity with standard vs hypothetical clearly labeled
sc_names=['sparse_inherited','all_unjudged_pooled_top1_as_relevant','all_unjudged_pooled_top3_as_relevant'];labels=['Inherited qrels','Hypothetical pooled Top-1','Hypothetical pooled Top-3']
fig,ax=plt.subplots(figsize=(9,4.7));xx=np.arange(3)
for m in MODELS:
 ss={r['scenario']:r for r in scen_out if r['model']==m}
 y=[ss[s]['mean'] for s in sc_names]; ax.plot(xx,y,marker='o',linewidth=2,label=m)
ax.axhline(0,color='0.45',lw=0.7);ax.set_xticks(xx,labels);ax.set_ylabel('Mean paired ΔnDCG@10');ax.set_title('B / confirmation — sensitivity to hypothetical unjudged relevance');ax.legend();savefig('Fig01_Qrel_Sensitivity_B_Confirmation')
# fig2 exposure from real ranking (from starter)
fig,ax=plt.subplots(figsize=(9,4.6)); subset=[r for r in top1 if r['corpus']=='B' and r['data_split']=='confirmation'];xx=np.arange(3)
for i,qv in enumerate(['original','cs']):
 y=[next((num(r['rate']) for r in subset if r['model']==m and r['query_variant']==qv),float('nan')) for m in MODELS]
 ax.bar(xx+(i-.5)*.33,np.array(y)*100,.31,label=qv)
ax.set_xticks(xx,MODELS);ax.set_ylabel('Top-1 unjudged (%)');ax.set_title('B / confirmation — Top-1 exposure to unjudged documents');ax.legend();savefig('Fig02_Top1_Unjudged_B_Confirmation')
# fig3 empirical effect with CI
fig,ax=plt.subplots(figsize=(9,5));xx=np.arange(3)
for i,corpus in enumerate(CORPORA):
 sel=[next(r for r in effects if r['corpus']==corpus and r['model']==m and r['split']=='confirmation' and r['metric']=='delta_ndcg10') for m in MODELS]
 x=xx+(i-.5)*.28; y=np.array([r['mean'] for r in sel]);low=np.array([r['ci95_low'] for r in sel]);high=np.array([r['ci95_high'] for r in sel])
 ax.errorbar(x,y,yerr=np.vstack([y-low,high-y]),fmt='o',capsize=4,label=corpus)
ax.axhline(0,color='0.5',lw=.8);ax.set_xticks(xx,MODELS);ax.set_ylabel('Mean paired ΔnDCG@10 (95% bootstrap CI)');ax.set_title('Observed effect: original vs code-switched, A/B confirmation');ax.legend();savefig('Fig03_Paired_Effect_Confirmation')
# fig4 paired corpus difference
sel=[next(r for r in corpus_contrasts if r['model']==m and r['split']=='confirmation' and r['metric']=='delta_ndcg10') for m in MODELS]
fig,ax=plt.subplots(figsize=(8.5,4.5)); y=np.array([r['mean'] for r in sel]);lo=np.array([r['ci95_low'] for r in sel]);hi=np.array([r['ci95_high'] for r in sel]);xx=np.arange(3)
ax.errorbar(xx,y,yerr=np.vstack([y-lo,hi-y]),fmt='o',capsize=5);ax.axhline(0,color='0.5',lw=.8)
ax.set_xticks(xx,MODELS);ax.set_ylabel('Δ_B − Δ_A (95% CI)');ax.set_title('Matched-seed corpus sensitivity, confirmation');savefig('Fig04_Corpus_AB_Within_Seed_Contrast')
# fig5 lexical similarity bins
fig,ax=plt.subplots(figsize=(9,4.8));bins=[0,.65,.75,.85,.92,1.0001]; groups=[]
for m in MODELS:
 rr=[r for r in raw if r['corpus']=='B' and r['model']==m and r['data_split']=='confirmation']
 ys=[]
 for a,b in zip(bins[:-1],bins[1:]):
  sub=[r['delta_ndcg10_float'] for r in rr if a<=r['lexical_char_similarity']<b]
  ys.append(float(np.mean(sub)) if len(sub)>=5 else float('nan'))
 ax.plot(np.arange(len(ys)),ys,marker='o',label=m)
ax.set_xticks(np.arange(5),[f'{a:.2f}–{b:.2f}' for a,b in zip(bins[:-1],bins[1:])]);ax.axhline(0,color='0.5',lw=.7)
ax.set_xlabel('Original–CS character similarity bin (n<5 suppressed)');ax.set_ylabel('Mean ΔnDCG@10');ax.set_title('Exploratory surface-form association, B/confirmation');ax.legend();savefig('Fig05_Lexical_Similarity_Stratification')
# fig6: actual per-scoring-vector score shift on fixed positive and unjudged competitor.
fig,ax=plt.subplots(figsize=(9,5));
for model in MODELS:
 pvals={r['case_id']:r['delta_mean'] for r in role_shifts if r['model']==model and r['document_role']=='positive'}
 cvals={r['case_id']:r['delta_mean'] for r in role_shifts if r['model']==model and r['document_role']=='unjudged_competitor'}
 cid=sorted(pvals)
 ax.scatter([pvals[k] for k in cid],[cvals[k] for k in cid],label=model,alpha=.75)
all_values=[r['delta_mean'] for r in role_shifts];low=min(all_values);high=max(all_values)
ax.plot([low,high],[low,high],ls='--',lw=.7,color='0.5',label='equal change')
ax.axhline(0,color='0.6',lw=.6);ax.axvline(0,color='0.6',lw=.6)
ax.set_xlabel('Δ mean MaxSim contribution: inherited positive');ax.set_ylabel('Δ mean MaxSim contribution: unjudged competitor')
ax.set_title('RQ2: fixed-document score changes per scoring vector (36 selected cases)');ax.legend();savefig('Fig06_RQ2_Fixed_Document_Vector_Changes')
# fig7 align gate and score precision
fig,axs=plt.subplots(1,2,figsize=(10,4.1));
axs[0].hist(score_errs,bins=18);axs[0].set_title(f'MaxSim score reproduction: {score_pass}/144 pass');axs[0].set_xlabel('Absolute score reconstruction error');axs[0].set_ylabel('Cases')
axs[1].bar(['Verified lexical mapping','Tentative / unknown'],[sum(r['gate']=='PASS' for r in alignment),sum(r['gate']!='PASS' for r in alignment)])
axs[1].set_title('Token-vector lexical alignment gate');axs[1].set_ylabel('Trace groups (n=144)');savefig('Fig07_RQ2_Reproduction_and_Alignment_Gates')
# fig8: subword fragmentation difference buckets
fig,ax=plt.subplots(figsize=(9,4.9)); kindlist=['minus_2_or_less','minus_1','zero','plus_1','plus_2_or_more'];xx=np.arange(len(kindlist))
for m in MODELS:
 dd={r['subword_delta_group']:r for r in subword if r['model']==m}; ys=[dd[k]['mean'] if dd[k]['n']>=5 else float('nan') for k in kindlist];ax.plot(xx,ys,marker='o',label=m)
ax.axhline(0,color='0.5',lw=.7);ax.set_xticks(xx,['≤−2','−1','0','+1','≥+2']);ax.set_xlabel('DE minus EN subword count (n<5 suppressed)');ax.set_ylabel('Mean ΔnDCG@10');ax.set_title('RQ1: tokenizer-specific fragmentation, B/confirmation');ax.legend();savefig('Fig08_Subword_Fragmentation_Groups')

# Sanity: the original paired metrics source (cached) matches this exact seed-level file.
original={ (r['corpus'],r['model'],r['seed_id']):r for r in read('paired_metrics.csv') }
assert len(original)==len(raw)
max_diff=max(abs(num(r['delta_ndcg10'])-num(original[(r['corpus'],r['model'],r['seed_id'])]['delta_ndcg10'])) for r in raw)
assert max_diff<1e-9,max_diff
audit['rq1_paired_metrics_max_delta_diff_vs_original']=max_diff
(CONFIG/'automated_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
print('PHASE 3 COMPUTATIONAL VALIDATION COMPLETE: files',len(list(TABLE.glob('*.csv'))),'figures',len(list(FIG.glob('*.png'))))
print('AUDIT',json.dumps(audit,indent=2))
