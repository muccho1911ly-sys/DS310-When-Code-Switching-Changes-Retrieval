#!/usr/bin/env python3
"""Recomputable RQ1 analysis. Source: frozen Stage1 Gold + audited Stage3 paired metrics.
No automated reassignment of relevance labels; no claiming unavailable subword-token stats.
"""
import numpy as np, pandas as pd, json, hashlib, sys
from pathlib import Path
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'analysis/RQ1'; T=OUT/'tables'; F=OUT/'figures'
GOLD=ROOT/'dataset/cs_gold_main_local_1041.csv'
PAIRED=ROOT/'retrieval_results/paired_metrics.csv'
for p in (T,F):p.mkdir(parents=True,exist_ok=True)

def s256(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()

g=pd.read_csv(GOLD,dtype={'seed_id':str,'pair_id':str}); p=pd.read_csv(PAIRED,dtype={'seed_id':str,'pair_id':str});
assert len(g)==1041 and g.seed_id.is_unique and g.pair_id.is_unique
assert len(p)==6246 and p[['corpus','model','seed_id']].duplicated().sum()==0
assert p.groupby(['corpus','model']).size().to_dict()=={(b,m):1041 for b in ['A','B'] for m in ['jina','colbertv2','colbertx']}
source_gcols=['pair_id','seed_id','data_split','source_span_en','target_span_de','head_pos','pos_pattern','source_entity_label','en_char_start','en_char_end','source_n_words','source_rel_pos','query_n_words','query_n_content_tokens','query_n_function_tokens','query_length_bin','span_length_bin','span_type','switch_position','dataset_version','three_human_consensus','qrels_document_semantics_manually_verified','query_n_chars']
x=p.drop(columns=['span_type','switch_position','source_n_words','source_rel_pos','data_split','three_human_consensus'],errors='ignore').merge(g[source_gcols],on=['pair_id','seed_id'],validate='many_to_one')
assert len(x)==6246 and (x['original_query'].str.len()>0).all()
assert (x.groupby('seed_id')['pair_id'].nunique()==1).all()
x['head_pos']=x.head_pos.fillna('UNKNOWN').replace('','UNKNOWN')
x['pos_pattern']=x.pos_pattern.fillna('UNKNOWN')
x['ner_label']=x.source_entity_label.fillna('NONE').replace('','NONE')
x['named_entity_flag']=((x.ner_label!='NONE')|(x.span_type=='named_entity')).astype(int)
x['lexical_role_proxy']=np.where(x.span_type.eq('function_word'),'function','content_or_phrase')
x['source_span_chars']=x.source_span_en.fillna('').str.len()
x['target_span_chars']=x.target_span_de.fillna('').str.len()
x['target_span_words']=x.target_span_de.fillna('').str.split().str.len()
x['span_word_count_delta']=x.target_span_words-x.source_n_words
x['source_length_to_query_ratio']=x.source_n_words/x.query_n_words.replace(0,np.nan)
x['subword_fragmentation_en']=np.nan;x['subword_fragmentation_de']=np.nan
x['subword_measurement_status']='PENDING_MODEL_SPECIFIC_TOKENIZER_PASS'
x['qrel_status']='SPARSE_INHERITED_UNVERIFIED; UNJUDGED_NOT_VERIFIED_NEGATIVE'
x['positive_rank_shift_direction']=np.select([x.delta_known_positive_rank_capped_TOP100<0,x.delta_known_positive_rank_capped_TOP100>0],['improved_rank','worsened_rank'],default='unchanged_rank')
x=x.sort_values(['corpus','model','seed_id']).reset_index(drop=True)
x.to_csv(T/'rq1_results.csv',index=False)

np.random.seed(2026)
metrics=['delta_ndcg10','delta_rr10','delta_hit10','delta_known_positive_rank_capped_TOP100','top10_jaccard','top1_changed']
gvars=['span_type','head_pos','pos_pattern','lexical_role_proxy','ner_label','named_entity_flag','span_length_bin','switch_position','query_length_bin','source_n_words','span_word_count_delta']
# Empty levels avoided; bootstrap resamples paired seeds within stratum, never ranking rows.
rs=[]
for (corpus,model,split),sub in x.groupby(['corpus','model','data_split'],sort=True):
 for gv in gvars:
  for grp,df in sub.groupby(gv,dropna=False,sort=True):
   vals=df.delta_ndcg10.to_numpy(dtype=float);n=len(vals)
   rng=np.random.default_rng(2026+int(hashlib.sha256(f'{corpus}|{model}|{split}|{gv}|{grp}'.encode()).hexdigest()[:8],16))
   if n>=2:
    draws=np.mean(vals[rng.integers(0,n,size=(1200,n))],axis=1)
    lo,hi=np.quantile(draws,[.025,.975]);sem=np.std(vals,ddof=1)/np.sqrt(n)
    if np.std(vals,ddof=1)<1e-12: pv=1.0 if abs(float(np.mean(vals)))<1e-12 else 0.0
    else:pv=float(stats.ttest_1samp(vals,0).pvalue)
   else:lo=hi=sem=pv=np.nan
   rs.append(dict(corpus=corpus,model=model,split=split,feature=gv,group=str(grp),n=n,mean_delta_ndcg10=float(np.mean(vals)),std_delta_ndcg10=float(np.std(vals,ddof=1)) if n>1 else np.nan,
       bootstrap95_low=lo,bootstrap95_high=hi,mean_delta_rr10=df.delta_rr10.mean(),mean_delta_hit10=df.delta_hit10.mean(),mean_delta_rank_capped=df.delta_known_positive_rank_capped_TOP100.mean(),
       rate_decline=float(np.mean(vals < -1e-10)),rate_improve=float(np.mean(vals>1e-10)),rate_zero=float(np.mean(abs(vals)<=1e-10)),mean_top10_jaccard=df.top10_jaccard.mean(),rate_top1_changed=df.top1_changed.mean(),
       one_sample_ttest_p=pv,minimum_n_for_inference=n>=20))
group=pd.DataFrame(rs)
# Exploratory BH correction within corpus, model, split over ALL eligible feature-group cells.
group['bh_fdr_p_exploratory']=np.nan
for _,idx in group[group.minimum_n_for_inference&group.one_sample_ttest_p.notna()].groupby(['corpus','model','split']).groups.items():
 group.loc[idx,'bh_fdr_p_exploratory']=multipletests(group.loc[idx,'one_sample_ttest_p'],method='fdr_bh')[1]
group.to_csv(T/'rq1_group_statistics.csv',index=False)

# Primary interpretation focuses on B confirmation, conditional on sparse qrels.
primary=x[(x.corpus=='B')&(x.data_split=='confirmation')].copy()
assert primary.groupby('model').size().to_dict()=={m:313 for m in ['jina','colbertx','colbertv2']}
# Adjusted associations, not causal; multicollinearity guarded by not combining NER and span_type.
fitrows=[];moddiag=[]
form='delta_ndcg10 ~ C(span_type, Treatment(reference="function_word")) + C(switch_position, Treatment(reference="start")) + np.log1p(source_n_words) + query_n_words + source_rel_pos'
for (corpus,model),df in x[x.data_split=='confirmation'].groupby(['corpus','model']):
 fitted=smf.ols(form,data=df).fit(cov_type='HC3')
 for nm in fitted.params.index:
  ci=fitted.conf_int().loc[nm]
  fitrows.append(dict(corpus=corpus,model=model,split='confirmation',term=nm,coef=fitted.params[nm],se_hc3=fitted.bse[nm],ci95_low=ci[0],ci95_high=ci[1],p_hc3=fitted.pvalues[nm],n=len(df),adjusted_r2=fitted.rsquared_adj,inference='EXPLORATORY_ASSOCIATION_NOT_CAUSAL'))
 moddiag.append(dict(corpus=corpus,model=model,n=len(df),r2=fitted.rsquared,adjusted_r2=fitted.rsquared_adj,condition_number=fitted.condition_number))
fit=pd.DataFrame(fitrows)
fit['bh_fdr_p_exploratory']=multipletests(fit[fit.term!='Intercept'].p_hc3,method='fdr_bh')[1].tolist()+[np.nan]*0 if False else np.nan
mask=fit.term!='Intercept';fit.loc[mask,'bh_fdr_p_exploratory']=multipletests(fit.loc[mask,'p_hc3'],method='fdr_bh')[1]
fit.to_csv(T/'rq1_adjusted_OLS_HC3_confirmation.csv',index=False)
pd.DataFrame(moddiag).to_csv(T/'rq1_adjusted_model_diagnostics.csv',index=False)

# NER and POS: explicit support n, no invented subword stats
x.groupby(['head_pos','span_type']).size().rename('n_seeds_per_6_settings').reset_index().to_csv(T/'rq1_POS_span_distribution.csv',index=False)
g[['seed_id','head_pos','pos_pattern','source_entity_label','span_type','source_span_en','target_span_de','source_phrase_id','data_split']].to_csv(T/'rq1_H03_feature_manifest.csv',index=False)

# Paired contrasts across models, by corpus, confirmation; SE bootstrap shared seed index
contr=[]
for corp in ['A','B']:
 df=x[(x.corpus==corp)&(x.data_split=='confirmation')]
 piv=df.pivot(index='seed_id',columns='model',values='delta_ndcg10')
 for a,b in [('jina','colbertx'),('jina','colbertv2'),('colbertx','colbertv2')]:
  dd=(piv[a]-piv[b]).to_numpy();rng=np.random.default_rng(113)
  bs=dd[rng.integers(0,len(dd),(5000,len(dd)))].mean(axis=1)
  contr.append(dict(corpus=corp,split='confirmation',model_1=a,model_2=b,n=len(dd),mean_delta_difference=dd.mean(),ci95_low=np.quantile(bs,.025),ci95_high=np.quantile(bs,.975)))
pd.DataFrame(contr).to_csv(T/'rq1_paired_model_contrasts_confirmation.csv',index=False)

# Corpus sensitivity by seed per model
pivot=x.pivot_table(index=['seed_id','model','data_split','span_type'],columns='corpus',values=['delta_ndcg10','delta_rr10'],aggfunc='first')
pivot.columns=[f'{a}_{b}' for a,b in pivot.columns]
pivot=pivot.reset_index();pivot['delta_effect_B_minus_A']=pivot['delta_ndcg10_B']-pivot['delta_ndcg10_A'];pivot.to_csv(T/'rq1_corpus_sensitivity_per_seed.csv',index=False)

# Useful summary with conditional number of adequate groups
primary_stats=group[(group.corpus=='B')&(group.split=='confirmation')&(group.feature=='span_type')].sort_values(['model','group'])

# Figures with Matplotlib default palette (no fixed colors).
models=['jina','colbertx','colbertv2']; mlabels=['Jina-ColBERT-v2','ColBERT-X','ColBERTv2.0']
means=x.groupby(['corpus','model'])['delta_ndcg10'].mean().unstack('corpus').reindex(models)
fig,ax=plt.subplots(figsize=(8.5,4.8)); xx=np.arange(3);w=.35
ax.bar(xx-w/2,means['A'],w,label='Benchmark A');ax.bar(xx+w/2,means['B'],w,label='Benchmark B');ax.set_xticks(xx,mlabels);ax.set_ylabel('Mean ΔnDCG@10 (CS − original)');ax.set_title('Code-switching effect across models and corpora');ax.legend();ax.axhline(0,lw=.8);fig.tight_layout();fig.savefig(F/'RQ1_Fig01_Overall_Effect.png',dpi=180);fig.savefig(F/'RQ1_Fig01_Overall_Effect.svg');plt.close(fig)

sp=group[(group.corpus=='B')&(group.split=='confirmation')&(group.feature=='span_type')];order=['function_word','content_word','noun_phrase','verb_phrase','named_entity']
fig,ax=plt.subplots(figsize=(10,5));
for m,lab in zip(models,mlabels):
 d=sp[sp.model==m].set_index('group').reindex(order);ax.errorbar(np.arange(len(order)),d.mean_delta_ndcg10,yerr=[d.mean_delta_ndcg10-d.bootstrap95_low,d.bootstrap95_high-d.mean_delta_ndcg10],marker='o',capsize=3,label=lab)
ax.axhline(0,lw=.8);ax.set_xticks(range(len(order)),order,rotation=20);ax.set_ylabel('Mean ΔnDCG@10 (bootstrap 95% CI)');ax.set_title('Confirmation split, Benchmark B — by span type');ax.legend();fig.tight_layout();fig.savefig(F/'RQ1_Fig02_Span_Type_Confirmation_B.png',dpi=180);fig.savefig(F/'RQ1_Fig02_Span_Type_Confirmation_B.svg');plt.close(fig)

ps=group[(group.corpus=='B')&(group.split=='confirmation')&(group.feature=='head_pos')];poscounts=ps[ps.model=='jina'].sort_values('n',ascending=False).head(8)['group'].tolist()
fig,ax=plt.subplots(figsize=(10,5));
for m,lab in zip(models,mlabels):
 d=ps[ps.model==m].set_index('group').reindex(poscounts);ax.plot(np.arange(len(poscounts)),d.mean_delta_ndcg10,marker='o',label=lab)
ax.axhline(0,lw=.8);ax.set_xticks(range(len(poscounts)),poscounts);ax.set_ylabel('Mean ΔnDCG@10');ax.set_title('Head POS (top eight by support), confirmation B');ax.legend();fig.tight_layout();fig.savefig(F/'RQ1_Fig03_Head_POS_Confirmation_B.png',dpi=180);fig.savefig(F/'RQ1_Fig03_Head_POS_Confirmation_B.svg');plt.close(fig)

fig,axs=plt.subplots(1,3,figsize=(14,4),sharey=True)
for ax,m,lab in zip(axs,models,mlabels):
 z=primary[primary.model==m];d=[z[z.switch_position==k].delta_ndcg10 for k in ['start','middle','end']]
 ax.boxplot(d,showfliers=False);ax.set_xticks([1,2,3],['Start','Middle','End']);ax.set_title(lab);ax.axhline(0,lw=.7)
axs[0].set_ylabel('ΔnDCG@10');fig.suptitle('Switch position vs paired effect — confirmation B');fig.tight_layout();fig.savefig(F/'RQ1_Fig04_Switch_Position_Confirmation_B.png',dpi=180);fig.savefig(F/'RQ1_Fig04_Switch_Position_Confirmation_B.svg');plt.close(fig)

fig,ax=plt.subplots(figsize=(9,5));
for m,lab in zip(models,mlabels):
 vals=np.sort(primary[primary.model==m].delta_ndcg10.to_numpy()); ax.plot(vals,np.arange(1,len(vals)+1)/len(vals),label=lab)
ax.axvline(0,lw=.8);ax.set_xlabel('ΔnDCG@10');ax.set_ylabel('Empirical cumulative fraction');ax.set_title('Paired effects on confirmation B');ax.legend();fig.tight_layout();fig.savefig(F/'RQ1_Fig05_Confirmation_ECDF.png',dpi=180);fig.savefig(F/'RQ1_Fig05_Confirmation_ECDF.svg');plt.close(fig)

fig,ax=plt.subplots(figsize=(10,5));
for m,lab in zip(models,mlabels):
 d=pivot[(pivot.model==m)&(pivot.data_split=='confirmation')];ax.scatter(d.delta_ndcg10_A,d.delta_ndcg10_B,s=12,alpha=.6,label=lab)
ax.plot([-1,1],[-1,1],ls='--',lw=.8);ax.set_xlim(-1,1);ax.set_ylim(-1,1);ax.set_xlabel('ΔnDCG@10 on A');ax.set_ylabel('ΔnDCG@10 on B');ax.set_title('Corpus sensitivity at fixed seed');ax.legend();fig.tight_layout();fig.savefig(F/'RQ1_Fig06_Corpus_Sensitivity.png',dpi=180);fig.savefig(F/'RQ1_Fig06_Corpus_Sensitivity.svg');plt.close(fig)

# Report with measured results and caution, generated from tables not placeholders
fmt=lambda z:f'{z:+.4f}'
lines=['# Chặng 4 — RQ1: Thuộc tính đoạn chuyển mã và biến động retrieval','',
'**Trạng thái:** Đã tính trên toàn bộ 6.246 paired observations; không có phép đo subword fragmentation tokenizer-specific trong các input hiện có. Vì vậy, RQ1 hoàn tất ở phần phân tích POS, NER, loại span, độ dài, vị trí và các kiểm định điều chỉnh; phần subword được đánh dấu **chưa đo**, không được suy đoán.','',
'## 1. Cấu trúc dữ liệu và kiểm toán','',
'- Ghép chính xác `paired_metrics.csv` và `cs_gold_main_local_1041.csv` theo `(pair_id, seed_id)`; 6.246/6.246 hàng khớp, không duplicate.','- 1.041 seeds, 3 mô hình, hai corpus; confirmation 313 seeds dùng để báo cáo hiệu ứng theo nhóm.','- Các feature `head_pos`, `pos_pattern`, `source_entity_label`, `source_n_words`, `source_rel_pos` lấy từ bản gold (kế thừa H03) thay vì sinh lại nhãn.','- `lexical_role_proxy` là phân nhóm dựa trên `span_type`; không thể đồng nhất cụm nhiều từ với nhãn POS của từng token.','- `subword_fragmentation_en/de` để trống có chủ ý; cần tokenizer checkpoint thực tế để đo.','',
'## 2. Hiệu ứng toàn bộ và confirmation','',
'| Corpus | Model | Mean ΔnDCG@10, 1.041 seeds | Confirmation ΔnDCG@10 |','|---|---|---:|---:|']
for c in ['A','B']:
 for m,lab in zip(models,mlabels):
  a=x[(x.corpus==c)&(x.model==m)];b=a[a.data_split=='confirmation'];lines.append(f'| {c} | {lab} | {fmt(a.delta_ndcg10.mean())} | {fmt(b.delta_ndcg10.mean())} |')
lines+=['','Các giá trị trên là **sparse inherited-qrels metrics**, không phải hiệu quả đã được người đánh giá xác nhận. Bootstrap CIs nằm trong `rq1_group_statistics.csv`; khoảng tin cậy chỉ phản ánh biến thiên giữa seeds và **không** tính sai số relevance judgments.','',
'## 3. Thuộc tính đoạn chuyển mã — Benchmark B, confirmation','',
'| Mô hình | Function word | Content word | Noun phrase | Verb phrase | Named entity |', '|---|---:|---:|---:|---:|---:|']
for m,lab in zip(models,mlabels):
 d=sp[sp.model==m].set_index('group');lines.append('| '+lab+' | '+' | '.join(f'{fmt(d.loc[k,"mean_delta_ndcg10"])} (n={int(d.loc[k,"n"])})' if k in d.index else 'NA' for k in order)+' |')
lines+=['','Đây là **chênh lệch mô tả chưa điều chỉnh**. So sánh trực tiếp không bảo đảm các nhóm có độ dài span và độ dài query tương đương. Có cả nhóm n nhỏ; điều kiện suy luận tối thiểu được đánh dấu trong `rq1_group_statistics.csv`.','',
'## 4. Mô hình điều chỉnh và diễn giải','',
'Chúng tôi sử dụng OLS với robust HC3 standard errors trên mỗi corpus × model của confirmation split: `ΔnDCG ~ span_type + switch_position + log1p(span_words) + query_n_words + source_rel_pos`. Mô hình cho thấy **association có điều kiện**, không chứng minh quan hệ nhân quả; cùng bộ đặc trưng đã quan sát ở Chặng 3 nên mọi kiểm định đều được đặt trạng thái **exploratory**.','',
'Các coefficient, 95% HC3 intervals, p-values và exploratory BH-FDR đã lưu ở `rq1_adjusted_OLS_HC3_confirmation.csv`. `span_type` và NER tương quan chặt (named_entity được dùng là một category span), vì vậy không đưa NER flag riêng vào cùng hồi quy để tránh tính trùng. Nhóm NER và POS được thống kê riêng với support counts.','',
'## 5. Cơ chế đối chứng và ngoại lệ','',
'- Baseline ở A gần trần, nên hiệu số nDCG bằng 0 có thể đồng tồn tại với đổi Top-10; sử dụng `top10_jaccard`, `top1_changed` và rank shift làm biến phụ trợ.','- Rank `101` là sentinel cho “positive không xuất hiện trong Top-100”, không phải thứ hạng thực.','- 313 confirmation seeds độc lập với bước khai thác passage cho B, nhưng không hoàn toàn độc lập với quá trình chọn giả thuyết do người nghiên cứu đã xem kết quả.','- Qrels positive được kế thừa; Top-1 unjudged có thể thực sự liên quan. Đặc biệt cần rà soát các trường hợp B, ColBERTv2.0 sau chuyển mã.','',
'## 6. Kết luận sơ bộ và điều kiện chuyển RQ2','',
'RQ1 đã tạo số liệu mô tả và phân tích điều chỉnh thực tế từ cả ba mô hình trên cùng bộ cặp; các so sánh mức suy giảm phải được diễn giải có điều kiện trên nhãn thưa. Những giả thuyết liên quan fragmentation và token-level attribution cần được đo bằng checkpoint thật tại Chặng 5, **không được kết luận từ token length proxy**.','',
'**Phạm vi hoàn thành:** Các phân tích truy hồi/thuộc tính H03 đã tính, figure và CSV đã sinh. Tiêu chí subword fragmentation của Chặng 4 **còn mở** cho đến khi thực hiện tokenizer-specific pass.']
(OUT/'rq1_analysis.md').write_text('\n'.join(lines),encoding='utf-8')
(OUT/'rq1_data_and_inference_limits.json').write_text(json.dumps({'source_gold_sha256':s256(GOLD),'source_paired_sha256':s256(PAIRED),'n_rows':len(x),'n_seed':int(x.seed_id.nunique()),'n_confirm':313,'bootstrap_draws':1200,'subword_status':'MISSING_TOKENIZER_SPECIFIC','qrels':'inherited positive, not semantically adjudicated','adjusted_regression':'OLS HC3 exploratory BH FDR, 6 settings','confidence':'conditional on qrels'},indent=2),encoding='utf-8')
print('STAGE4_DONE',len(x),'group rows',len(group),'coeff',len(fit))
print(primary_stats[['model','group','n','mean_delta_ndcg10']].to_string(index=False))
