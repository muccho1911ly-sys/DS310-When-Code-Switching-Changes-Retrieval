#!/usr/bin/env python3
"""Phase 3 sensitivity analysis on frozen paired retrieval (no qrel auto-labeling).

Input: Stage3_Paired_Rankings_And_Data.zip + Stage3_Paired_Analysis_Only.zip.
Scenarios: inherited sparse positives; a *hypothetical* shared per-seed pooled
Top-1 or Top-3 promotion of unjudged results across both variants and models.
Labels remain UNJUDGED in raw data; these scenarios NEVER create gold labels.
"""
from __future__ import annotations
import argparse, csv, hashlib, io, json, math, zipfile
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RANK_PATH='stage3/paired_retrieval.csv'
QREL_PATH='prepared/qrels_inherited_positive.csv'
PAIR_PATH='prepared/pairs.csv'
DOC_PATH='prepared/documents_B.csv'
REPORT_PATH='reports/paired_metrics.csv'
TOPK=10
SPLITS=['exploration','development','confirmation']

def sha256(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(2**20),b''): h.update(b)
 return h.hexdigest()

def readz(z,name):
 with z.open(name) as f:return pd.read_csv(f,encoding='utf-8-sig',dtype={'seed_id':str})

def bootci(arr,seed=20261119,n=2000):
 arr=np.array(arr,dtype=float)
 if not len(arr):return (np.nan,np.nan)
 rng=np.random.default_rng(seed)
 means=np.array([rng.choice(arr,len(arr),replace=True).mean() for _ in range(n)])
 return tuple(np.percentile(means,[2.5,97.5]))

def writecsv(df,fn):
 fn.parent.mkdir(parents=True,exist_ok=True)
 df.to_csv(fn,index=False,encoding='utf-8-sig')

def main(args):
 out=Path(args.output);[ (out/x).mkdir(parents=True,exist_ok=True) for x in ['01_Inputs_Metadata','02_Sensitivity','03_Qrel_Review','04_Reports','06_Figures']]
 with zipfile.ZipFile(args.ranking_zip) as rz, zipfile.ZipFile(args.report_zip) as az:
  qrels=readz(rz,QREL_PATH);pairs=readz(rz,PAIR_PATH);baseline=readz(az,REPORT_PATH)
  known=defaultdict(set)
  for r in qrels.itertuples(index=False):known[str(r.seed_id)].add(int(r.pid))
  pair_info=pairs.set_index('seed_id')
  # Only Top-10 needed for P3 sensitivity; rank rows are streamed from ZIP.
  usecols=['corpus','model','seed_id','data_split','query_variant','doc_id','rank','qrel_status']
  top=[]; n_read=0
  with rz.open(RANK_PATH) as f:
   for chunk in pd.read_csv(f,encoding='utf-8-sig',usecols=usecols,dtype={'seed_id':str,'doc_id':int},chunksize=150000):
    n_read+=len(chunk)
    top.append(chunk[chunk['rank']<=TOPK])
  t=pd.concat(top,ignore_index=True)
  assert n_read==1249200, n_read
  assert len(t)==124920, len(t)
  groupcols=['corpus','model','seed_id','query_variant']
  counts=t.groupby(groupcols,sort=False).size()
  assert len(counts)==12492 and counts.eq(10).all(),(len(counts),counts.value_counts().to_dict())
  assert t['seed_id'].nunique()==1041
  assert set(t.corpus)=={'A','B'} and set(t.model)=={'jina','colbertx','colbertv2'}
  assert set(t.query_variant)=={'original','cs'}
  assert set(t['rank'])==set(range(1,11))
  # Exposure is separate from relevance: unjudged != confirmed negative.
  top1=t[(t['rank']==1)].copy()
  top1['is_unjudged']=top1.qrel_status.eq('UNJUDGED')
  exposure=top1.groupby(['corpus','model','data_split','query_variant'],as_index=False).agg(n_queries=('seed_id','nunique'),n_unjudged_top1=('is_unjudged','sum'))
  exposure['rate']=exposure.n_unjudged_top1/exposure.n_queries
  writecsv(exposure,out/'02_Sensitivity/top1_unjudged_exposure.csv')
  # Counterfactual promotion pool is SHARED by pair across query variants/models, corpus-specific.
  extra={1:defaultdict(set),3:defaultdict(set)}
  for r in t[(t['rank']<=3)&(t['qrel_status']=='UNJUDGED')].itertuples(index=False):
   key=(r.corpus,str(r.seed_id))
   if r.rank<=1:extra[1][key].add(int(r.doc_id))
   extra[3][key].add(int(r.doc_id))
  scenarios=['sparse_inherited','all_unjudged_pooled_top1_as_relevant','all_unjudged_pooled_top3_as_relevant']
  # Group docs/ranks once, then score three shared-qrel scenarios.
  ix=np.arange(1,11,dtype=float);disc=1/np.log2(ix+1)
  rows=[]
  for (corpus,model,seed,variant),g in t.groupby(groupcols,sort=False):
   g=g.sort_values('rank'); docs=g.doc_id.to_numpy(dtype=int)
   for scenario in scenarios:
    rel=set(known[seed]); promoted=0
    if scenario!=scenarios[0]:
     k=1 if 'top1' in scenario else 3
     rel.update(extra[k][(corpus,seed)]);promoted=len(extra[k][(corpus,seed)])
    hits=np.isin(docs,list(rel));first=np.flatnonzero(hits)
    dcg=float(np.dot(hits.astype(float),disc))
    idcg=float(disc[:min(len(rel),10)].sum())
    rows.append((corpus,model,seed,variant,scenario,dcg/idcg if idcg else np.nan,1.0/(first[0]+1) if len(first) else 0.0,int(bool(len(first))),promoted))
  score=pd.DataFrame(rows,columns=['corpus','model','seed_id','variant','scenario','ndcg10','rr10','hit10','n_hypothetically_promoted'])
  # Join q and q' within the same seed/corpus/model/scenario.
  w=score.pivot(index=['corpus','model','seed_id','scenario'],columns='variant',values=['ndcg10','rr10','hit10','n_hypothetically_promoted']);w.columns=['_'.join(c) for c in w.columns];w=w.reset_index()
  for metric in ['ndcg10','rr10','hit10']:
   w['delta_'+metric]=w[metric+'_cs']-w[metric+'_original']
  w=w.merge(pairs[['seed_id','pair_id','data_split','span_type','switch_position']],on='seed_id',validate='many_to_one')
  assert len(w)==3*6246
  base=w[w.scenario=='sparse_inherited'].merge(baseline[['corpus','model','seed_id','delta_ndcg10','delta_rr10','delta_hit10']],on=['corpus','model','seed_id'],suffixes=('_recomputed','_reported'),validate='one_to_one')
  errors={m:float((base[m+'_recomputed']-base[m+'_reported']).abs().max()) for m in ['delta_ndcg10','delta_rr10','delta_hit10']}
  assert all(v < 1e-8 for v in errors.values()),errors
  writecsv(w,out/'02_Sensitivity/paired_metrics_three_scenarios.csv')
  summaries=[]
  for (corpus,model,scenario),g in w.groupby(['corpus','model','scenario'],sort=True):
   for splabel,subset in [('all',g),('exploration_development',g[g.data_split.isin(['exploration','development'])]),('confirmation',g[g.data_split=='confirmation'])]:
    for metric in ['delta_ndcg10','delta_rr10','delta_hit10']:
     ci=bootci(subset[metric].to_numpy(),n=args.bootstrap_n)
     summaries.append({'corpus':corpus,'model':model,'scenario':scenario,'split':splabel,'metric':metric,'n_pairs':len(subset),'mean_delta':float(subset[metric].mean()),'ci95_lower':ci[0],'ci95_upper':ci[1],'n_positive_delta':int((subset[metric]>0).sum()),'n_negative_delta':int((subset[metric]<0).sum()),'n_zero_delta':int((subset[metric]==0).sum()),'note':'Hypothetical pooled relevance scenario; not human gold' if scenario!='sparse_inherited' else 'Inherited sparse qrels, unverified'})
  summary=pd.DataFrame(summaries)
  writecsv(summary,out/'02_Sensitivity/sensitivity_summary.csv')
  # Comparing scenarios is descriptive, not an inferential confidence interval for qrel errors.
  nd=summary[(summary.metric=='delta_ndcg10')&(summary.split=='confirmation')]
  # Qrel review initial 80 rows: 60 unjudged Top1 competitor exposures B, 20 inherited positive audits.
  pB=baseline[baseline.corpus=='B']
  delta=pB.groupby('seed_id')['delta_ndcg10'].agg(lambda x:float(x.min()))
  neg=t[(t.corpus=='B')&(t['rank']==1)&(t.qrel_status=='UNJUDGED')&(t.data_split.isin(['exploration','development']))].copy()
  cand=neg.groupby(['seed_id','doc_id']).agg(exposures=('model','size'),models=('model',lambda v:','.join(sorted(set(v)))),variants=('query_variant',lambda v:','.join(sorted(set(v)))),split=('data_split','first')).reset_index()
  cand['worst_model_delta_ndcg']=cand.seed_id.map(delta)
  cand['risk_score']=cand.exposures-0.25*cand.worst_model_delta_ndcg.fillna(0)
  cand=cand.sort_values(['risk_score','seed_id'],ascending=[False,True])
  # Diversify across seeds to avoid redundant annotation effort.
  chosen=[];used=set()
  for r in cand.itertuples(index=False):
   if r.seed_id in used: continue
   chosen.append((r.seed_id,int(r.doc_id),'UNJUDGED_TOP1',r.models,r.variants,r.split,r.exposures,r.worst_model_delta_ndcg))
   used.add(r.seed_id)
   if len(chosen)==60:break
  # Known positives: prioritize hard cases among the unselected exploration/dev seeds.
  rankbase=pB[pB.data_split.isin(['exploration','development'])].copy()
  rankbase['priority']=rankbase[['original_ndcg10','cs_ndcg10']].min(axis=1)
  ranking_seeds=rankbase.sort_values(['priority','seed_id']).drop_duplicates('seed_id')['seed_id']
  for seed in ranking_seeds:
   if seed in used:continue
   for doc in sorted(known[seed])[:1]:
    chosen.append((seed,doc,'INHERITED_POSITIVE_REAUDIT','','',str(pair_info.loc[seed,'data_split']),0,float(delta.get(seed,np.nan))));used.add(seed);break
   if len(chosen)==80:break
  assert len(chosen)==80,len(chosen)
  # Only load document texts for selected ids, avoiding corpus-wide copying.
  lookup={d for _,d,*_ in chosen};doc_text={}
  with rz.open(DOC_PATH) as f:
   for c in pd.read_csv(f,encoding='utf-8-sig',usecols=['doc_id','text'],chunksize=10000):
    for d,txt in zip(c.doc_id,c.text):
     if int(d) in lookup:doc_text[int(d)]=str(txt)
  review=[]
  for idx,(seed,doc,role,models,variants,split,expo,delta_min) in enumerate(chosen,1):
   pi=pair_info.loc[seed]
   review.append({'review_id':f'P3_QREL_{idx:03d}','seed_id':seed,'pair_id':pi.pair_id,'data_split':split,'original_query':pi.original_query,'cs_query':pi.cs_query,'span_type':pi.span_type,'doc_id':doc,'doc_text':doc_text.get(doc,''),'previous_status':role,'models_exposing_at_top1':models,'query_variants_exposing_at_top1':variants,'n_top1_exposures':expo,'worst_model_delta_ndcg10_B':delta_min,'rater1_relevance_0_1_2_U':'','rater2_relevance_0_1_2_U':'','adjudicated_label_0_1_2_U':'','meaning_preserved_yes_no_unsure':'','rationale':'','status':'PENDING_MANUAL_ADJUDICATION'})
  queue=pd.DataFrame(review)
  assert queue.doc_text.ne('').all(),'Could not attach all review passages'
  writecsv(queue,out/'03_Qrel_Review/pilot_review_queue_80.csv')
  writecsv(cand.head(200),out/'03_Qrel_Review/unjudged_top1_candidate_ranking_dev200.csv')
  # Corpus-specific counts of hypothetical additions per seed, no labels are written to gold.
  hp=[]
  for corpus in ['A','B']:
   for k in [1,3]:
    vals=[len(extra[k][(corpus,str(s))]) for s in pairs.seed_id]
    hp.append({'corpus':corpus,'pool_topk':k,'total_distinct_seed_doc_promotions':int(sum(vals)),'mean_per_seed':float(np.mean(vals)),'median_per_seed':float(np.median(vals)),'max_per_seed':int(max(vals))})
  writecsv(pd.DataFrame(hp),out/'02_Sensitivity/hypothetical_promotions_summary.csv')
  # Figure: B confirmation model impact scenarios.
  fig,axs=plt.subplots(1,3,figsize=(12.4,3.6),sharey=True)
  labels={'sparse_inherited':'Sparse qrels','all_unjudged_pooled_top1_as_relevant':'Top-1 hypothetical','all_unjudged_pooled_top3_as_relevant':'Top-3 hypothetical'}
  for ax,(model,gg) in zip(axs,nd[nd.corpus=='B'].groupby('model',sort=True)):
   gg=gg.set_index('scenario').loc[scenarios]
   ax.bar(range(3),gg.mean_delta.to_numpy())
   ax.axhline(0,linewidth=.7,color='black')
   ax.set_xticks(range(3),[labels[x] for x in scenarios],rotation=18,ha='right')
   ax.set_title(model)
   ax.grid(axis='y',alpha=.2)
  axs[0].set_ylabel('Mean ΔnDCG@10 (q′ − q)')
  fig.suptitle('Confirmation split: relevance-judgment sensitivity (hypothetical scenarios)')
  fig.tight_layout()
  for ext in ['png','svg']:fig.savefig(out/f'06_Figures/fig01_qrel_sensitivity_confirmation_B.{ext}',dpi=190,bbox_inches='tight')
  plt.close(fig)
  # Unjudged top1 B original/CS exposure.
  x=exposure[(exposure.corpus=='B')&(exposure.data_split=='confirmation')].copy()
  fig,ax=plt.subplots(figsize=(8.4,4))
  models=sorted(x.model.unique()); xx=np.arange(len(models))
  for i,var in enumerate(['original','cs']):
   vals=[float(x[(x.model==m)&(x.query_variant==var)].rate.iloc[0]) for m in models]
   ax.bar(xx+(i-.5)*.35,vals,.35,label=var)
  ax.set_xticks(xx,models);ax.set_ylabel('Unjudged Top-1 rate');ax.set_ylim(0,1)
  ax.set_title('Benchmark B: unjudged Top-1 exposure (confirmation)');ax.legend()
  fig.tight_layout()
  for ext in ['png','svg']:fig.savefig(out/f'06_Figures/fig02_top1_unjudged_confirmation_B.{ext}',dpi=190,bbox_inches='tight')
  plt.close(fig)
  # Source manifests and consistency metadata.
  meta={'source_ranking_zip':str(args.ranking_zip),'source_ranking_sha256':sha256(args.ranking_zip),'source_reports_zip':str(args.report_zip),'source_reports_sha256':sha256(args.report_zip),'n_ranking_rows_input':n_read,'n_top10_rows':len(t),'n_seed_pairs':pairs.seed_id.nunique(),'n_qrel_positive_links':len(qrels),'n_scored_rows':len(w),'n_manual_review_candidates':len(queue),'sparse_metric_max_abs_difference':errors,'fixed_seed':20261119,'bootstrap_replicates':args.bootstrap_n,'qrel_scenario_warning':'All pooled top1/top3 candidates are HYPOTHETICAL only; never human-verified negatives or positives.','data_contamination_warning':'Confirmation outcomes were seen previously; this is retrospective sensitivity, not an independent preregistered confirmation.'}
  (out/'01_Inputs_Metadata/source_and_audit.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf8')
  for c in ['corpus','model','scenario','split','metric','n_pairs','mean_delta','ci95_lower','ci95_upper']:
   assert c in summary
  # Stage 3 G3 report.
  formatpct=lambda x:f'{x:.1%}'
  lines=['# Giai đoạn 3 — Kiểm định độ nhạy qrels (lượt đầu, hồi cứu)','',
    '## Tóm tắt thiết kế','',
    '- Dựa trên **ranking thật** của Chặng 3: 1.249.200 dòng Top-100; chỉ sử dụng Top-10 để kiểm tra qrels.',
    '- Bộ kiểm định dùng đúng 1.041 semantic seeds, 3 checkpoint, Benchmark A/B và 1.115 inherited positive qrel links.',
    '- Kịch bản `sparse_inherited`: giữ nguyên nhãn dương kế thừa; tất cả tài liệu khác **unjudged**, không phải negative đã xác minh.',
    '- Kịch bản `pooled_top1/top3`: *giả định* tất cả tài liệu unjudged tại Top-1/Top-3 của **mọi mô hình và cả q/q′** là relevant, rồi áp cùng tập relevance giả định theo seed cho tất cả mô hình trên cùng corpus. **Không ghi thêm nhãn gold.**',
    '- Bootstrap CI 95% theo semantic seed, 2.000 lặp mặc định. CI chỉ phản ánh biến thiên mẫu truy vấn, không bao hàm bất định của nhãn.',
    '- **Cảnh báo:** đây là phân tích hồi cứu; confirmation split đã được quan sát trước khi thiết kế thử nghiệm độ nhạy này.',
    '', '## Đối chiếu kỹ thuật','',
    f'- {n_read:,} ranking rows, {len(t):,} Top-10 rows và {len(w):,} hàng paired/scenario: PASS.',
    '- Tái tính nDCG@10, MRR@10 và Hit@10 trên sparse inherited qrels: PASS (sai số max < 1e-8).',
    '', '## Kết quả: ΔnDCG@10 trung bình trên B/confirmation','',
    '| Mô hình | Qrels kế thừa | Top-1 giả định | Top-3 giả định |','|---|---:|---:|---:|']
  for model in sorted(nd[nd.corpus=='B'].model.unique()):
   sub=nd[(nd.corpus=='B')&(nd.model==model)].set_index('scenario')
   lines.append('| '+model+' | '+' | '.join(f'{float(sub.loc[s,"mean_delta"]):+.4f}' for s in scenarios)+' |')
  lines+=['','**Diễn giải:** sự khác biệt giữa các cột cho biết mức nhạy của kết quả với việc tài liệu unjudged bị coi như nonrelevant trong phép tính metric. Các cột giả định không là ước lượng chính xác của relevance thật; thậm chí chưa phải giới hạn trên/dưới toán học.',
   '', '## Tỷ lệ Top-1 unjudged trên B/confirmation','',
   '| Model | Original | Code-switched |','|---|---:|---:|']
  for m in sorted(x.model.unique()):
   r1=float(x[(x.model==m)&(x.query_variant=='original')].rate.iloc[0]);r2=float(x[(x.model==m)&(x.query_variant=='cs')].rate.iloc[0]);lines.append(f'| {m} | {formatpct(r1)} | {formatpct(r2)} |')
  lines+=['','## Rủi ro khoa học và quyết định','',
    '1. **Chưa thể thay thế đánh giá relevance bằng code.** Qrels positive kế thừa có thể sai và các passages mới có thể thực sự liên quan. Hai kịch bản cực đoan chỉ là stress tests.',
    '2. **Không tự động chỉnh dataset hoặc lấp nhãn.** Giữ nguyên gold query set, qrels nguồn và ranking. Nhãn thủ công nếu bổ sung phải lưu một phiên bản qrels mới, với audit độc lập.',
    '3. **Review queue** 80 cặp query–document, gồm 60 unjudged Top-1 và 20 inherited positive để kiểm định. Chỉ từ exploration/development, không sử dụng confirmation để chọn danh sách. Reviewers không được cung cấp điểm số mô hình trong form mù nếu cần bảo đảm độc lập.',
    '4. **Thử nghiệm tiếp theo**: xác minh vector↔text span RQ2 với tokenizer và expansion model-native, so sánh với lexical overlap/same-language paraphrase baseline; thiết lập một holdout mới nếu cần xác nhận thực sự độc lập.',
    '5. **Chưa đóng Giai đoạn 3** chỉ sau phép kiểm định này. Báo cáo/phần Discussion dựa trên những kết quả đã xác nhận, nhấn mạnh hạn chế qrels và tính hồi cứu.',
    '', '## Các file đầu ra','',
    '- `02_Sensitivity/paired_metrics_three_scenarios.csv`: metrics theo seed/model/corpus/scenario',
    '- `02_Sensitivity/sensitivity_summary.csv`: trung bình, CI 95% và tỷ lệ thay đổi theo split',
    '- `02_Sensitivity/top1_unjudged_exposure.csv`: tỷ lệ tài liệu không có qrel tại Top-1',
    '- `03_Qrel_Review/pilot_review_queue_80.csv`: phiếu adjudication chưa có nhãn',
    '- `06_Figures/`: hình so sánh sensitivity và unjudged exposure',
    '- `01_Inputs_Metadata/source_and_audit.json`: SHA-256 và PASS checks.',
    '', '> Kết quả thống kê này mô tả tác động đo được dưới giả định qrel cụ thể; không chứng minh nhân quả về code-switching và cũng không chứng minh tính đúng sai của từng passage.']
  (out/'04_Reports/G3_01_Qrel_Sensitivity_Initial_VI.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
  print(json.dumps({'base_errors':errors,'input_n':n_read,'paired_scenario_rows':len(w),'review_rows':len(queue),'B_confirmation_delta_ndcg':nd[nd.corpus=='B'][['model','scenario','mean_delta']].to_dict('records')},ensure_ascii=False,indent=2))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--ranking-zip',type=Path,required=True);p.add_argument('--report-zip',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--bootstrap-n',type=int,default=2000); main(p.parse_args())
