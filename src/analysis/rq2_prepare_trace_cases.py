#!/usr/bin/env python3
"""Stage 5 CPU stage: select cases from actual Stage 3 outputs, compute audited fixed-document score/rank traces.
Token-level embeddings are NOT present in Stage3; dedicated GPU notebook must create them.
"""
from pathlib import Path
import numpy as np, pandas as pd, json, csv, hashlib, zipfile
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'analysis/RQ2';T=OUT/'tables';T.mkdir(parents=True,exist_ok=True)
X=pd.read_csv(ROOT/'analysis/RQ1/tables/rq1_results.csv',dtype={'seed_id':str})
P=pd.read_csv(ROOT/'analysis/RQ2/tables/rq2_original_all_seed_fixed_doc_margin_proxies.csv',dtype={'seed_id':str})
G=pd.read_csv(ROOT/'dataset/cs_gold_main_local_1041.csv',dtype={'seed_id':str})
J=P[(P.corpus=='B')&(P.data_split!='confirmation')].merge(
    X[(X.corpus=='B')][['seed_id','model','pair_id','original_query','cs_query','source_span_en','target_span_de','en_char_start','en_char_end','head_pos','source_entity_label','delta_ndcg10','top10_jaccard','data_split']],
    on=['seed_id','model','data_split'],how='left',validate='one_to_one',suffixes=('','_RQ1'))
assert len(J)>2000 and J.pair_id.notna().all()
# Score and response bins are explicitly defined prior to selection. Never select from confirmation.
J['effect_category']=np.select([J.delta_ndcg10<-0.01,J.delta_ndcg10>0.01],['decrease','increase'],default='unchanged')
# case selection diverse span; up to 4 per category per model; prefer consensus for reproducibility; stable with ranking churn
J['span_type']=J.span_type.astype(str)
selection=[]; used=set()
for model in ['jina','colbertx','colbertv2']:
 for category in ['decrease','increase','unchanged']:
  df=J[(J.model==model)&(J.effect_category==category)].copy()
  df['priority']=np.where(category=='unchanged',1-df.top10_jaccard,df.delta_ndcg10.abs())
  df=df.sort_values(['priority','seed_id'],ascending=[False,True])
  # First each span type then fill; restrict per model to 4 cases/category
  collected=[]
  for sp in ['function_word','content_word','noun_phrase','verb_phrase','named_entity']:
   sub=df[(df.span_type==sp)&(~df.seed_id.isin(used))]
   if len(sub) and len(collected)<4:collected.append(sub.iloc[0]);used.add(sub.iloc[0].seed_id)
  for _,r in df.iterrows():
   if len(collected)>=4:break
   if r.seed_id in used:continue
   collected.append(r);used.add(r.seed_id)
  assert len(collected)==4,(model,category)
  selection+=collected
cases=pd.DataFrame(selection)
cases['case_id']=[f'RQ2_{i+1:03d}' for i in range(len(cases))]
assert len(cases)==36 and cases.seed_id.is_unique
cases['positive_doc_id']=cases['positive_doc_id_INHERITED_UNVERIFIED'].astype('int64').astype(str)
cases['competitor_doc_id']=cases['candidate_doc_id_UNJUDGED'].astype('int64').astype(str)
cases['positive_status']='INHERITED_QREL_SEMANTICS_UNVERIFIED'
cases['competitor_status']='UNJUDGED_NOT_ADJUDICATED_NEGATIVE'
cases['case_selection_split']='exploration_or_development_only'
cases['case_selection_reason']=np.where(cases.effect_category=='unchanged','unchanged_ΔnDCG_but_top10_churn','rank_effect_'+cases.effect_category)
cols=['case_id','model','seed_id','pair_id','data_split','effect_category','case_selection_reason','span_type','head_pos','source_entity_label','source_span_en','target_span_de','en_char_start','en_char_end','original_query','cs_query','positive_doc_id','competitor_doc_id','positive_status','competitor_status','positive_text','candidate_text','delta_ndcg10','top10_jaccard','positive_score_original','candidate_score_original','positive_score_cs','candidate_score_cs','gap_original_proxy','gap_cs_proxy','gap_delta_proxy']
cases[cols].to_csv(T/'rq2_case_selection.csv',index=False)
# Carry all 36 cases in GPU CSV, with exact score benchmarks to validate re-encoding against Stage3.
cases[cols].to_csv(T/'rq2_gpu_inputs.csv',index=False)

# Read ranking for selected 36 seeds only; all model corp B, both variants. Also fetch corp A for same seeds as sensitivity.
source=ROOT/'retrieval_results/Stage3_Paired_Rankings_And_Data.zip'
keep=set(cases.seed_id)
parts=[]
with zipfile.ZipFile(source) as source_archive:
 with source_archive.open('stage3/paired_retrieval.csv') as source_stream:
  for ch in pd.read_csv(source_stream,chunksize=200000,dtype={'seed_id':str,'doc_id':str},usecols=['corpus','model','seed_id','pair_id','query_variant','doc_id','rank','score']):
   ch=ch[ch.seed_id.isin(keep)]
   if len(ch): parts.append(ch)
rank=pd.concat(parts,ignore_index=True)
# Validate every selected case cross-variant positive & competitor ranks and scores (no score invention)
rankrows=[];marginrows=[]
for case in cases.itertuples(index=False):
 for corp in ['A','B']:
  d=rank[(rank.corpus==corp)&(rank.model==case.model)&(rank.seed_id==case.seed_id)]
  if len(d)!=200:raise RuntimeError(f'Bad rank completeness {case.case_id} {corp} {len(d)}')
  scores={}
  for v in ['original','cs']:
   dv=d[d.query_variant==v]
   for role,docid,status in [('positive',case.positive_doc_id,case.positive_status),('unjudged_competitor',case.competitor_doc_id,case.competitor_status)]:
    match=dv[dv.doc_id==docid]
    vscore=float(match.score.iloc[0]) if len(match)==1 else np.nan
    rrank=int(match['rank'].iloc[0]) if len(match)==1 else np.nan
    rankrows.append(dict(case_id=case.case_id,seed_id=case.seed_id,model=case.model,corpus=corp,variant=v,document_role=role,document_id=docid,judgment_status=status,rank_top100=rrank,not_in_top100=len(match)==0,rank_capped101=(rrank if len(match) else 101),retrieval_score=vscore))
    scores[(v,role)]=vscore
  op,oc=scores['original','positive'],scores['original','unjudged_competitor']
  cp,cc=scores['cs','positive'],scores['cs','unjudged_competitor']
  marginrows.append(dict(case_id=case.case_id,seed_id=case.seed_id,corpus=corp,model=case.model,effect_category=case.effect_category,
    positive_doc_id=case.positive_doc_id,competitor_doc_id=case.competitor_doc_id,
    positive_score_original=op,competitor_score_original=oc,positive_score_cs=cp,competitor_score_cs=cc,
    fixed_doc_gap_original=op-oc if np.isfinite(op+oc) else np.nan,
    fixed_doc_gap_cs=cp-cc if np.isfinite(cp+cc) else np.nan,
    fixed_doc_gap_delta=(cp-cc)-(op-oc) if np.isfinite(op+oc+cp+cc) else np.nan,
    gap_is_fully_observed=bool(np.isfinite(op+oc+cp+cc)),relevance_status='PROXY_ONLY_positive_inherited;competitor_unjudged'))
rankdf=pd.DataFrame(rankrows);margin=pd.DataFrame(marginrows)
assert len(rankdf)==36*2*2*2 and len(margin)==36*2
# B scores must match supplied earlier proxies to ~1e-5 (no 'row order' mistakes).
merged=margin[margin.corpus=='B'].merge(cases[['case_id','gap_original_proxy','gap_cs_proxy']],on='case_id',validate='one_to_one')
assert np.allclose(merged.fixed_doc_gap_original,merged.gap_original_proxy,atol=1e-5)
assert np.allclose(merged.fixed_doc_gap_cs,merged.gap_cs_proxy,atol=1e-5)
rankdf.to_csv(T/'rank_changes.csv',index=False)
margin.to_csv(T/'score_margin_changes.csv',index=False)
# Flat placeholder with schema not fake measurements
fields=['case_id','model','seed_id','query_variant','document_role','query_vector_index','doc_vector_argmax_index','raw_maxsim_contribution','raw_score_sum_from_trace','n_query_scoring_vectors','normalized_score_per_query_vector','original_vs_cs_span_mapping_status','query_token_text_IF_VERIFIED','query_token_is_switched_span_IF_VERIFIED','score_reproduction_absolute_error','score_reproduction_PASS','cuda_checkpoint','encoder_version']
with (T/'maxsim_trace.csv').open('w',encoding='utf-8',newline='') as f:csv.writer(f).writerow(fields)
(T/'MAXSIM_NOT_YET_MEASURED.md').write_text('# Chưa có token-level trace\n\n`maxsim_trace.csv` hiện chỉ có schema (0 data rows). Truy hồi Chặng 3 lưu scores và ranks, không lưu token embeddings hay argmax MaxSim. Phải chạy `Stage5_RQ2_GPU_Trace_Kaggle.ipynb` để tạo dữ liệu cơ chế thực và so sánh với scores Chặng 3. Không được dùng score margin proxies như kết quả token-level.\n',encoding='utf-8')

# Summaries from real score/rank data, b-only
s=margin[margin.corpus=='B'].groupby(['model','effect_category']).agg(n=('case_id','size'),n_gap_fully_observed=('gap_is_fully_observed','sum'),mean_gap_change=('fixed_doc_gap_delta','mean'),median_gap_change=('fixed_doc_gap_delta','median')).reset_index();s.to_csv(T/'rq2_margin_case_summary.csv',index=False)

lines=['# Chặng 5 — RQ2: Truy vết MaxSim và sự thay đổi thứ hạng','',
'**Trạng thái nghiệm thu:** Chưa hoàn thành token-level mechanistic tracing. Phần chọn case và rank/score-margin từ kết quả retrieval thật đã hoàn thành; token embeddings/MaxSim argmax cần chạy GPU.','',
'## 1. Case selection và phương pháp','',
'- Chọn **36 case** trên Benchmark B, chỉ từ exploration/development, phân tầng theo 3 mô hình × 3 hướng hiệu ứng (`decrease`, `increase`, `unchanged`) × 4 case.','- Nhóm unchanged ưu tiên trường hợp Top-10 Jaccard thấp để truy vết ranking churn khi nDCG không đổi.','- Mỗi case cố định hai doc ID: một `d+` theo positive qrel kế thừa và một đối thủ `d?` **UNJUDGED**, không được gọi là hard negative đã xác minh.','- Xếp hạng, score và margin được lấy trực tiếp từ `paired_retrieval.csv`; không nội suy score cho tài liệu ngoài Top-100.','- Với từng model, **không so sánh trực tiếp raw Sum-MaxSim giữa hai truy vấn có số scoring vectors khác nhau**. GPU trace sẽ lưu cả số vectors và score chia số vectors, đồng thời so khớp lại raw score với retrieval log.','',
'## 2. Bằng chứng truy hồi thực tế đã tính','',
'| Model | Hướng nDCG | n cases | Cặp doc có điểm ở cả q/q′ | Mean Δfixed-doc margin (proxy) |','|---|---|---:|---:|---:|']
for r in s.itertuples(index=False): lines.append(f'| {r.model} | {r.effect_category} | {r.n} | {r.n_gap_fully_observed} | {r.mean_gap_change:+.4f} |')
lines+=['',
'**Diễn giải:** `Δfixed-doc margin = [S(q′,d+)−S(q′,d?)] − [S(q,d+)−S(q,d?)]`. Các con số trên là score-margin **proxies**, chỉ dùng để xác định case và kiểm tra sự cạnh tranh giữa tài liệu. Không đủ chứng minh một token hay một span gây thay đổi điểm tổng.',
'',
'## 3. Phép đo token-level cần thực hiện trên Kaggle','',
'1. Encode cùng `q` và `q′` và các passage cố định theo checkpoint đã dùng ở Chặng 3. Không thực hiện fine-tuning.','2. Lấy mỗi `q_i` và toàn bộ `d_j`, tính `max_j(q_i · d_j)` và `argmax_j`; tổng qua `i` phải tái tạo raw retrieval score trong tolerance được ghi log.','3. Chỉ gán token→span EN/DE nếu có chứng cứ alignment đúng thứ tự vectors; các vector query expansion/padding hoặc special token phải có nhãn riêng, không được lẳng lặng coi là lexical tokens.','4. Phân tích matched-document contribution và score margin, đồng thời tính query-vector-normalized score khi độ dài vectors khác nhau; phép chuẩn hóa này chỉ là sensitivity statistic, không thay thế raw retrieval score.','5. Rà soát negative candidate trước khi diễn giải thay đổi positive-vs-hard-negative như cơ chế cạnh tranh đúng/sai.','',
'## 4. Giới hạn và kết luận','',
'- Đây là phân tích theo case và không đại diện 1.041 seed; selection dựa trên observed effect nên không dùng tỷ lệ thay đổi trong 36 case để ước lượng prevalence.','- `maxsim_trace.csv` hiện **không chứa hàng data thực nghiệm**. Không khẳng định RQ2 hoàn tất trước khi chạy trace GPU và kiểm tra score reproduction.','- Checkpoint có khả năng query augmentation (đặc biệt ColBERTv2/PLAID-X), vì vậy nội dung token text/offset không tự động tương ứng với mọi scoring vector.','- Score ngoài Top-100 và rank thật ngoài Top-100 không thể khôi phục từ ranking file.']
(OUT/'rq2_analysis.md').write_text('\n'.join(lines),encoding='utf-8')
print('STAGE5_CPU_DONE cases=',len(cases),'rank_rows=',len(rankdf),'margins=',len(margin));print(s.to_string(index=False))
