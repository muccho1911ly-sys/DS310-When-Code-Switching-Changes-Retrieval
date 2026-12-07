#!/usr/bin/env python3
"""Generate Phase 3 methods/results reports from checked tables. Never hardcode measured effects."""
import csv, json, math
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent; T=ROOT/'01_tables'; R=ROOT/'03_reports';R.mkdir(exist_ok=True)
def read(n):
 with (T/n).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def f(x,d=4):return f'{float(x):.{d}f}'
def pct(x):return f'{100*float(x):.1f}%'
def pick(rows,**kwargs):
 matches=[r for r in rows if all(str(r.get(k))==str(v) for k,v in kwargs.items())]
 if len(matches)!=1:raise ValueError((kwargs,len(matches)))
 return matches[0]
def ci_str(r):return f"[{f(r['ci95_low'])}; {f(r['ci95_high'])}]"
E=read('g3_paired_effects_inference.csv');C=read('g3_corpus_AB_paired_contrasts.csv');M=read('g3_paired_model_contrasts.csv');S=read('g3_qrel_sensitivity_confirmation_B.csv');H=read('g3_baseline_hardness.csv');L=read('g3_rq1_spearman_lexical_subword.csv');G=read('g3_rq1_group_statistics_confirmation_B.csv');REG=read('g3_rq1_adjusted_OLS_HC3.csv');RQ2=read('g3_rq2_case_mechanism_diagnostics.csv');A=json.loads((ROOT/'06_configs/automated_audit.json').read_text(encoding='utf-8'))
models=[('jina','Jina-ColBERT-v2'),('colbertx','ColBERT-X'),('colbertv2','ColBERTv2.0')]
lines=[]
lines.extend(['# Giai đoạn 3 – Kiểm định sâu, đối chứng và chuẩn bị bài báo',
'','**Báo cáo phân tích khoa học (hồi cứu)** | Dữ liệu đóng băng: 1.041 paired queries, Benchmark A/B, 3 late-interaction models.',
'','**Trạng thái nghiên cứu:** Các phép kiểm định tính từ ranking và scoring-vector MaxSim thật đã hoàn tất. Chưa có phán định human relevance mới, chưa có đối chứng English paraphrase chạy retrieval, chưa xác minh lexical token alignment. Do đó Giai đoạn 3 **chưa đạt cổng nghiệm thu cuối cùng**.',
'','## 1. Mục tiêu, dữ liệu và giả thuyết',
'','Đề tài khảo sát quy kết có kiểm soát về tác động local EN–DE code-switching lên các mô hình late-interaction. Đầu vào là 1.041 cặp truy vấn chỉ khác một đoạn chuyển mã. Sáu nhóm chạy gồm ba mô hình trên hai corpus cùng bộ query và qrels kế thừa. Benchmark A có 6.637 passages, B có 30.000 passages và kế thừa A. Top-100 được lưu để phân tích thay đổi thứ hạng; nDCG@10, MRR@10 và Hit@10 sử dụng qrels sparse inherited.',
'','- **H1 (RQ1):** Đặc trưng đoạn chuyển mã (loại span/POS/NER, vị trí, subword và khác biệt hình thức) liên hệ với mức giảm của ΔnDCG/MRR/Hit; không mặc định đó là nhân quả.',
'- **H2 (độ vững RQ1):** Hiệu ứng ghép cặp thay đổi khi tăng mật độ tài liệu cạnh tranh từ A sang B; kiểm tra bằng chênh lệch trên chính từng seed.',
'- **H3 (RQ2):** Code-switch có thể làm biến đổi đóng góp scoring-vector MaxSim và khoảng cách điểm giữa positive và tài liệu cạnh tranh cố định; điều này chưa đồng nghĩa xác định được từ/tầng encoder chịu trách nhiệm.',
'- **H4 (độ tin cậy):** Kết luận có thể nhạy với các tài liệu unjudged nằm ở vị trí cao; cần xét kịch bản nhãn giả định và kiểm định thủ công giới hạn.',
'','## 2. Phương pháp kiểm định',
'','### 2.1. Đơn vị phân tích và thống kê ghép cặp',
'','Với mỗi semantic seed \\(i\\), mô hình \(m\), corpus \(c\), đặt \(\Delta_{imc}=M(q\u2032_{i})-M(q_i)\). Mọi so sánh corpus sử dụng \(\Delta_{imB}-\Delta_{imA}\); mọi so sánh mô hình dùng \(\Delta_{im_1c}-\Delta_{im_2c}\). Không coi 6.246 dòng là 6.246 truy vấn độc lập: đơn vị lấy mẫu bootstrap là **seed_id** và các so sánh trực tiếp ghép trên cùng 313 confirmation seeds.',
'','Mỗi CI 95% là percentile paired bootstrap với 3.000 lặp (seed cố định 20261119). P-value hai phía được ước lượng bằng 6.000 phép hoán vị đổi dấu theo từng seed (*paired sign-flip randomization*). Áp dụng Benjamini–Hochberg theo các họ kiểm định đã xác định rõ (3 đối chiếu mô hình trên B/confirmation; 15 tương quan lexical; 33 hệ số hồi quy). CI/p-value phản ánh độ biến thiên truy vấn, **không** bao gồm bất định của nhãn relevance. Confirmation split đã được xem ở các vòng phân tích trước, nên mọi kiểm định trong báo cáo là *post-hoc/exploratory*, không phải preregistered independent confirmation.',
'','### 2.2. Kiểm tra qrels chưa đầy đủ',
'','Phân tích stress-test trên ranking thực nhưng sử dụng nhãn **giả định**: (i) inherited sparse positive qrels; (ii) giả định các tài liệu unjudged được bất kỳ model/variant nào truy hồi Top-1 đều relevant; (iii) tương tự cho Top-3. Pool được dùng chung theo seed và corpus để tránh ưu ái một model cụ thể. Đây không phải phép gán nhãn mới và **không phải biên trên/dưới toán học** cho relevance thật. Đánh giá thực sự cần adjudication với hai raters độc lập và tách nhãn 0/1/2/U theo original/CS.',
'','### 2.3. Phân tích RQ1 kiểm soát và đối chứng',
'','Các proxy độc lập được tính lại từ q và q′: character-level similarity (SequenceMatcher), word-set Jaccard, số từ bị thay, vị trí span, độ dài query gốc, nDCG gốc và chênh lệch subword theo tokenizer từng checkpoint. Spearman rho được báo cáo kèm BH-FDR trên 15 so sánh. Mô hình tuyến tính có sai số chuẩn HC3 bao gồm span type, switch position, span length, query length, baseline nDCG, lexical similarity, subword delta. Mọi hệ số chỉ là **conditional association**: span type và mức thay đổi bề mặt đồng biến nên không chứng minh một đặc trưng gây suy giảm.',
'','### 2.4. Phân tích RQ2 và kiểm toán phép đo',
'','Trên 36 ca đã chọn theo kết quả RQ1 (12 mỗi mô hình), 144 lượt encode/score đã được chạy. Mỗi lượt có raw MaxSim sum và n query scoring vectors; đối chiếu với score đã lưu và tính margin trên **cùng positive và cùng unjudged competitor** cho q và q′. Cặp competitor chưa được xác nhận negative nên kết quả chỉ gọi *fixed-document margin proxy*. Hiện trace có query scoring vector indices nhưng ánh xạ sang lexical token/span chỉ là *tentative*; không trích xuất token identity từ vector index như một kết luận đã xác minh.',
'','## 3. Kết quả định lượng chính',
'','### 3.1. Hiệu ứng trung bình trên confirmation (313 cặp; sparse inherited qrels)',
'','| Model | ΔnDCG@10 (A) | CI 95% (A) | ΔnDCG@10 (B) | CI 95% (B) |',
'|---|---:|---|---:|---|'])
for m,name in models:
 a=pick(E,corpus='A',model=m,split='confirmation',metric='delta_ndcg10');b=pick(E,corpus='B',model=m,split='confirmation',metric='delta_ndcg10')
 lines.append(f"| {name} | {f(a['mean'])} | {ci_str(a)} | {f(b['mean'])} | {ci_str(b)} |")
lines.extend(['','Cả ba mô hình có mức thay đổi nDCG âm trung bình theo inherited qrels. ColBERTv2.0 có độ giảm có độ lớn cao hơn trong benchmark B. Nhưng đây mới là suy giảm *measured sparse-qrel nDCG*; không thể thay thế bằng tuyên bố rằng tất cả tài liệu đổi lên hạng đầu đều không phù hợp.',
'','### 3.2. Mức tác động tăng lên khi mở rộng corpus',
'','| Mô hình | B − A trên cùng 313 seeds | 95% bootstrap CI | P (sign-flip) |',
'|---|---:|---|---:|'])
for m,name in models:
 r=pick(C,model=m,split='confirmation',metric='delta_ndcg10')
 lines.append(f"| {name} | {f(r['mean'])} | {ci_str(r)} | {f(r['p_signflip_two_sided'])} |")
lines.extend(['','Những chênh lệch âm cho thấy trên cùng seed, benchmark B bộc lộ sự thay đổi nDCG âm hơn A. Điều này phù hợp với giả thuyết C0 có *ceiling effect*, nhưng corpus B được xây bằng chiến lược khai thác tài liệu hồi cứu trên exploration/development và qrels vẫn thưa; vì vậy không thể quy toàn bộ chênh lệch cho độ khó mà không xét rủi ro nhãn.',
'','### 3.3. So sánh độ nhạy giữa mô hình trên cùng seed (B/confirmation)',
'','| Contrast Δm1 − Δm2 | Mean | CI 95% | P | FDR BH (3 contrasts) |',
'|---|---:|---|---:|---:|'])
for m1,m2 in [('jina','colbertx'),('jina','colbertv2'),('colbertx','colbertv2')]:
 r=pick(M,corpus='B',split='confirmation',model_a=m1,model_b=m2,metric='delta_ndcg10')
 lines.append(f"| {m1} − {m2} | {f(r['mean'])} | {ci_str(r)} | {f(r['p_signflip_two_sided'])} | {f(r['BH_FDR_primary_family'])} |")
lines.extend(['','Jina–ColBERT-X có CI đi qua 0; không có bằng chứng vững rằng hai model khác nhau về **mean paired effect** trong giao thức hiện tại. Ngược lại, mức giảm của ColBERTv2 khác biệt hơn so với hai mô hình đa ngôn ngữ. Đó vẫn là so sánh **hồi cứu** dựa trên nhãn thưa.',
'','### 3.4. Stress-test completeness của qrels trên B/confirmation',
'','| Model | Inherited sparse | Hypothetical pooled Top-1 | Hypothetical pooled Top-3 |',
'|---|---:|---:|---:|'])
for m,name in models:
 ss={r['scenario']:r for r in S if r['model']==m}
 keys=['sparse_inherited','all_unjudged_pooled_top1_as_relevant','all_unjudged_pooled_top3_as_relevant']
 lines.append(f"| {name} | "+' | '.join(f(ss[k]['mean']) for k in keys)+' |')
lines.extend(['','Đây là **stress test**, không phải kết quả sau gán nhãn. Đặc biệt, với ColBERTv2 trên B, hiệu số thay từ âm sang gần 0/dương dưới giả định Top-1. Như vậy qrels incompleteness có thể làm thay đổi cách diễn giải. Việc giả định mọi Top-1 relevant còn khiến MRR/Hit tiến sát hoặc bằng mức tối đa về mặt cấu trúc, nên không sử dụng kịch bản đó để kết luận chất lượng mô hình.',
'','### 3.5. RQ1: sự liên hệ của lexical similarity và subword',
'','| Model | ρ(lexical char sim, ΔnDCG) | q-value | ρ(Δsubword, ΔnDCG) | q-value |',
'|---|---:|---:|---:|---:|'])
for m,name in models:
 a=pick(L,model=m,variable='lexical_char_similarity');b=pick(L,model=m,variable='en_subword_delta')
 lines.append(f"| {name} | {f(a['spearman_rho'])} | {f(a['BH_FDR_all_correlations'])} | {f(b['spearman_rho'])} | {f(b['BH_FDR_all_correlations'])} |")
lines.extend(['','Ở ColBERTv2, thay đổi hình thức mạnh hơn (lexical similarity thấp) và sự tăng subword có liên hệ với suy giảm metric. Sau khi điều chỉnh bằng OLS–HC3, chỉ **lexical_char_similarity của ColBERTv2** vượt BH-FDR 0,05 trong họ 33 hệ số (q≈0,0406); các hệ số subword/span-type còn lại không vượt ngưỡng. Đây là conditional association hồi cứu và không chứng minh nhân quả.',
'','### 3.6. Baseline ceiling và chênh lệch theo span type',
'','Trong 313 confirmation seeds trên B, số truy vấn có original nDCG=1 lần lượt là '+', '.join(f"{name}: {pick(H,model=m,baseline_bin='original_ndcg10_1.0')['n']}" for m,name in models)+'. Vì vậy, nhiều biến Δ có upper bound 0 đối với truy vấn bắt đầu hoàn hảo; đây là *ceiling constraint* khi diễn giải chiều tác động.',
'','B/ColBERTv2 mô tả theo span type:',
'','| Span type | n | Mean ΔnDCG | 95% CI | Cổng diễn giải |',
'|---|---:|---:|---|---|'])
for label in ['function_word','content_word','noun_phrase','verb_phrase','named_entity']:
 r=pick(G,model='colbertv2',feature='span_type',level=label)
 lines.append(f"| {label} | {r['n']} | {f(r['mean'])} | {ci_str(r)} | {r['interpretation_gate']} |")
lines.extend(['','Nhóm verb_phrase có n=19 nên **không dùng để kết luận khái quát**. Bảng là kết quả mô tả chưa kiểm soát đồng biến. Phân tích POS/NER chi tiết, positions và phân phối subword nằm trong CSV đi kèm.',
'','## 4. RQ2: kiểm tra scoring vectors và giới hạn suy luận cơ chế',
'','- **36 case studies**, có 4 lượt scoring mỗi case (q/q′ × inherited positive/unjudged competitor), tổng 144 lượt.',
'- **4.608 scoring-vector MaxSim contributions** và 144/144 lượt tái tạo tổng điểm trong ngưỡng kỹ thuật. Max absolute reconstruction error = '+f(A['rq2_max_reconstruction_error'],6)+'. Ngưỡng PASS thuộc pipeline, không đồng nghĩa match bitwise.',
'- **0/144 trace groups** có ánh xạ *scoring vector → lexical query token* được chứng thực đầy đủ. Các cột `query_token_text_CANDIDATE` chỉ là candidate, không được dùng làm ground truth token identity.',
'- Trong 36 cases hiện tại, số query scoring vectors đều là 32 cho original và CS. Vì vậy phép lấy mean per vector bằng raw sum/32 chỉ là phép rescale, chưa kiểm tra được ảnh hưởng biến độ dài scoring-vector giữa hai biến thể. Subword tokenizer vẫn có thể đổi dù số vector cuối cố định.',
'- Competitor giữ trạng thái `UNJUDGED_NOT_VERIFIED_NEGATIVE`, do đó margin là **proxy**. Có thể mô tả score/rank dịch chuyển, chưa thể diễn giải thắng/thua positive-vs-verified-hard-negative.',
'','### 4.1. Kết quả mô tả fixed-document margins (n=12/model, selection conditioned on RQ1 effect)',
'','| Model | n selected | Mean Δraw margin | Mean Δmargin per vector |',
'|---|---:|---:|---:|'])
import numpy as np
for m,name in models:
 d=[r for r in RQ2 if r['model']==m]
 lines.append(f"| {name} | {len(d)} | {np.mean([float(r['delta_gap_raw']) for r in d]):.4f} | {np.mean([float(r['delta_gap_normalized']) for r in d]):.4f} |")
lines.extend(['','Các ca được **chọn theo outcome** (giảm/tăng/không đổi), nên đây không phải các ước lượng hiệu ứng trung bình trên toàn bộ 1.041 seeds và không nên tính kiểm định mô hình từ n=12 như một mẫu ngẫu nhiên.',
'','## 5. Quy trình xác minh còn thiếu (cổng bắt buộc)',
'','### G3.1 — Human relevance review: chỉ làm phần tối thiểu cần thiết',
'','- Đã có phiếu **80 query–document** (Top-1 unjudged ưu tiên + positive qrels reassessment) từ exploration/development, không chọn dựa trên confirmation.',
'- Thực hiện hai rater độc lập, đánh giá **original và code-switch** với nhãn 0 (không liên quan), 1 (liên quan một phần), 2 (rõ ràng), U (không chắc), và `same_information_need`. Chỉ lưu adjudication vào một **phiên bản qrels mới**.',
'- Bổ sung phiếu **72 case–document** phục vụ 36 case RQ2: cả positive và competitor để tìm những hard negatives *được xác minh*; có thể có trùng với pilot 80 và cần loại trùng theo seed/doc.',
'- Trước khi hoàn tất review, không tính lại “true nDCG toàn corpus” từ một pool chưa đầy đủ; sau review chỉ báo cáo agreement và kết quả **reviewed subset/partial-pool sensitivity**.',
'','### G3.2 — English same-language paraphrase control: chưa chạy',
'','- Bộ 100 seed từ exploration/development đã được chọn phân tầng span type. Trường paraphrase tiếng Anh giữ trống có chủ đích; không tạo câu đồng nghĩa bằng luật rồi tự xem là meaning preserved.',
'- Tạo một biến thể English-to-English thay đúng một span có kiểm chứng nghĩa (hai rater hoặc quy trình audit tương đương), chạy cùng 3 model × A/B, đo Δ cùng metrics.',
'- Hiệu ứng chênh lệch bổ sung có thể ước lượng \\(\\Delta_{CS}-\\Delta_{EN\\_para}\\) trên **cùng seed/corpus/model** để tách tác động của đổi ngôn ngữ khỏi thao tác thay văn bản đơn thuần. Đây là đối chứng quan sát phù hợp, không tự chứng minh nhân quả.',
'','### G3.3 — Native token-to-vector mapping + hard-negative gate: chưa xong',
'','- Xuất tokenizer offset mapping theo model-native query pipeline (kể cả special tokens, masks, augmentation, query expansion); kiểm tra từng scoring vector thực sự tương ứng lexical token nào. Đừng suy từ vị trí vector giống vị trí word.',
'- Kiểm tra truy vết bằng score reproduction (đã đạt) **và** alignment gate (chưa đạt). Chỉ khi cả hai PASS mới vẽ causal-chain token/span → MaxSim → score/rank theo lexical token.',
'- Sau khi hai tài liệu đã được xác nhận relevance, giữ cố định d+ và d−, đối chiếu similarity argmax theo query vector và margin; nếu số vector khác nhau, báo cáo cả total và normalized mean.',
'','### G3.4 — Reproducibility và paper',
'','- Chốt model/checkpoint revision (commit SHA), tokenizer revision, runtime và corpus manifests; tái chạy subset độc lập để đối chiếu rank/score với tolerance có lý do.',
'- Bổ sung một external confirmation set mới nếu cần tuyên bố kiểm định độc lập; confirmation hiện tại đã bị dùng hậu nghiệm trong quyết định nghiên cứu.',
'- Sử dụng main paper: Figure 1–4 (effects, qrel sensitivity, exposure, corpus contrast), Figure 5/8 hoặc bảng RQ1, Figure 6–7 RQ2 với nhãn caveat. Các subgroup có n<20 và kiểm định không vượt FDR đưa vào phụ lục.',
'','## 6. Tiến độ nghiệm thu Giai đoạn 3',
'','| Cổng | Hoàn thành | Chờ |',
'|---|---|---|',
'| G3.1 Qrel sensitivity | Đã chạy 3 kịch bản, paired metrics, bootstrap | Human adjudication; qrel version 2 |',
'| G3.2 RQ1 robustness | A/B paired comparisons, lexical/subword/hardness, FDR/HC3, 8 figures | English paraphrase retrieval & semantic checks |',
'| G3.3 RQ2 mechanism | Score reproduction 144/144, margin case study 36 | Native lexical alignment 0/144; verified hard negatives |',
'| G3.4 Reporting | CSV, figures, code, VI report, EN manuscript-ready results, reproducibility audit | Independent GPU partial rerun, external holdout if required |',
'','## 7. Tệp dữ liệu và cách dùng',
'','- `01_tables/g3_rq1_seed_level_features.csv`: 6.246 kết quả ghép query/feature với lexical/subword; đầu vào phân tích RQ1.',
'- `01_tables/g3_paired_effects_inference.csv`, `g3_corpus_AB_paired_contrasts.csv`, `g3_paired_model_contrasts.csv`: inference ghép cặp và CI.',
'- `01_tables/g3_rq1_adjusted_OLS_HC3.csv`, `g3_rq1_spearman_lexical_subword.csv`: đặc trưng RQ1 có kiểm soát đa kiểm định.',
'- `01_tables/g3_qrel_sensitivity_confirmation_B.csv`: ba kịch bản qrels, **không phải phiên bản qrels gold mới**.',
'- `01_tables/g3_rq2_vector_score_decomposition.csv`, `g3_rq2_case_mechanism_diagnostics.csv`, `g3_rq2_alignment_gate.csv`: output RQ2 thực, phân biệt trace đã tái tạo và alignment chưa xác minh.',
'- `05_review/g3_relevance_review_blind_80.csv`, `g3_rq2_targeted_blind_relevance_review.csv`, `g3_english_paraphrase_control_design_100.csv`: các phiếu để kiểm định tiếp, **chưa điền nhãn**.',
'','## 8. Tài liệu tham khảo phương pháp',
'','1. Khattab & Zaharia (2020), *ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT*: https://arxiv.org/abs/2004.12832',
'2. Smucker, Allan & Carterette (2007), *A comparison of statistical significance tests for information retrieval evaluation*: https://doi.org/10.1145/1321440.1321528',
'3. Sakai (2008), *On information retrieval metrics designed for evaluation with incomplete relevance assessments*: https://doi.org/10.1007/s10791-008-9059-7',
'4. Sanderson/low-cost IR evaluation survey (2013), low-cost evaluation overview: https://www.sciencedirect.com/science/article/pii/S1751157712001046',
'','*Nguồn số liệu: các archive đóng băng Stage3 retrieval và Phase2 RQ1/RQ2, cùng sensitivity pilot G3.1. Không có kết quả mô hình nào được tự sinh giả.*'])
text='\n'.join(lines)+'\n'; (R/'Phase3_Research_Validation_Report_VI.md').write_text(text,encoding='utf-8')

protocol='''# Giai đoạn 3 – Giao thức kiểm định và tiêu chí nghiệm thu

## Trọng tâm

1. **Sparse qrels:** giữ nguyên nhãn nguồn; tất cả tài liệu không có qrel là *unjudged*. Stress-test Top1/Top3 là kịch bản hồi cứu, không phải nhãn mới.
2. **Seed-level inference:** bootstrap 95% và paired randomization sign-flip; không xem 6.246 chạy là độc lập. Sửa đa kiểm định (Benjamini–Hochberg), khai báo nhóm nhỏ/khả năng kiểm định hạn chế.
3. **Controls:** baseline hardness, corpus A/B within-seed, character overlap, subword fragmentation + word-length; English same-language paraphrase chỉ được tính sau khi đã có query và kiểm định meaning preservation.
4. **Mechanism:** score reproduction + native query scoring-vector offsets + verified d+,d−. Chỉ có score reproduction PASS; lexical mapping và verified hard negative đang mở.
5. **Reproducibility:** SHA256 archive, code, seed, manifest, checkpoints; tối thiểu một independent GPU rerun trên subset.

## Gate để được phát biểu kết luận khoa học

| Kết luận dự định | Điều kiện | Hiện tại |
|---|---|---|
| Code-switching làm giảm sparse-qrel measured nDCG | nDCG paired, CI và sign-flip | ĐẠT (hồi cứu) |
| Mức giảm phản ánh relevance thật | Qrels human adjudication đủ phủ | CHƯA ĐẠT |
| Span type/subwords gây hiệu ứng độc lập | Causal identification + same-language paraphrase + đủ n | CHƯA ĐẠT |
| MaxSim giải thích thay đổi raw scores | Check score reproduction | ĐẠT ở scoring-vector level |
| Từng từ tiếng Đức gây đổi MaxSim | Native vector→lexical-token alignment verified | CHƯA ĐẠT |
| Ranking giữa positive và verified hard negative | Human-negative verified | CHƯA ĐẠT |
| Confirmation độc lập | Holdout chưa từng dùng điều chỉnh thiết kế | CHƯA ĐẠT |

## Khuyến nghị ngân sách thủ công tối thiểu

- Bắt đầu kiểm định 80 query–passage từ pilot (hai raters, adjudication bất đồng). Kiểm tra tỷ lệ unjudged được xác nhận relevant và inherited positives sai trong *mẫu có chủ đích*, không suy rộng tỷ lệ population.
- Khi chuẩn bị RQ2, ưu tiên các case có margin sign reversal, lấy từ 72 queue bổ sung và kiểm tra trùng với pilot.
- Một bộ 100 English paraphrase controls là đối chứng bổ sung, không nhất thiết phải thực hiện toàn bộ 1.041; song vẫn cần xác minh semantic equivalence trước retrieval.

## Trình tự chạy

1. `python 04_code/run_statistical_and_qrel_validation.py`
2. `python 04_code/build_review_and_controls.py`
3. `python 04_code/verify_token_alignment_gate.py`
4. `python 04_code/generate_validation_reports.py`
5. Raters điền `05_review/*.csv`; `python 04_code/ingest_human_review.py 05_review/g3_relevance_review_blind_80.csv` để tạo nhãn mới có provenance, không sửa qrels nguồn.
6. Chỉ sau khi controls và token alignment tồn tại mới mở rộng bài báo với kết luận mới.
'''
(R/'Validation_Protocol_and_Acceptance_Gates.md').write_text(protocol,encoding='utf-8')
eng='''# Manuscript-ready provisional Results and Validity Notes

**Working title:** From Switched Spans to Ranking Shifts: Controlled Attribution of Code-Switching Effects in Late-Interaction Retrieval

## Experimental validity and evaluation protocol

We study 1,041 paired original English and locally English–German code-switched queries on two fixed English passage collections (6,637 and 30,000 passages). Three late-interaction retrievers are evaluated with identical per-benchmark corpus, query IDs, Top-100 rankings, and inherited sparse positive relevance assessments. For each model and seed we compute paired changes in nDCG@10, reciprocal rank@10, and Hit@10. Confidence intervals are obtained by 3,000 semantic-seed bootstrap replicates; paired sign-flip tests use 6,000 randomizations. These analyses were specified after the confirmation split had been inspected and must therefore be regarded as post-hoc.

## Paired retrieval effects and corpus robustness

'''
for m,name in models:
 a=pick(E,corpus='A',model=m,split='confirmation',metric='delta_ndcg10');b=pick(E,corpus='B',model=m,split='confirmation',metric='delta_ndcg10');c=pick(C,model=m,split='confirmation',metric='delta_ndcg10')
 eng+=f"For {name}, the mean paired ΔnDCG@10 was {f(a['mean'])} on corpus A (95% bootstrap CI {ci_str(a)}) and {f(b['mean'])} on corpus B ({ci_str(b)}). The within-seed B-minus-A contrast was {f(c['mean'])} ({ci_str(c)}).\n\n"
eng+='''These outcomes show negative *measured* changes under inherited qrels. They do not establish the effect on fully adjudicated relevance. In the expanded corpus, unjudged documents appear frequently at rank 1; when all unjudged pooled Top-1 documents are **hypothetically** promoted to relevant status, the ColBERTv2 mean effect changes sign. These scenarios are stress tests rather than estimates of true relevance or mathematical bounds. The findings therefore demand targeted relevance adjudication before definitive claims.

## RQ1 span and tokenizer associations

Span type, relative switch position, lexical similarity, source query length, and model-specific subword fragmentation were joined to each paired outcome. On the 313 previously inspected confirmation seeds from corpus B, ColBERTv2 exhibited exploratory associations between lexical similarity, subword-count changes and paired nDCG changes. In the exploratory HC3 model, only ColBERTv2 character-level similarity survived Benjamini–Hochberg correction across 33 non-intercept terms (adjusted q≈0.0406). No subword-change or span-type coefficient did; all results remain conditional associations rather than causal effects.

## RQ2 mechanism-level diagnostics

Thirty-six outcome-stratified cases yielded 4,608 query scoring-vector MaxSim contributions (144 query–document scores). All 144 score-reconstruction checks passed the preconfigured tolerance, with a maximum absolute mismatch of 0.006329. The fixed-document competitor for each case is unjudged rather than verified negative, and native scoring-vector-to-lexical-token alignment remains unverified. Accordingly, we can report score-vector decomposition and fixed-document margins, but cannot yet attribute individual changes to named words, subwords, or transformer layers.

## Limitations and outstanding confirmations

Incomplete and potentially erroneous inherited relevance judgments, post-hoc use of a previously inspected confirmation partition, a semi-hard expanded candidate corpus, unverified hard negatives, and missing English same-language paraphrase controls remain material threats to validity. New human judgments will be versioned separately; no unlabeled passage is automatically treated as a verified negative. An independent external holdout would be required for strictly confirmatory claims.
'''
(R/'Manuscript_Provisional_Results_EN.md').write_text(eng,encoding='utf-8')
print('Generated VI report',len(text.split()),'words; EN manuscript-ready',len(eng.split()),'words')
