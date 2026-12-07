#!/usr/bin/env python3
"""Quality audit for H03-to-CS candidate generation outputs (technical/heuristic, not gold labels)."""
import argparse, io, json, zipfile, hashlib
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

FLAG_NAMES = [
    'function_word_context_sensitive','named_entity_translation_sensitive',
    'cross_boundary_links','noncontiguous_word_links','partial_source_alignment',
    'itermax_fallback','single_word_switch','multi_word_target',
]

def run(input_zip, out_dir):
    out_dir=Path(out_dir)
    for d in ('data','tables','figures','reports','metadata'):
        (out_dir/d).mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(input_zip) as z:
        names=set(z.namelist())
        required={'cs_candidates.csv','alignment_audit.csv','generation_summary.json','generation_config.json'}
        missing=required-names
        if missing: raise ValueError('Missing files: '+','.join(sorted(missing)))
        df=pd.read_csv(io.BytesIO(z.read('cs_candidates.csv')),keep_default_na=False)
        audit=pd.read_csv(io.BytesIO(z.read('alignment_audit.csv')),keep_default_na=False)
        summary=json.loads(z.read('generation_summary.json'))
        config=json.loads(z.read('generation_config.json'))
        digest=hashlib.sha256(Path(input_zip).read_bytes()).hexdigest()

    checks={
        'n_rows_matches_summary':len(df)==int(summary['n_candidates_generated']),
        'n_seeds_matches_summary':df.seed_id.nunique()==int(summary['selected_seed_pairs']),
        'processed_equals_selected':int(summary['processed_seed_pairs'])==int(summary['selected_seed_pairs']),
        'audit_per_seed_unique':audit.seed_id.is_unique,
        'audit_all_ok':set(audit.status)=={'ok'},
        'candidate_ids_unique':df.candidate_id.is_unique,
        'all_candidate_queries_changed':bool((df.original_query!=df.cs_query).all()),
        'all_source_spans_match_offsets':bool(df.apply(lambda r:r.original_query[int(r.en_char_start):int(r.en_char_end)]==r.source_span_en,axis=1).all()),
        'all_target_spans_match_offsets':bool(df.apply(lambda r:r.parallel_query_de[int(r.de_char_start):int(r.de_char_end)]==r.target_span_de,axis=1).all()),
        'all_replacements_match':bool(df.apply(lambda r:r.original_query[:int(r.en_char_start)]+r.target_span_de+r.original_query[int(r.en_char_end):]==r.cs_query,axis=1).all()),
        'counts_match_audit_per_seed':bool(df.groupby('seed_id').size().sort_index().equals(audit.set_index('seed_id').cs_candidates_generated.sort_index())),
        'all_unverified':bool((df.validation_status=='candidate_unverified').all()),
        'zero_error_seeds':int(summary['n_error_seeds'])==0,
    }
    for x in ('source_coverage','target_gap_tokens','boundary_cross_links','source_n_words'):
        df[x]=pd.to_numeric(df[x],errors='raise')
    flags=df.alignment_quality_flags.fillna('')
    duplicated=df.duplicated(['seed_id','cs_query'],keep=False)
    df['duplicate_cs_query_within_seed']=duplicated
    df['review_reasons']=''
    reasons=[]
    for _,r in df.iterrows():
        ff=str(r.alignment_quality_flags)
        rr=[]
        if r.span_type=='function_word': rr.append('function_word')
        if r.span_type=='named_entity': rr.append('named_entity')
        if r.boundary_cross_links>0: rr.append('cross_boundary_alignment')
        if r.target_gap_tokens>0: rr.append('noncontiguous_target')
        if r.source_coverage<1: rr.append('partial_source_alignment')
        if r.alignment_method=='itermax': rr.append('itermax_fallback')
        if r.duplicate_cs_query_within_seed: rr.append('duplicate_cs_query')
        if r.span_type=='verb_phrase': rr.append('verb_phrase')
        if r.source_n_words>=2:rr.append('multiword_source')
        reasons.append(';'.join(rr) if rr else 'basic_review')
    df['review_reasons']=reasons
    high=(df.span_type.isin(['function_word','named_entity']) | (df.boundary_cross_links>0) |
          (df.target_gap_tokens>0) | (df.source_coverage<1) |
          df.alignment_method.eq('itermax') | duplicated)
    med=(df.span_type.eq('verb_phrase') | (df.source_n_words>=2))
    df['review_priority']=np.where(high,'HIGH',np.where(med,'MEDIUM','STANDARD'))
    df['final_quality_label']='UNREVIEWED'
    df.to_csv(out_dir/'data'/'candidate_quality_audit.csv',index=False,encoding='utf-8-sig')

    type_dist=(df.span_type.value_counts().rename_axis('span_type').reset_index(name='n_candidates'))
    type_dist['percentage']=(type_dist.n_candidates/len(df)*100).round(2)
    type_dist.to_csv(out_dir/'tables'/'span_type_distribution.csv',index=False,encoding='utf-8-sig')
    priority_dist=df.review_priority.value_counts().reindex(['HIGH','MEDIUM','STANDARD'],fill_value=0).rename_axis('review_priority').reset_index(name='n_candidates')
    priority_dist['percentage']=(priority_dist.n_candidates/len(df)*100).round(2)
    priority_dist.to_csv(out_dir/'tables'/'review_priority_distribution.csv',index=False,encoding='utf-8-sig')
    flags_rows=[]
    for name in FLAG_NAMES:
        k=int(flags.str.contains(name,regex=False).sum())
        flags_rows.append({'flag':name,'n_candidates':k,'percentage':round(k/len(df)*100,2)})
    fd=pd.DataFrame(flags_rows).sort_values('n_candidates',ascending=False)
    fd.to_csv(out_dir/'tables'/'quality_flags_distribution.csv',index=False,encoding='utf-8-sig')

    dedup=df.loc[duplicated].sort_values(['seed_id','cs_query','candidate_id'])
    dedup.to_csv(out_dir/'tables'/'duplicate_cs_query_cases.csv',index=False,encoding='utf-8-sig')
    seed_count=df.groupby('seed_id').size().value_counts().sort_index().rename_axis('candidates_per_seed').reset_index(name='n_seeds')
    seed_count.to_csv(out_dir/'tables'/'candidates_per_seed.csv',index=False,encoding='utf-8-sig')

    # Balanced reproducible *inspection* sample (never an accepted gold set).
    sampled=[]; seen=set()
    for typ, n in [('function_word',16),('named_entity',16),('verb_phrase',14),('noun_phrase',18),('content_word',16)]:
        ss=df.loc[df.span_type.eq(typ)].sample(frac=1,random_state=2026)
        for _,r in ss.iterrows():
            key=(r.seed_id,r.cs_query)
            if key not in seen:
                sampled.append(r);seen.add(key)
                if sum(x.span_type==typ for x in sampled)>=n:break
    sample=pd.DataFrame(sampled)
    sample_cols=['candidate_id','seed_id','original_query','parallel_query_de','source_span_en','target_span_de','cs_query','span_type','alignment_method','source_coverage','target_gap_tokens','boundary_cross_links','alignment_quality_flags','review_priority','review_reasons']
    sample=sample[sample_cols].copy()
    for c in ['alignment_validity','meaning_preserved','naturalness_1to3','information_need_preserved','reviewer_notes']:
        sample[c]=''
    sample.to_csv(out_dir/'data'/'manual_review_sample.csv',index=False,encoding='utf-8-sig')

    plt.figure(figsize=(8,4.3))
    plt.bar(type_dist.span_type,type_dist.n_candidates)
    plt.xticks(rotation=22,ha='right')
    plt.title('Generated candidates by linguistic span type')
    plt.ylabel('Number of candidates')
    plt.tight_layout()
    plt.savefig(out_dir/'figures'/'fig_01_span_types.png',dpi=170)
    plt.close()
    plt.figure(figsize=(7,4.0))
    plt.bar(priority_dist.review_priority,priority_dist.n_candidates)
    plt.title('Heuristic manual-review priorities')
    plt.ylabel('Number of candidates')
    plt.tight_layout()
    plt.savefig(out_dir/'figures'/'fig_02_review_priority.png',dpi=170)
    plt.close()
    plt.figure(figsize=(8,4.8))
    plt.barh(fd.flag.iloc[::-1],fd.n_candidates.iloc[::-1])
    plt.title('Overlapping automatic alignment flags')
    plt.xlabel('Number of candidates')
    plt.tight_layout()
    plt.savefig(out_dir/'figures'/'fig_03_alignment_flags.png',dpi=170)
    plt.close()

    result={
        'source_zip_sha256':digest,
        'technical_checks':checks,
        'technical_status':'PASS' if all(checks.values()) else 'FAIL',
        'scope':'generated candidates only, no semantic or human review',
        'n_seeds':int(df.seed_id.nunique()),
        'n_candidates':int(len(df)),
        'unique_seed_cs_queries':int(df.drop_duplicates(['seed_id','cs_query']).shape[0]),
        'duplicate_extra_rows':int(df.duplicated(['seed_id','cs_query']).sum()),
        'duplicate_group_rows':int(duplicated.sum()),
        'n_single_word_sources':int((df.source_n_words==1).sum()),
        'n_alignment_source_coverage_below_one':int((df.source_coverage<1).sum()),
        'n_target_gap_positive':int((df.target_gap_tokens>0).sum()),
        'n_cross_boundary_positive':int((df.boundary_cross_links>0).sum()),
        'n_function_word_candidates':int((df.span_type=='function_word').sum()),
        'n_named_entity_candidates':int((df.span_type=='named_entity').sum()),
        'review_priorities':dict(zip(priority_dist.review_priority,priority_dist.n_candidates.astype(int))),
        'do_not_interpret_review_priority_as_correctness':True,
        'gold_dataset':False,
        'config':config
    }
    (out_dir/'metadata'/'candidate_audit_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    report=f'''# Candidate Quality Audit — Bước 1.3 (đánh giá kỹ thuật sơ bộ)\n\n## Kết quả\n\nĐã xử lý **{result['n_seeds']:,}** cặp Anh–Đức và thu **{result['n_candidates']:,}** ứng viên chuyển mã. **{result['technical_status']}** cho các phép kiểm tra về định danh, ký tự nguồn/đích, phép thay thế, số lượng từng seed và trạng thái chưa kiểm định. Chưa có nhãn chất lượng con người.\n\nTrên **{result['n_candidates']:,}** ứng viên, có **{result['n_single_word_sources']:,}** đoạn nguồn một từ ({result['n_single_word_sources']/len(df):.1%}), **{result['n_function_word_candidates']:,}** thuộc nhóm function word ({result['n_function_word_candidates']/len(df):.1%}), và **{result['n_named_entity_candidates']:,}** thuộc nhóm named entity. \n\nCác tín hiệu cần xem xét gồm: **{result['n_cross_boundary_positive']:,}** trường hợp căn chỉnh vượt biên cụm, **{result['n_target_gap_positive']:,}** trường hợp đích không liền mạch, **{result['n_alignment_source_coverage_below_one']:,}** trường hợp căn chỉnh nguồn chưa đầy đủ và **{result['duplicate_extra_rows']:,}** dòng dư do cùng một seed tạo trùng `cs_query` từ các span khác nhau. Số dòng duy nhất theo `(seed_id, cs_query)` còn **{result['unique_seed_cs_queries']:,}**. Các nhóm có thể chồng lấn, không cộng lại.\n\n## Các nhóm cần ưu tiên kiểm tra\n\n- **HIGH ({int(priority_dist.loc[priority_dist.review_priority=='HIGH','n_candidates'].iloc[0]):,} ứng viên):** function words, tên riêng, căn chỉnh qua ranh giới, căn chỉnh thiếu/không liên tục, fallback hoặc truy vấn trùng. Đây là mức ưu tiên kiểm tra, **không phải nhãn sai**.\n- **MEDIUM ({int(priority_dist.loc[priority_dist.review_priority=='MEDIUM','n_candidates'].iloc[0]):,} ứng viên):** cụm nhiều từ/động từ, không có tín hiệu HIGH.\n- **STANDARD ({int(priority_dist.loc[priority_dist.review_priority=='STANDARD','n_candidates'].iloc[0]):,} ứng viên):** không có các dấu hiệu trên; vẫn cần kiểm định trước khi đưa vào gold.\n\nQuan sát định tính minh họa: `what ist xanthan` là một lần thay từ chức năng có thể thiếu tự nhiên; `destin beach → Zielstrand` có nguy cơ dịch sai địa danh. Những trường hợp này **không được tự động gán ACCEPT/REJECT**.\n\n## Kết luận và giới hạn\n\nBước 1.2 **đạt yêu cầu sinh ứng viên ở mức kỹ thuật**. Bước 1.3 đã có bảng phân phối, thống kê lỗi tiềm năng và 80 ví dụ phân tầng để rà soát. Tính đúng nghĩa, tự nhiên và bảo toàn nhu cầu thông tin **chưa được xác minh**, vì vậy toàn bộ ứng viên vẫn thuộc nhóm `UNREVIEWED`. Không tính số HIGH là tỷ lệ lỗi thực.\n\n## Chuẩn bị bước 1.4\n\nDùng `candidate_quality_audit.csv` để chọn khoảng 400–600 ứng viên đa dạng theo span type, độ dài, vị trí và mức ưu tiên. Không chỉ chọn các trường hợp dễ; giữ lại cả một phần trường hợp có độ bất định để kiểm thử guideline. Chống trùng `(seed_id, cs_query)` trong annotation batch. Nhóm 3 người và AI sẽ gán nhãn ở bước kế tiếp; sau đó mới tạo dataset chính thức.\n'''
    (out_dir/'reports'/'candidate_quality_audit.md').write_text(report,encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['technical_status','n_seeds','n_candidates','duplicate_extra_rows','review_priorities']},indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--input-zip',required=True)
    ap.add_argument('--output-dir',required=True)
    args=ap.parse_args()
    run(args.input_zip,args.output_dir)
