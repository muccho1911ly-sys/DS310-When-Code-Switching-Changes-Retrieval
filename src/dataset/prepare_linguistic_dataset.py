#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Organize and audit outputs of H03 run with --sample-seeds 0.

Run only after linguistic_feature_analysis.py succeeded. This script NEVER assigns gold labels,
never does language alignment, and never generates switched queries.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

MAIN = ['analyzed_queries.csv', 'token_annotations.csv', 'phrase_candidates.csv',
        'query_level_features.csv']
DIST = ['summary_overview.csv', 'pos_distribution.csv', 'pos_distribution_percentage.csv',
        'ner_distribution.csv', 'lexical_class_distribution.csv', 'phrase_type_distribution.csv',
        'phrase_type_percentage.csv', 'span_length_distribution.csv',
        'span_position_distribution.csv', 'query_length_summary.csv']
REVIEW = ['sample_linguistic_analysis.csv', 'manual_review_template.csv',
          'pair_length_comparison.csv']
AUDIT = ['h03_quality.json', 'environment.json', 'annotation_schema.csv']
REQUIRED_INPUT = {'query_id', 'seed_id', 'qid_source', 'lang', 'text'}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f'Thiếu output: {path}')
    return pd.read_csv(path, dtype={'query_id': 'string', 'seed_id': 'string', 'qid_source': 'string',
                                    'lang': 'string', 'phrase_id': 'string'}, low_memory=False)


def load_input(path: Path) -> pd.DataFrame:
    q = read_csv(path)
    missing = REQUIRED_INPUT.difference(q.columns)
    if missing:
        raise ValueError(f'queries.csv thiếu cột: {sorted(missing)}')
    for col in REQUIRED_INPUT:
        if q[col].isna().any() or q[col].astype(str).str.strip().eq('').any():
            raise ValueError(f'queries.csv có giá trị rỗng: {col}')
    if q['query_id'].duplicated().any():
        raise ValueError('queries.csv trùng query_id')
    if q.duplicated(['seed_id','lang']).any():
        raise ValueError('queries.csv trùng seed_id + lang')
    if set(q.lang.unique()) != {'en','de'}:
        raise ValueError(f'queries.csv chứa ngôn ngữ khác EN/DE hoặc thiếu ngôn ngữ: {q.lang.unique()}')
    byseed = q.groupby('seed_id', sort=False).lang.agg(lambda s: set(s))
    incomplete = [sid for sid, langs in byseed.items() if langs != {'en', 'de'}]
    if incomplete:
        raise ValueError(f'Có {len(incomplete)} seed thiếu EN hoặc DE; ví dụ {incomplete[:5]}')
    qids_per_seed = q.groupby('seed_id', sort=False).qid_source.nunique(dropna=False)
    if qids_per_seed.gt(1).any():
        raise ValueError('Một seed_id có qid_source không nhất quán EN/DE')
    return q


def audit(raw: Path, q: pd.DataFrame, expected_seeds: int | None, require_full: bool) -> tuple[dict, pd.DataFrame]:
    files = {name: read_csv(raw / name) for name in MAIN}
    selected = files['analyzed_queries.csv']
    tokens = files['token_annotations.csv']
    phrases = files['phrase_candidates.csv']
    qfeatures = files['query_level_features.csv']

    n_input = q.seed_id.nunique()
    n_selected = selected.seed_id.nunique()
    if expected_seeds is not None and n_selected != expected_seeds:
        raise AssertionError(f'Số seed đã phân tích {n_selected}, kỳ vọng {expected_seeds}')
    if selected.query_id.duplicated().any() or qfeatures.query_id.duplicated().any():
        raise AssertionError('Trùng query_id trong analyzed_queries hoặc query_level_features')
    if n_selected * 2 != len(selected) or len(qfeatures) != len(selected):
        raise AssertionError('Số dòng truy vấn/đặc trưng không khớp số cặp')
    if require_full and (n_selected != n_input or set(selected.query_id) != set(q.query_id)):
        raise AssertionError('H03 chưa phân tích toàn bộ queries.csv: kiểm tra --sample-seeds 0')
    if not set(selected.query_id).issubset(set(q.query_id)):
        raise AssertionError('query_id output không thuộc input')
    if len(tokens) == 0 or len(phrases) == 0:
        raise AssertionError('Thiếu token hoặc phrase candidates')
    if tokens.duplicated(['query_id','token_index']).any():
        raise AssertionError('Trùng token_index trong một query')
    if phrases['phrase_id'].isna().any() or phrases.phrase_id.duplicated().any():
        raise AssertionError('phrase_id bị thiếu hoặc trùng')
    if phrases.duplicated(['query_id','char_start','char_end']).any():
        raise AssertionError('Trùng span trong một query')
    selected_text = selected.set_index('query_id').text.to_dict()
    for frame, col in [(tokens,'text'),(phrases,'span_text')]:
        if not set(frame.query_id).issubset(set(selected_text)):
            raise AssertionError(f'{col}: query_id không thuộc analyzed_queries')
        if frame['char_start'].isna().any() or frame['char_end'].isna().any():
            raise AssertionError(f'{col}: thiếu offset')
        starts = frame['char_start'].astype(int)
        ends = frame['char_end'].astype(int)
        if (starts < 0).any() or (ends <= starts).any():
            raise AssertionError(f'{col}: offset không hợp lệ')
        failed = []
        for row in frame[['query_id', 'char_start', 'char_end', col]].itertuples(index=False, name=None):
            qid,a,b,span=row
            src = selected_text[qid]
            if int(b) > len(src) or src[int(a):int(b)] != span:
                failed.append((str(qid),int(a),int(b),str(span)))
                if len(failed)>=5:break
        if failed:
            raise AssertionError(f'{col}: offset không trùng văn bản nguồn; ví dụ: {failed}')
    if (phrases['n_words'].astype(int) < 1).any():
        raise AssertionError('Có phrase n_words < 1')
    if (~phrases['rel_pos'].astype(float).between(0,1)).any():
        raise AssertionError('Có phrase rel_pos ngoài [0,1]')

    # Feature table has ONE ROW per candidate span and is purely descriptive.
    featurecols = ['query_id','n_chars','n_word_tokens','n_content_tokens',
                   'n_function_tokens','n_entities','n_phrase_candidates']
    if any(col not in qfeatures.columns for col in featurecols):
        raise AssertionError('query_level_features.csv thiếu các trường số lượng')
    new = qfeatures[featurecols].rename(columns={
        'n_chars':'query_n_chars','n_word_tokens':'query_n_word_tokens',
        'n_content_tokens':'query_n_content_tokens',
        'n_function_tokens':'query_n_function_tokens',
        'n_entities':'query_n_entities','n_phrase_candidates':'query_n_phrase_candidates'})
    combined = phrases.merge(new, on='query_id', how='left', validate='many_to_one')
    if combined['query_n_word_tokens'].isna().any():
        raise AssertionError('Cụm từ không liên kết được query-level features')
    if int(combined.shape[0]) != int(phrases.shape[0]):
        raise AssertionError('Số cụm thay đổi sau khi ghép đặc trưng')
    zero_phrase = sorted(set(selected.query_id).difference(set(phrases.query_id)))
    zero_entity = sorted(set(selected.query_id).difference(set(phrases.loc[phrases.span_type=='named_entity','query_id'])))
    raw_info = json.loads((raw/'h03_quality.json').read_text(encoding='utf-8'))
    if raw_info.get('offset_check') != 'PASS':
        raise AssertionError('h03_quality.json không báo offset_check PASS')
    if int(raw_info.get('n_seeds', -1)) != n_selected:
        raise AssertionError('h03_quality.json không trùng số seed')
    if int(raw_info.get('sample_seeds_requested', -1)) != 0 and require_full:
        raise AssertionError('Không phải lượt --sample-seeds 0')
    if int(raw_info.get('alignment_seeds_requested', -1)) != 0 and require_full:
        raise AssertionError('Bước 1.1 phải tắt alignment (dành cho bước 1.2)')

    stats = {
        'stage':'Phase 2 / Stage 1 / Step 1.1',
        'status':'PASS',
        'scope':'linguistic_feature_extraction_only; not a code-switch dataset',
        'input_n_pairs':int(n_input), 'input_n_queries':int(len(q)),
        'analyzed_n_pairs':int(n_selected), 'analyzed_n_queries':int(len(selected)),
        'n_token_rows':int(len(tokens)), 'n_phrase_candidates':int(len(phrases)),
        'n_queries_without_phrase_candidate':int(len(zero_phrase)),
        'n_queries_without_named_entity_candidate':int(len(zero_entity)),
        'queries_without_phrase_examples':zero_phrase[:20],
        'unique_phrase_ids':int(phrases.phrase_id.nunique()),
        'languages':selected.lang.value_counts().to_dict(),
        'offset_checks':'PASS', 'id_checks':'PASS',
        'alignment_performed':False,
        'human_annotations_performed':False,
        'input_sha256':sha256(Path(args.queries)),
        'note':'POS/NER/phrases are automatically inferred, not gold labels. Translation alignment and semantic validity are not assessed in this stage.'
    }
    return stats,combined


def copy_if_present(raw: Path, target: Path, filenames: list[str]) -> None:
    for filename in filenames:
        s=raw/filename
        if not s.is_file(): raise FileNotFoundError(f'Output H03 chưa có: {s}')
        shutil.copy2(s,target/filename)


def main():
    global args
    parser=argparse.ArgumentParser(description='H03 full audit + clean deliverables')
    parser.add_argument('--queries',type=Path,required=True)
    parser.add_argument('--raw-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--expected-seeds',type=int,default=5283)
    parser.add_argument('--allow-sample',action='store_true',help='Only for local regression testing, NOT phase2 final')
    args=parser.parse_args()
    q=load_input(args.queries)
    stats,full_features=audit(args.raw_dir,q,args.expected_seeds,not args.allow_sample)
    out=args.output_dir
    if out.exists(): shutil.rmtree(out)
    folders={
        'main':out/'01_Main_Task',
        'distribution':out/'02_Distribution',
        'figures':out/'03_Figures',
        'review':out/'04_Review',
        'audit':out/'05_Audit',
        'code':out/'06_Source_Code',
    }
    for dest in folders.values():dest.mkdir(parents=True,exist_ok=True)
    copy_if_present(args.raw_dir,folders['main'],['analyzed_queries.csv','token_annotations.csv','query_level_features.csv'])
    shutil.copy2(args.raw_dir/'phrase_candidates.csv',folders['main']/'phrase_candidates_full.csv')
    full_features.to_csv(folders['main']/'linguistic_features_full.csv',index=False,encoding='utf-8-sig')
    copy_if_present(args.raw_dir,folders['distribution'],DIST)
    figfiles=sorted(args.raw_dir.glob('fig_*.png'))
    if len(figfiles) < 7:raise AssertionError('Thiếu figures H03 (kỳ vọng >=7)')
    for source in figfiles:shutil.copy2(source,folders['figures']/source.name)
    copy_if_present(args.raw_dir,folders['review'],REVIEW)
    copy_if_present(args.raw_dir,folders['audit'],AUDIT)
    if (args.raw_dir/'input_audit.json').is_file():
        shutil.copy2(args.raw_dir/'input_audit.json', folders['audit']/'input_audit.json')
    (folders['audit']/'dataset_audit.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False),encoding='utf-8')
    source_dir=Path(__file__).parent
    for code in ['linguistic_feature_analysis.py','prepare_linguistic_dataset.py']:
        path=source_dir/code
        if path.exists():shutil.copy2(path,folders['code']/code)
    manifest={
        'stage':'1.1', 'created_utc':datetime.now(timezone.utc).isoformat(),
        'files':sorted(str(p.relative_to(out)) for p in out.rglob('*') if p.is_file()),
        'audit':stats
    }
    (folders['audit']/'output_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    print('FULL DATA AUDIT PASS')
    print(json.dumps({k:v for k,v in stats.items() if k not in ('queries_without_phrase_examples','note','input_sha256')}, indent=2,ensure_ascii=False))
    print('Results folder:',out.resolve())

if __name__=='__main__':main()
