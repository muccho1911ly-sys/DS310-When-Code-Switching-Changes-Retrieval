from pathlib import Path
import csv, json, hashlib, zipfile
ROOT=Path(__file__).resolve().parents[2]
assert (ROOT/'01_Data/RQ1/rq1_results_with_contextual_subwords.csv').exists()
assert (ROOT/'01_Data/RQ2/maxsim_trace.csv').exists()
def count_rows(p):
 with p.open(newline='',encoding='utf-8') as f:return sum(1 for _ in csv.reader(f))-1
assert count_rows(ROOT/'01_Data/RQ1/rq1_results_with_contextual_subwords.csv')==6246
assert count_rows(ROOT/'01_Data/RQ2/maxsim_trace.csv')==4608
assert count_rows(ROOT/'01_Data/RQ2/rq2_trace_fixed_document_margins_36.csv')==36
assert count_rows(ROOT/'01_Data/RQ2/rq2_scoring_vector_index_deltas_2304.csv')==2304
assert count_rows(ROOT/'01_Data/RQ2/rq2_trace_score_reproduction_144.csv')==144
completion=json.loads((ROOT/'04_Code_and_Configs/audit/GPU_COMPLETION.json').read_text())
assert completion['status'].startswith('PASS_SCORE_REPRODUCTION')
with zipfile.ZipFile(ROOT/'05_Original_Evidence/Stage3_Paired_Rankings_And_Data.zip') as z:
 assert 'stage3/paired_retrieval.csv' in z.namelist()
print('PASS: all consolidated line-count and source-presence checks')
