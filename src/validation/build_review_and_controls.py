#!/usr/bin/env python3
"""Build *unlabeled* adjudication / future control templates. Never assign relevance."""
import csv, random, re
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
IP=ROOT/'00_inputs';OUT=ROOT/'05_review';OUT.mkdir(exist_ok=True)
def read(file):
 with (IP/file).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(file, rows,fields=None):
 rows=list(rows); fields=fields or (list(rows[0]) if rows else [])
 with (OUT/file).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
review=read('review_blind_80.csv');write('g3_relevance_review_blind_80.csv',review)
cases=read('rq2_case_selection.csv');rq2=[];seen=set();audit=[]
for case in cases:
 for role,id_col,text_col in [('candidate','competitor_doc_id','candidate_text'),('positive','positive_doc_id','positive_text')]:
  key=(case['seed_id'],case[id_col]);audit.append({'case_id':case['case_id'],'seed_id':case['seed_id'],'doc_id':case[id_col],'role_hidden_from_rater':role,'model_hidden_from_rater':case['model']})
  if key in seen:continue
  seen.add(key)
  rq2.append({'review_id':f'RQ2REV_{len(rq2)+1:03}', 'seed_id':case['seed_id'],'pair_id':case['pair_id'],'original_query':case['original_query'],'cs_query':case['cs_query'], 'doc_id':case[id_col], 'doc_text':case[text_col],
    'rater1_relevance_original':'','rater1_relevance_cs':'','rater1_same_information_need':'','rater1_rationale':'',
    'rater2_relevance_original':'','rater2_relevance_cs':'','rater2_same_information_need':'','rater2_rationale':'',
    'adjudicated_relevance_original':'','adjudicated_relevance_cs':'','adjudicated_same_information_need':'','adjudication_notes':''})
seed=20261119;r=random.Random(seed);r.shuffle(rq2)
for i,row in enumerate(rq2):row['review_id']=f'RQ2REV_{i+1:03}'
write('g3_rq2_targeted_blind_relevance_review.csv',rq2);write('g3_rq2_review_audit_private.csv',audit)
# A same-language paraphrase control cannot be generated as verified by a static rule.
# A candidate text may be written in a separate column by a researcher/LLM, with meaning check mandatory.
rq1=read('rq1_with_subwords.csv');base={r['seed_id']:r for r in rq1 if r['corpus']=='A' and r['model']=='jina' and r['data_split'] in {'exploration','development'}}
by_type=defaultdict(list)
for r in base.values():by_type[r['span_type']].append(r)
selected=[]
for t,lst in sorted(by_type.items()):
 lst.sort(key=lambda x:x['seed_id'])
 selected.extend(lst[:min(20,len(lst))])
rows=[]
for i,r in enumerate(selected,1):
 rows.append({'control_id':f'CTRL_EN_{i:03}', 'seed_id':r['seed_id'],'pair_id':r['pair_id'],'span_type':r['span_type'],'original_en_query':r['original_query'],'existing_cs_query':r['cs_query'],
   'proposed_en_same_language_paraphrase':'','changed_en_span':'','meaning_preserved_reviewer1':'','meaning_preserved_reviewer2':'','adjudicated_meaning_preserved':'',
   'expected_control':'PARAPHRASE_SAME_INFORMATION_NEED','status':'UNCREATED_NO_RETRIEVAL_RUN'})
write('g3_english_paraphrase_control_design_100.csv',rows)
print('80-review existing; RQ2 targeted judgments',len(rq2),'rows; controlled same-language candidates pending',len(rows))
