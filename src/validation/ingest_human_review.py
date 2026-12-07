#!/usr/bin/env python3
"""Gate human relevance review, preserve 0/1/2/U and emit separate adjudicated version.
No label ever generated from retrieval scores. Usage:
 python 04_code/ingest_human_review.py 05_review/g3_relevance_review_blind_80.csv
"""
import csv,sys,collections,json
from pathlib import Path
root=Path(__file__).resolve().parent.parent
src=Path(sys.argv[1]) if len(sys.argv)>1 else root/'05_review/g3_relevance_review_blind_80.csv'
with src.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
assert rows,'empty review file';judged=[];bad=[];disagree=[]
for row in rows:
 rid=row['review_id'];vs=[row.get(f'{rater}_relevance_{q}','').strip().upper() for rater in ('rater1','rater2') for q in ('original','cs')]
 if any(v not in ('','0','1','2','U') for v in vs):bad.append((rid,'invalid rater value'))
 for q in ('original','cs'):
  a=row.get('rater1_relevance_'+q,'').strip().upper();b=row.get('rater2_relevance_'+q,'').strip().upper()
  if a and b and a!=b:disagree.append((rid,q))
  adjud=row.get('adjudicated_relevance_'+q,'').strip().upper()
  if adjud and adjud not in ('0','1','2','U'):bad.append((rid,'invalid adjudication'))
  if adjud in ('0','1','2'):
   judged.append({'review_id':rid,'seed_id':row['seed_id'],'doc_id':row['doc_id'],'query_variant':q,
                  'adjudicated_relevance':adjud,'review_provenance':'HUMAN_ADJUDICATION','source_review_file':src.name})
assert not bad,bad
out=root/'05_review/adjudicated_judgments_only.csv'
with out.open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['review_id','seed_id','doc_id','query_variant','adjudicated_relevance','review_provenance','source_review_file']);w.writeheader();w.writerows(judged)
audit={'review_rows':len(rows),'two_rater_disagreements':len(disagree),'adjudicated_query_document_variant_rows':len(judged),
       'complete_rows':sum(all(row.get('adjudicated_relevance_'+q,'').strip().upper() in ('0','1','2','U') for q in ('original','cs')) for row in rows),
       'warning':'The 80 candidate pool is purposefully selected, not representative. These partial judgments do not create complete qrels or globally valid nDCG.'}
(root/'05_review/review_ingestion_audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(audit,ensure_ascii=False,indent=2))
