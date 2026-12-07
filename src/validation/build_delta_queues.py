from pathlib import Path
import csv
P=Path('/mnt/data/G3_AI_Review_Deliverable')
with (P/'all_152_AI_relevance_review_summary.csv').open(encoding='utf-8-sig',newline='') as f:rs=list(csv.DictReader(f))
for filename,rule in [
 ('ai_potential_missing_positives_47.csv',lambda r:r['inherited_positive']=='0' and r['ai_relevance']=='2'),
 ('ai_existing_positive_high_priority_7.csv',lambda r:r['inherited_positive']=='1' and r['ai_relevance'] in ('0','U')),
 ('ai_partial_relevance_35.csv',lambda r:r['ai_relevance']=='1'),
]:
 arr=[r for r in rs if rule(r)]
 with (P/filename).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rs[0].keys());w.writeheader();w.writerows(arr)
 print(filename,len(arr))
