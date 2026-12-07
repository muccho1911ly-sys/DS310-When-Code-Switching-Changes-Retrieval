#!/usr/bin/env python3
"""Rebuild compact table-by-column inventory from derived CSV outputs."""
import csv
from pathlib import Path
root=Path(__file__).resolve().parent.parent
folder=root/'01_tables';records=[]
for p in sorted(folder.glob('*.csv')):
 if p.name=='g3_data_dictionary.csv':continue
 with p.open(encoding='utf-8-sig',newline='') as f:
  reader=csv.reader(f);head=next(reader);n=sum(1 for _ in reader)
 for col in head:
  records.append({'file':p.name,'row_count':n,'column':col,
                  'provenance':'DERIVED_FROM_ACTUAL_PHASE2_PHASE3_RESULTS',
                  'data_semantics':'DESCRIPTIVE_OR_INFERENTIAL_POSTHOC',
                  'relevance_verified':'NO'})
with (folder/'g3_data_dictionary.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
print(len(records),'field entries')
