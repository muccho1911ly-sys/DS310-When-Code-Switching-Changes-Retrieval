#!/usr/bin/env python3
"""Verify that lexical token attribution is supported; DOES NOT infer mapping by vector index.
Needed fields are created by a future model-native alignment export. Until then FAIL closed.
"""
from pathlib import Path
import csv, sys, json, collections
p=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent.parent/'00_inputs/maxsim_trace.csv'
with p.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
by=collections.defaultdict(list)
for r in rows:
 by[(r['case_id'],r['query_variant'],r['document_role'])].append(r)
result=[]
for key,grp in sorted(by.items()):
  verified=sum(bool((r.get('query_token_text_IF_VERIFIED') or '').strip()) and (r.get('original_vs_cs_span_mapping_status') or '').startswith('VERIFIED') for r in grp)
  result.append({'case_id':key[0],'variant':key[1],'role':key[2],'total_vectors':len(grp),'verified_mapping_vectors':verified,'gate':'PASS' if verified==len(grp) else 'FAIL'})
out=Path(__file__).resolve().parent.parent/'05_review/token_alignment_verification_gate.csv'
with out.open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
passed=sum(x['gate']=='PASS' for x in result)
print(f'Verified {passed}/{len(result)} trace groups. No automatic promotion of tentative token offsets.')
