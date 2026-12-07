from pathlib import Path
import csv,zipfile,io,json,collections
P=Path('/mnt/data/G3_AI_Review_Deliverable')
def rd(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def wr(p,rows):
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
a=rd(P/'g3_relevance_80_AI_semantic_labels.csv');b=rd(P/'rq2_relevance_72_AI_semantic_labels.csv')
with zipfile.ZipFile('/mnt/data/Stage3_Paired_Rankings_And_Data.zip') as z:
 with z.open('prepared/qrels_inherited_positive.csv') as f:
  qrels={(r['seed_id'],r['pid']) for r in csv.DictReader(io.TextIOWrapper(f,encoding='utf-8-sig')) if float(r['relevance'])>0}
combined=[]
for group,arr in [('G3_relevance_pilot',a),('RQ2_targeted',b)]:
 for x in arr:
  out=dict(review_group=group,review_id=x['review_id'],seed_id=x['seed_id'],pair_id=x['pair_id'],doc_id=x['doc_id'],
   ai_relevance=x['ai_relevance_original'],ai_same_information_need=x['ai_same_information_need'],
   inherited_positive=int((x['seed_id'],x['doc_id']) in qrels),ai_rationale_vi=x['ai_rationale_vi'],
   annotation_source='single_ai_semantic_review',human_consensus='not_available')
  combined.append(out)
wr(P/'all_152_AI_relevance_review_summary.csv',combined)
conflict=[x for x in combined if x['inherited_positive'] and x['ai_relevance'] in ('0','U')]
wr(P/'inherited_positive_AI_conflict_review.csv',conflict if conflict else [dict(**combined[0],note='No flags')])
ambig=[x for x in combined if x['ai_relevance'] in ('U','1')]
wr(P/'ambiguous_or_partial_to_recheck.csv',ambig)
c=collections.Counter((x['review_group'],x['ai_relevance']) for x in combined)
extra={'total_reviewed':len(combined),'distinct_seed_doc':len(set((x['seed_id'],x['doc_id']) for x in combined)),
 'by_group_label':{'|'.join(k):v for k,v in c.items()},'known_inherited_positive':sum(x['inherited_positive'] for x in combined),
 'ai_inherited_conflicts':len(conflict),'conflicting_review_ids':[x['review_id'] for x in conflict],
 'uncertain_or_partial_review_rows':len(ambig),
 'limitations':'single AI semantically judged each pair; no independent human consensus; no automatic relabeling of inherited qrels; no evaluation of unjudged as negative; small selected sample not representative'}
(P/'annotation_audit.json').write_text(json.dumps(extra,indent=2,ensure_ascii=False),encoding='utf8')
print(json.dumps(extra,indent=2,ensure_ascii=False))
