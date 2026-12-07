"""Join manually authored AI relevance proposals to stored ranking. No classification occurs here."""
from pathlib import Path
from zipfile import ZipFile
import csv,io,collections
P=Path('/mnt/data/G3_AI_Review_Deliverable')
with (P/'all_152_AI_relevance_review_summary.csv').open(encoding='utf-8-sig',newline='') as f:reviews=list(csv.DictReader(f))
by_seed_doc=collections.defaultdict(list)
for r in reviews:by_seed_doc[(r['seed_id'],r['doc_id'])].append(r)
lookups={}
with ZipFile('/mnt/data/Stage3_Paired_Rankings_And_Data.zip') as z:
 with z.open('stage3/paired_retrieval.csv') as f:
  for r in csv.DictReader(io.TextIOWrapper(f,encoding='utf-8-sig')):
   k=(r['seed_id'],r['doc_id'])
   if k in by_seed_doc:
    lookups[(r['corpus'],r['model'],r['query_variant'],*k)] = (r['rank'],r['score'])
fields=['review_group','review_id','seed_id','doc_id','ai_relevance','inherited_positive','corpus','model','variant','rank_top100','score_at_rank','annotation_source']
rows=[]
for r in reviews:
 for corpus in ('A','B'):
  for model in ('jina','colbertx','colbertv2'):
   for variant in ('original','cs'):
    found=lookups.get((corpus,model,variant,r['seed_id'],r['doc_id']))
    rows.append({'review_group':r['review_group'],'review_id':r['review_id'],'seed_id':r['seed_id'],'doc_id':r['doc_id'],
       'ai_relevance':r['ai_relevance'],'inherited_positive':r['inherited_positive'],'corpus':corpus,'model':model,'variant':variant,
       'rank_top100':found[0] if found else '>100','score_at_rank':found[1] if found else '',
       'annotation_source':'single_ai_semantic_review'})
with (P/'ai_152_reviewed_doc_rank_lookup.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
print('reviewed pair rows',len(reviews),'rank lookup rows',len(rows),'found',sum(x['rank_top100']!='>100' for x in rows))
