"""Post-hoc, seed-restricted QREL stress tests using individually proposed AI labels.
Never create human gold or infer 0 for unjudged docs. AI grades are *not* truth.
"""
import argparse,csv,json,math,collections,hashlib
from pathlib import Path
import numpy as np
from pipeline_core import read_csv,write_csv,write_json


def ndcg(rank,rel):
 vals=[1 if d in rel else 0 for d in rank[:10]]
 dcg=sum(g/math.log2(i+2) for i,g in enumerate(vals))
 ideal=sum(1/math.log2(i+2) for i in range(min(10,len(rel))))
 return dcg/ideal if ideal else float('nan')
def rr(rank,rel):
 return next((1/i for i,d in enumerate(rank[:10],1) if d in rel),0.)
def metrics(rank,rel):
 return {'ndcg10':ndcg(rank,rel),'mrr10':rr(rank,rel),'hit10':int(any(d in rel for d in rank[:10]))}

def do(root,out):
 root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
 raw=read_csv(root/'reviews/g3_relevance_80_AI_semantic_labels.csv')+read_csv(root/'reviews/rq2_relevance_72_AI_semantic_labels.csv')
 reviews={};conflicts=[]
 for r in raw:
  key=(r['seed_id'],str(r['doc_id']))
  a,b=r['ai_relevance_original'].strip(),r['ai_relevance_cs'].strip()
  data={'seed_id':key[0],'doc_id':key[1],'ai_grade_original':a,'ai_grade_cs':b,'ai_same_information_need':r['ai_same_information_need'],
        'annotation_source':'single_ai_semantic_review','human_verified':False}
  if key in reviews:
   p=reviews[key]
   if (p['ai_grade_original'],p['ai_grade_cs'])!=(a,b):
    conflicts.append({'seed_id':key[0],'doc_id':key[1],'issue':'Conflicting AI labels across candidate review files'})
    reviews.pop(key)
   continue
  reviews[key]=data
 selected_seeds={s for s,d in reviews}
 inherited=collections.defaultdict(set)
 for r in read_csv(root/'prepared/qrels_inherited_positive.csv'):
  inherited[r['seed_id']].add(str(r['pid']))
 # Create scenario qrel maps only for seeds touched by the 152 targeted labels.
 scen={}
 statuses=[]
 for seed in sorted(selected_seeds):
  orig=inherited[seed]
  seeddocs=[r for (s,d),r in reviews.items() if s==seed]
  compatible=[r for r in seeddocs if r['ai_same_information_need']=='yes' and r['ai_grade_original']==r['ai_grade_cs'] and r['ai_grade_original'] in ('0','1','2')]
  for r in seeddocs:
   statuses.append({**r,'usable_for_scenario':int(r in compatible),
       'inherited_positive':int(r['doc_id'] in orig),
       'review_status':'AI_PROPOSAL_ONLY; targeted not representative'})
  for variant in ('inherited','add_ai_grade2','add_ai_grade1or2','ai_override_grade2','ai_override_grade1or2'):
   rel=set(orig)
   for r in compatible:
    d=r['doc_id'];grade=int(r['ai_grade_original'])
    if variant.startswith('ai_override'):
     rel.discard(d)
    if (variant=='add_ai_grade2' or variant=='ai_override_grade2') and grade==2:rel.add(d)
    if (variant=='add_ai_grade1or2' or variant=='ai_override_grade1or2') and grade>=1:rel.add(d)
   scen[(seed,variant)]=rel
 write_csv(out/'ai_review_judgments_unique.csv',list(statuses[0]),statuses)
 write_csv(out/'review_conflicts.csv',['seed_id','doc_id','issue'],conflicts)
 # Reading Top-10 of only selected seeds (no need to materialize 1.25M rows in RAM).
 grouped=collections.defaultdict(dict)
 f=root/'reference/paired_retrieval.csv'
 with f.open(encoding='utf-8-sig',newline='') as stream:
  for r in csv.DictReader(stream):
   if r['seed_id'] not in selected_seeds or int(r['rank'])>10:continue
   key=(r['corpus'],r['model'],r['seed_id'],r['query_variant'])
   grouped[key][int(r['rank'])]=str(r['doc_id'])
 for corpus in ('A','B'):
  for model in ('jina','colbertv2','colbertx'):
   for seed in selected_seeds:
    for v in ('original','cs'):
     key=(corpus,model,seed,v)
     if len(grouped[key])!=10 or set(grouped[key])!=set(range(1,11)):
      raise AssertionError(f'Incomplete Top10 reference {key} {len(grouped[key])}')
 detail=[]
 for c in ('A','B'):
  for m in ('jina','colbertv2','colbertx'):
   for s in sorted(selected_seeds):
    q0=[grouped[(c,m,s,'original')][i] for i in range(1,11)]
    q1=[grouped[(c,m,s,'cs')][i] for i in range(1,11)]
    for sc in ('inherited','add_ai_grade2','add_ai_grade1or2','ai_override_grade2','ai_override_grade1or2'):
     rel=scen[(s,sc)];v0=metrics(q0,rel);v1=metrics(q1,rel)
     detail.append({'corpus':c,'model':m,'seed_id':s,'scenario':sc,'n_positive_qrels':len(rel),
       'original_ndcg10':v0['ndcg10'],'cs_ndcg10':v1['ndcg10'],'delta_ndcg10':v1['ndcg10']-v0['ndcg10'],
       'delta_mrr10':v1['mrr10']-v0['mrr10'],'delta_hit10':v1['hit10']-v0['hit10'],
       'provenance':'targeted_single_AI_posthoc_sensitivity_NOT_GOLD',
       'relevance_unjudged_policy':'unreviewed not a verified negative'})
 write_csv(out/'reviewed_seed_qrel_scenarios.csv',list(detail[0]),detail)
 stat=[]
 by=collections.defaultdict(list)
 for r in detail:
  if math.isfinite(r['delta_ndcg10']):by[(r['corpus'],r['model'],r['scenario'])].append(r)
 for (c,m,sc),rows in sorted(by.items()):
  stat.append({'corpus':c,'model':m,'scenario':sc,'n_seed_with_metrics':len(rows),
   'mean_delta_ndcg10':float(np.mean([r['delta_ndcg10'] for r in rows])),
   'mean_delta_mrr10':float(np.mean([r['delta_mrr10'] for r in rows])),
   'mean_delta_hit10':float(np.mean([r['delta_hit10'] for r in rows])),
   'scope':'ONLY TARGETED REVIEWED SEEDS; nonrandom; AI_ANNOTATED_NOT_GOLD'})
 write_csv(out/'qrel_sensitivity_targeted_summary.csv',list(stat[0]),stat)
 write_json(out/'qrel_review_audit.json',{'raw_AI_review_rows':len(raw),'distinct_reviewed_seed_doc_pairs':len(reviews),
  'distinct_reviewed_seeds':len(selected_seeds),'duplicate_conflicts':len(conflicts),'models':3,'corpora':2,
  'status':'AI_PROPOSAL_NOT_HUMAN_ADJUDICATION','limitations':['Not a representative sample.','No full-corpus qrel completion.',
  'U judgments never transformed to zero.','Scenarios apply the same reviewed judgment to q and qprime only if identical AI grades and same-information-need=yes.',
  'Baseline inherited qrels remain unchanged.','These are sensitivity diagnostics, not unbiased corrected metrics.']})
 print('QREL AI stress test completed:',len(reviews),'unique seed-doc pairs; ',len(detail),'seed-setting-scenario rows')
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--root',required=True);a.add_argument('--out',required=True);v=a.parse_args();do(v.root,v.out)
