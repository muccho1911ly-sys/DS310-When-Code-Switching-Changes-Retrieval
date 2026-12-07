"""Synthetic outputs exclusively for testing pipeline code, never paper data."""
import sys,json,csv,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
from pipeline_core import write_csv
from assemble_results import run,pack

def main():
 with tempfile.TemporaryDirectory() as tmp:
  t=Path(tmp);(t/'qrel').mkdir();(t/'gpu').mkdir()
  write_csv(t/'qrel/qrel_sensitivity_targeted_summary.csv',
   ['corpus','model','scenario','mean_delta_ndcg10'],[
    {'corpus':'B','model':'jina','scenario':'inherited','mean_delta_ndcg10':-.1},
    {'corpus':'B','model':'jina','scenario':'add_ai_grade2','mean_delta_ndcg10':-.05}])
  for m in ['jina']:
   out=t/'gpu'/('A_'+m);out.mkdir()
   rows=[{'corpus':'A','model':m,'seed_id':'s1','cs_minus_para_ndcg10':-.02}]
   write_csv(out/'A_jina_paraphrase_comparison.csv',list(rows[0]),rows)
   rr=[{'corpus':'A','model':m,'seed_id':'s1','top10_exact_order':1}]
   write_csv(out/'A_jina_repro_comparison.csv',list(rr[0]),rr)
   (out/'A_jina_audit.json').write_text(json.dumps({'n_approved_paraphrases':1,'repro_top10_exact_order_rate':1.0,'repro_max_abs_score_diff':0.0}))
  a=run(t,t/'analysis')
  assert a['four_workstreams']['A_jina']['status']=='COMPLETE_GPU_SETTING'
  assert (t/'figures/Fig02_CS_vs_EnglishParaphrase.png').exists()
  assert (t/'figures/Fig03_Reproducibility.png').exists()
  assert a['research_validation_complete'] is False
  pack(t,t/'test.zip')
 print('SYNTHETIC AGGREGATOR QA: PASS')
if __name__=='__main__':main()
