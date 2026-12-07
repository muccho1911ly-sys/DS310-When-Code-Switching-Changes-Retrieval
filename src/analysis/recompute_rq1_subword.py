#!/usr/bin/env python3
"""Complete RQ1 fragmentation associations after actual tokenizer pass. Descriptive/exploratory only."""
import argparse
from pathlib import Path
import numpy as np,pandas as pd
import statsmodels.formula.api as smf

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--rq1',type=Path,required=True);ap.add_argument('--subword-dir',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
 x=pd.read_csv(a.rq1,dtype={'seed_id':str});data=[]
 for m in ['jina','colbertx','colbertv2']:
  f=a.subword_dir/f'subword_features_{m}.csv'
  if not f.is_file():raise FileNotFoundError(f)
  t=pd.read_csv(f,dtype={'seed_id':str});assert len(t)==1041 and t.seed_id.is_unique
  t=t[t.model==m];data.append(t)
 f=pd.concat(data,ignore_index=True)
 y=x.merge(f[['seed_id','model','en_subword_count','de_subword_count','subword_count_delta_de_minus_en','subword_fragmentation_en_per_word','subword_fragmentation_de_per_word','subword_fragmentation_ratio_de_over_en','en_tokenization_status','de_tokenization_status']],on=['seed_id','model'],validate='many_to_one')
 assert len(y)==6246
 good=y[y['en_tokenization_status'].eq('PASS_CONTEXTUAL_FAST_OFFSETS')&y['de_tokenization_status'].eq('PASS_CONTEXTUAL_FAST_OFFSETS')].copy()
 a.out.mkdir(parents=True,exist_ok=True)
 y.to_csv(a.out/'rq1_results_with_contextual_subwords.csv',index=False)
 agg=good.groupby(['corpus','model','data_split','subword_count_delta_de_minus_en']).agg(n=('seed_id','size'),mean_delta_ndcg10=('delta_ndcg10','mean'),mean_delta_rr10=('delta_rr10','mean')).reset_index()
 agg['sufficient_n_20']=agg.n>=20;agg.to_csv(a.out/'rq1_subword_group_statistics.csv',index=False)
 rows=[]
 for (c,m),z in good[good.data_split=='confirmation'].groupby(['corpus','model']):
  if len(z)<100:continue
  formula='delta_ndcg10 ~ C(span_type) + C(switch_position) + np.log1p(source_n_words) + query_n_words + source_rel_pos + subword_count_delta_de_minus_en'
  fit=smf.ols(formula,z).fit(cov_type='HC3')
  key='subword_count_delta_de_minus_en';ci=fit.conf_int().loc[key]
  rows.append(dict(corpus=c,model=m,n=len(z),subword_delta_coef=float(fit.params[key]),HC3_ci_low=float(ci[0]),HC3_ci_high=float(ci[1]),p_value_exploratory=float(fit.pvalues[key]),method='Exploratory adjusted OLS HC3; tokenizer offsets NOT equivalent to scoring vectors'))
 pd.DataFrame(rows).to_csv(a.out/'rq1_subword_adjusted_associations.csv',index=False)
 (a.out/'rq1_subword_readme.md').write_text('Subword counts were obtained by checkpoint-specific contextual fast tokenizer offsets; they are not automatically matched to ColBERT scoring vectors. All regression estimates are exploratory associations, conditional on inherited sparse qrels.\n',encoding='utf-8')
 print('PASS subword group rows',len(agg),'observations',len(good))

if __name__=='__main__':main()
