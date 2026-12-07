from pathlib import Path
import pandas as pd,numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[2]/'analysis/RQ2';T=root/'tables';F=root/'figures';F.mkdir(parents=True,exist_ok=True)
c=pd.read_csv(T/'rq2_case_selection.csv');m=pd.read_csv(T/'score_margin_changes.csv')
fig,axs=plt.subplots(1,3,figsize=(13,4.5),sharey=True)
for ax,model in zip(axs,['jina','colbertx','colbertv2']):
 d=c[c.model==model]
 for cat,off in [('decrease',-.15),('increase',0),('unchanged',.15)]:
  a=d[d.effect_category==cat];ax.scatter(np.arange(len(a))+.5+off,a.gap_delta_proxy,s=50,label=cat)
 ax.set_xticks([.5,1.5,2.5,3.5],['Case 1','Case 2','Case 3','Case 4']);ax.set_title(model);ax.axhline(0,lw=.8);ax.legend(loc='lower right',fontsize=8)
axs[0].set_ylabel('Δ fixed-document score margin (proxy)');fig.suptitle('Selected RQ2 cases on B — no adjudicated hard negatives');fig.tight_layout();fig.savefig(F/'RQ2_Fig01_Selected_Fixed_Doc_Margin_Proxy.png',dpi=180);fig.savefig(F/'RQ2_Fig01_Selected_Fixed_Doc_Margin_Proxy.svg');plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(13,4.5),sharey=True)
for ax,model in zip(axs,['jina','colbertx','colbertv2']):
 d=m[(m.model==model)&(m.corpus=='B')&m.gap_is_fully_observed]
 for cat in ['decrease','increase','unchanged']:
  z=d[d.effect_category==cat];ax.scatter(z.fixed_doc_gap_original,z.fixed_doc_gap_cs,label=cat,alpha=.8)
 ax.axline((0,0),slope=1,ls='--',lw=.8);ax.set_xlabel('Original fixed-document gap');ax.set_title(model);ax.legend(fontsize=8)
axs[0].set_ylabel('Code-switched fixed-document gap');fig.suptitle('MaxSim score margin sensitivity: frozen positive vs unjudged competitor');fig.tight_layout();fig.savefig(F/'RQ2_Fig02_Score_Margin_Original_vs_CS.png',dpi=180);fig.savefig(F/'RQ2_Fig02_Score_Margin_Original_vs_CS.svg');plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(13,4.4),sharey=True)
for ax,model in zip(axs,['jina','colbertx','colbertv2']):
 a=c[c.model==model]
 for cat in ['decrease','increase','unchanged']:
  z=a[a.effect_category==cat];ax.scatter(z.delta_ndcg10,z.gap_delta_proxy,label=cat,s=40)
 ax.axvline(0,lw=.8);ax.axhline(0,lw=.8);ax.set_title(model);ax.set_xlabel('ΔnDCG@10 (inherited sparse qrels)')
axs[0].set_ylabel('Δfixed-document margin (proxy)');axs[2].legend(fontsize=8);fig.suptitle('Illustrative case-study association, not population inference');fig.tight_layout();fig.savefig(F/'RQ2_Fig03_Rank_vs_Gap_Cases.png',dpi=180);fig.savefig(F/'RQ2_Fig03_Rank_vs_Gap_Cases.svg');plt.close(fig)
# Produce detailed illustrative case list, user-readable, no false hard-negative semantics
sel=['RQ2_003','RQ2_007','RQ2_009','RQ2_014','RQ2_017','RQ2_021','RQ2_027','RQ2_033']
rows=[]
for _,r in c[c.case_id.isin(sel)].iterrows():
 rows.append({'case_id':r.case_id,'model':r.model,'seed_id':r.seed_id,'effect_category':r.effect_category,'original_query':r.original_query,'cs_query':r.cs_query,'span_type':r.span_type,'ΔnDCG_B':r.delta_ndcg10,'Δmargin_B_proxy':r.gap_delta_proxy,'d_plus_provenance':'inherited unverified','d_competitor_provenance':'unjudged'})
pd.DataFrame(rows).to_csv(T/'rq2_illustrative_case_studies.csv',index=False)
print('RQ2 FIGURES DONE')
