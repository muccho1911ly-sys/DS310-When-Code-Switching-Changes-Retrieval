"""Aggregate four independent validation workstreams; never promote partial to PASS."""
import argparse,csv,json,zipfile,sys,math,hashlib,datetime
from pathlib import Path
import numpy as np
from pipeline_core import read_csv,write_csv,write_json,sha256

MODELS=('jina','colbertv2','colbertx');CORPORA=('A','B')

def run(root,out,make_zip=True):
 root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
 gpu=root/'gpu';cpu=root/'qrel'
 figdir=root/'figures';figdir.mkdir(parents=True,exist_ok=True)
 summary={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
  'status':'INCOMPLETE_RESEARCH_VALIDATION','source':'frozen Stage3 rankings and Stage5 actual embeddings',
  'AI_labels_not_human_adjudication':True,'four_workstreams':{}}
 s=summary['four_workstreams']
 s['qrels']={'status':'COMPLETE_AI_TARGETED_SENSITIVITY' if (cpu/'qrel_sensitivity_targeted_summary.csv').exists() else 'MISSING',
  'not_human_gold':True,'not_full_relevance_pool':True}
 qstats=read_csv(cpu/'qrel_sensitivity_targeted_summary.csv') if s['qrels']['status'].startswith('COMPLETE') else []
 params=[];checks=[]
 for c in CORPORA:
  for m in MODELS:
   tag=f'{c}_{m}'
   setting_dir=gpu/tag
   fn=setting_dir/(tag+'_paraphrase_comparison.csv')
   fp=setting_dir/(tag+'_repro_comparison.csv')
   audit=setting_dir/(tag+'_audit.json')
   if fn.exists() and fp.exists() and audit.exists():
    rows=read_csv(fn);ar=json.loads(audit.read_text()); rrs=read_csv(fp)
    params+=rows
    checks+=rrs
    s[tag]={'status':'COMPLETE_GPU_SETTING','n_paraphrase_seeds':len(rows),
      'n_repro_checks':len(rrs),'exact_top10_repro_rate':ar.get('repro_top10_exact_order_rate'),
      'repro_score_max_abs_diff':ar.get('repro_max_abs_score_diff'),
      'human_semantic_approval_required':False,
      'paraphrase_source':ar.get('control_review_source','AI-proposed')}
   else:s[tag]={'status':'NOT_RUN_GPU'}
 s['english_paraphrase']={'n_gpu_settings_complete':sum(s[f'{c}_{m}']['status']=='COMPLETE_GPU_SETTING' for c in CORPORA for m in MODELS),
  'expected_settings':6,'input_control_status':'single AI proposal; 4 unsure excluded; no human approval'}
 s['reproducibility']={'n_gpu_settings_complete':s['english_paraphrase']['n_gpu_settings_complete'],
  'status':'FRESH_PROCESS_SAME_IMPLEMENTATION_NOT_FULL_INDEPENDENT_REPRO',
  'note':'A new Kaggle GPU session plus checkpoint revision pin and a second independent implementation are needed for strict independent reproducibility.'}
 if params:
  write_csv(out/'paraphrase_effect_seed_level.csv',list(params[0]),params)
  groups={}
  for r in params:
   groups.setdefault((r['corpus'],r['model']),[]).append(r)
  psummary=[]
  for (c,m),rows in sorted(groups.items()):
   delta=np.array([float(r['cs_minus_para_ndcg10']) for r in rows]);
   rng=np.random.default_rng(20261120)
   boots=np.mean(delta[rng.integers(0,len(delta),(3000,len(delta)))],axis=1) if len(delta)>1 else np.array([float(delta.mean())]);
   psummary.append({'corpus':c,'model':m,'n':len(rows),'mean_CS_minus_EnglishPara_delta_nDCG10':float(delta.mean()),
    'ci95_low':float(np.quantile(boots,0.025)),'ci95_high':float(np.quantile(boots,0.975)),
    'control_provenance':'single_AI_semantic_proposal_NOT_human_controlled',
    'qrel_provenance':'inherited_sparse_positive_unverified'})
  write_csv(out/'paraphrase_effect_summary.csv',list(psummary[0]),psummary)
 else:psummary=[]
 if checks:write_csv(out/'reproducibility_all_settings.csv',list(checks[0]),checks)
 align=[]
 for m in MODELS:
  p=gpu/f'{m}_alignment_audit.csv'
  if p.exists():align+=read_csv(p)
 s['maxsim_alignment']={'models_with_native_token_capture':sum((gpu/f'{m}_alignment_audit.csv').exists() and len(read_csv(gpu/f'{m}_alignment_audit.csv'))==12 for m in MODELS),
  'case_audit_rows':len(align),'fully_verified_token_vector_cases':0,
  'status':'NATIVE_ID_DIAGNOSTICS_CANDIDATE_ONLY; no automatic lexical-vector verification'}
 if align:write_csv(out/'maxsim_alignment_all_models.csv',list(align[0]),align)
 # Create truthful diagnostic figures from actual rows only.
 try:
  import matplotlib.pyplot as plt
  if qstats:
   subset=[r for r in qstats if r['corpus']=='B' and r['scenario'] in ('inherited','add_ai_grade2','ai_override_grade2')]
   labels=[f"{r['model']}\n{r['scenario']}" for r in subset];v=[float(r['mean_delta_ndcg10']) for r in subset]
   fig,ax=plt.subplots(figsize=(12,5));ax.bar(range(len(v)),v);ax.axhline(0,linewidth=.8);ax.set_xticks(range(len(v)));ax.set_xticklabels(labels,rotation=65,ha='right',fontsize=7)
   ax.set_ylabel('Mean delta nDCG@10');ax.set_title('Targeted AI qrel sensitivity – Benchmark B (NOT gold)');fig.tight_layout();fig.savefig(figdir/'Fig01_AI_Qrel_Sensitivity.png',dpi=180);fig.savefig(figdir/'Fig01_AI_Qrel_Sensitivity.svg');plt.close(fig)
  if psummary:
   labels=[r['corpus']+' '+r['model'] for r in psummary];v=[r['mean_CS_minus_EnglishPara_delta_nDCG10'] for r in psummary]
   fig1,ax=plt.subplots(figsize=(9,4));ax.bar(labels,v);ax.axhline(0,linewidth=.8);ax.set_ylabel('Mean CS minus English paraphrase ΔnDCG@10');ax.set_title('AI-proposed English paraphrase control – exploratory');ax.tick_params(axis='x',rotation=30)
   fig1.tight_layout();fig1.savefig(figdir/'Fig02_CS_vs_EnglishParaphrase.png',dpi=180);fig1.savefig(figdir/'Fig02_CS_vs_EnglishParaphrase.svg');plt.close(fig1)
  if checks:
   by={}
   for r in checks:
    by.setdefault((r['corpus'],r['model']),[]).append(int(r['top10_exact_order']))
   labels=[c+' '+m for c,m in sorted(by)];v=[np.mean(by[k]) for k in sorted(by)]
   fig2,ax=plt.subplots(figsize=(9,4));ax.bar(labels,v);ax.set_ylim(0,1.05);ax.set_ylabel('Top-10 exact order match rate');ax.set_title('Fresh-process Stage3 ranking reproduction (same implementation)');ax.tick_params(axis='x',rotation=30)
   fig2.tight_layout();fig2.savefig(figdir/'Fig03_Reproducibility.png',dpi=180);fig2.savefig(figdir/'Fig03_Reproducibility.svg');plt.close(fig2)
  if align:
   nmatch=sum(r['original_q_capture_status']=='ONE_NATIVE_CAPTURE_COUNT_MATCH' and r['cs_q_capture_status']=='ONE_NATIVE_CAPTURE_COUNT_MATCH' for r in align)
   fig3,ax=plt.subplots(figsize=(6,4));ax.bar(['Native ID count match','Not count matched'],[nmatch,len(align)-nmatch]);ax.set_ylabel('Case count');ax.set_title('Native token-ID diagnostics (NOT lexical proof)');fig3.tight_layout();fig3.savefig(figdir/'Fig04_TokenMapping_QA.png',dpi=180);fig3.savefig(figdir/'Fig04_TokenMapping_QA.svg');plt.close(fig3)
 except Exception as exc:
  summary['figure_error']=f'{type(exc).__name__}: {exc}'
 # Do not mark completed solely because six CUDA jobs ran; gold and token vector proof remain unavailable.
 full_gpu=(s['english_paraphrase']['n_gpu_settings_complete']==6 and s['maxsim_alignment']['models_with_native_token_capture']==3)
 summary['technical_automation_completed']=bool(full_gpu and s['qrels']['status'].startswith('COMPLETE'))
 summary['research_gold_adjudication_complete']=False
 summary['verified_token_alignment_complete']=False
 summary['research_validation_complete']=False
 write_json(out/'G3_FINAL_AUDIT.json',summary)
 report=['# Giai đoạn 3 – Bốn phép kiểm định bổ sung','',
         '## Trạng thái','',
         f'- Kiểm định qrels (152 AI proposals): **{s["qrels"]["status"]}**, không phải human gold.',
         f'- English paraphrase retrieval: **{s["english_paraphrase"]["n_gpu_settings_complete"]}/6** model × corpus settings.',
         f'- Native token ID/offset diagnostics: **{s["maxsim_alignment"]["models_with_native_token_capture"]}/3** model settings.',
         '- Reproducibility: rerun in new process against frozen Stage3; does not establish independent implementation.',
         '', '## Các điểm không được kết luận quá mức','',
         '- Nhãn relevance do một AI đề xuất, mẫu có chủ đích, không phải đại diện population; U không được tự đổi thành 0.',
         '- 96 English paraphrases chưa có human semantic approval; 4 unsure excluded.',
         '- Capturing native token IDs, offset candidates and count matching is NOT proof of vector-token order.',
         '- Baseline nDCG/MRR trên corpus B vẫn là sparse inherited-qrels estimates.',
         '- Các kiểm định thực hiện hậu nghiệm sau khi quan sát kết quả ban đầu.',
         '', '## Files','',
         '- `qrel/`: reviewed-seed scenarios, AI label provenance and audit',
         '- `gpu/`: per-setting ranking, English paraphrase effects, rerun comparisons and token diagnostics',
         '- `analysis/`: summary CSV, figures và kết quả nghiệm thu',
         '', '## Bước còn cần trước khi chốt paper','',
         'Kiểm định relevance độc lập/consensus; phê duyệt paraphrase; xác minh native encoder-to-projection alignment bằng trace chuyên sâu; rerun trên GPU session mới có phiên bản checkpoint pinned.']
 (out/'G3_VALIDATION_REPORT_VI.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
 print(json.dumps(summary,indent=2,ensure_ascii=False)[:4000])
 return summary

def pack(project,zip_path):
 project=Path(project);zip_path=Path(zip_path);zip_path.parent.mkdir(parents=True,exist_ok=True)
 # Exclude index caches; avoid embedding large input source and original 171MB ranking inside results ZIP.
 keep=['qrel','gpu','analysis','figures','input_audit']
 skip_part={'index','__pycache__'}
 with zipfile.ZipFile(zip_path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for path in sorted(project.rglob('*')):
   if not path.is_file() or path==zip_path:continue
   rel=path.relative_to(project)
   if rel.parts[0] not in keep or any(p in skip_part for p in rel.parts):continue
   if path.name.startswith('doc_vectors'):continue
   z.write(path,arcname=str(rel))
 with zipfile.ZipFile(zip_path) as z:
  failed=z.testzip()
  if failed:raise RuntimeError('ZIP integrity failed: '+failed)
 print('READY',zip_path,zip_path.stat().st_size,'bytes')

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--project',required=True);a.add_argument('--zip',required=True);args=a.parse_args()
 project=Path(args.project);run(project,project/'analysis');pack(project,args.zip)
