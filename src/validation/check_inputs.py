"""Validate a frozen, shareable research input bundle; do not alter source data."""
import argparse,hashlib,json,csv
from pathlib import Path
from pipeline_core import ordered_corpus_hash, read_csv, sha256

REQ={
 'prepared/pairs.csv':1041,
 'prepared/documents_A.csv':6637,
 'prepared/documents_B.csv':30000,
 'prepared/qrels_inherited_positive.csv':1115,
 'controls/paraphrase_control_100_AI_proposed.csv':100,
 'reviews/g3_relevance_80_AI_semantic_labels.csv':80,
 'reviews/rq2_relevance_72_AI_semantic_labels.csv':72,
 'rq2/rq2_gpu_inputs.csv':36,
}

def verify(root, out):
 root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
 counts={}
 stored=json.loads((root/'INPUT_FILE_SHA256.json').read_text(encoding='utf-8'))
 for filename,checksum in stored.items():
  file=root/filename
  if not file.is_file() or file.stat().st_size!=checksum['size'] or sha256(file)!=checksum['sha256']:
   raise AssertionError(f'Frozen input file changed: {filename}')
 counts['verified_individual_source_files']=len(stored)
 for n,expect in REQ.items():
  path=root/n
  if not path.is_file():raise FileNotFoundError(f'Missing: {path}')
  with path.open(encoding='utf-8-sig',newline='') as f: count=sum(1 for _ in csv.DictReader(f))
  if count!=expect:raise AssertionError(f'{n}: got {count}, expected {expect}')
  counts[n]=count
 p={r['seed_id']:r for r in read_csv(root/'prepared/pairs.csv')}
 assert len(p)==1041
 for name,manifest_path,fp_key in [('A','frozen_inputs_manifest.json','A_fingerprint'),('B','corpus_B_manifest.json','corpus_fingerprint')]:
  path=root/'prepared'/('documents_'+name+'.csv')
  fp=ordered_corpus_hash(read_csv(path))
  expected=json.loads((root/'prepared'/manifest_path).read_text())[fp_key]
  if fp!=expected:raise AssertionError(f'Corpus {name} SHA/fingerprint mismatch: {fp} != {expected}')
  counts[f'{name}_fingerprint']=fp
 qrels=read_csv(root/'prepared/qrels_inherited_positive.csv')
 assert all(r['seed_id'] in p and float(r['relevance'])>0 for r in qrels)
 docs={r['doc_id'] for r in read_csv(root/'prepared/documents_A.csv')}
 assert all(r['pid'] in docs for r in qrels)
 controls=read_csv(root/'controls/paraphrase_control_100_AI_proposed.csv')
 assert len({r['seed_id'] for r in controls})==100
 assert all(r['seed_id'] in p for r in controls)
 assert all(r['original_en_query']==p[r['seed_id']]['original_query'] for r in controls)
 cases=read_csv(root/'rq2/rq2_gpu_inputs.csv')
 assert {r['model'] for r in cases}=={'jina','colbertv2','colbertx'}
 assert all(r['seed_id'] in p for r in cases)
 ranking=root/'reference/paired_retrieval.csv'
 assert ranking.is_file() and ranking.stat().st_size>100_000_000,'Expected original full Stage3 ranking as reference'
 counts['reference_ranking_size_bytes']=ranking.stat().st_size
 audit={'status':'PASS_INPUTS','counts':counts,'versions':'G3 validation pipeline; semantic labels are AI proposals, not human gold',
        'reference_ranking_sha256':sha256(ranking),'review_policy':'never infer negatives from missing qrels'}
 (out/'input_audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf-8')
 print(json.dumps(audit,indent=2,ensure_ascii=False))
 return audit

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();verify(a.root,a.out)
