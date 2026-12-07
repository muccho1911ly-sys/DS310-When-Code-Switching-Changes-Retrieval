# Project Structure Guide

All notebooks, source modules, datasets, figures, and configuration files are organized strictly by research function and experimental lifecycle, with internal work-division prefixes removed and exact SHA-256 duplicates eliminated.

---

## 1. `notebooks/` (9 Notebooks)

- **`01_feasibility_and_baseline/`**
  - `model_feasibility_benchmark.ipynb` — 3-model feasibility, latency, memory, and MaxSim equivalence check.
  - `span_alignment_feasibility.ipynb` — Span-to-vector alignment feasibility for Jina-ColBERT-v2 & ColBERT-X.
  - `subword_tokenization_analysis.ipynb` — Subword tokenization and fragmentation analysis across EN–DE queries.
  - `pilot_baseline_evaluation.ipynb` — Pilot monolingual baseline retrieval evaluation.
- **`02_dataset_and_features/`**
  - `linguistic_feature_extraction.ipynb` — Full linguistic feature extraction (POS, NER, spans) on 5,283 aligned EN–DE pairs.
  - `codeswitch_candidate_generation.ipynb` — EN→DE single-span candidate generation via spaCy + SimAlign (15,386 candidates).
- **`03_rq1_rq2_analysis/`**
  - `rq2_maxsim_gpu_trace_and_subword.ipynb` — GPU runner for 36-case MaxSim vector tracing and model-specific subword features.
- **`04_validation_and_reproducibility/`**
  - `qrel_sensitivity_and_statistical_validation.ipynb` — CPU runner for qrel sensitivity scenarios, bootstrap/sign-flip tests, and figures.
  - `paraphrase_controls_alignment_and_repro.ipynb` — GPU runner for AI qrel review, English paraphrase controls, native token alignment, and fresh-process reproducibility.

---

## 2. `src/` (40 Canonical Python Modules)

- **`src/core/`** (7 files) — Shared retrieval & encoding engine:
  `model_loader.py`, `encode_query.py`, `retrieval.py`, `evaluation.py`, `pipeline_core.py`, `plaidx_worker.py`, `span_colbertx_worker.py`.
- **`src/dataset/`** (6 files) — Data & annotation pipeline:
  `data_preprocessing.py`, `linguistic_feature_analysis.py`, `prepare_linguistic_dataset.py`, `EN_DE_CodeSwitch_Generation.py`, `Candidate_Quality_Audit.py`, `Consensus_LLM_Evaluation.py`.
- **`src/analysis/`** (8 files) — RQ1 & RQ2 statistical and MaxSim analysis:
  `rq1_linguistic_regression.py`, `rq1_tokenizer_subword_pass.py`, `recompute_rq1_subword.py`, `rq2_prepare_trace_cases.py`, `rq2_maxsim_gpu_trace.py`, `rq2_plot_maxsim_figures.py`, `audit_retrieval_and_traces.py`, `verify_consolidated.py`.
- **`src/validation/`** (17 files) — Robustness, controls & reproducibility checks:
  `run_statistical_and_qrel_validation.py`, `recompute_qrel_scenarios_from_raw.py`, `build_ai_annotations.py`, `join_ranking_for_review.py`, `compile_review_summary.py`, `ingest_human_review.py`, `build_paraphrase_candidates.py`, `build_review_and_controls.py`, `build_delta_queues.py`, `gpu_native_alignment.py`, `verify_token_alignment_gate.py`, `gpu_paraphrase_controls_and_repro.py`, `review_sensitivity.py`, `check_inputs.py`, `assemble_results.py`, `build_data_dictionary.py`, `generate_validation_reports.py`.
- **`src/tests/`** (2 files) — Automated verification:
  `test_evaluation.py`, `test_qa.py`.

---

## 3. `data/` (Lifecycle Separation)

- **`data/raw/`** — Preprocessed mMARCO source tables (`queries.csv`, `documents.csv`, `qrels.csv`, `pilot_candidates.tsv`).
- **`data/corpora/`** — Frozen evaluation corpora (`documents_A.csv`, `documents_B.csv`, `B_additions_provenance.csv`, `qrels_inherited_positive.csv`).
- **`data/intermediate/`**
  - `linguistic_features/` — Full 5,283-pair linguistic outputs (`linguistic_features_full.csv`, `phrase_candidates_full.csv`, `token_annotations.csv`, distributions, figures, audits).
  - `candidates/` — 15,386 EN→DE candidates (`cs_candidates.csv`, `alignment_audit.csv`, summaries).
  - `quality_audit/` — Candidate quality audit scores, priority tables, and figures.
  - `annotation_agreement/` — 500-item human agreement, Fleiss' κ, pairwise κ, and LLM consensus evaluations.
- **`data/gold/`** — Final dataset (`Gold_1049.csv`, `cs_gold.csv`, `cs_gold_main_local_1041.csv`, `out_of_scope_full_replacements_8.csv`, `pairs.csv`, `paired_query_manifest.csv`, `qrels_links_1123.csv`, plus `metadata/`, `statistics/`, and `figs/`).
- **`data/controls/`** — English paraphrase controls (96 usable seeds), relevance review queues & AI proposals, token/document review tables, and annotation sample pairs.

---

## 4. `results/` (Ordered by Experimental Workflow)

- **`01_feasibility_and_baseline/`** — `model_feasibility/`, `span_alignment/`, `tokenization_analysis/`, `pilot_linguistic_analysis/`, `pilot_baseline/`, `full_baseline/`, and `benchmark_resources.csv`.
- **`02_paired_retrieval/`** — `tables/` (`paper_table1_main_effectiveness.csv`–`paper_table4`, `paired_metrics.csv`, `rq1_paired_seed_level_6246.csv`, etc.), `figures/`, `paired_reports/`, and `raw_rankings/paired_retrieval.csv`.
- **`03_rq1_linguistic_and_subword/`** — `tables/` (OLS/HC3/FDR regressions, group stats, `rq1_results_with_contextual_subwords.csv`), `tokenizer/` (per-model subword features), and `figures/`.
- **`04_rq2_maxsim_traces/`** — `tables/` (`maxsim_trace.csv`, 36-case fixed-document margins, 144-score reproduction), `case_embeddings/` (36 `.npz` embedding archives), `case_score_reproduction/` (36 per-case audit JSONs), and `figures/`.
- **`05_validation_and_reproducibility/`** — `qrel_sensitivity/` (including `pilot/` and `pilot_figures/`), `rq1_robustness_and_paraphrase/`, `rq2_token_alignment/`, `reproducibility_audit/`, and `figures/`.

---

## 5. `configs/`

- Root configs (`index_config.json`, `run_metadata.json`, `run_metadata_sample.json`, `generation_config.json`, `candidate_audit_summary.json`).
- `experiment_configs/` — Corpus manifests, frozen input manifests, paired run metadata, and tokenizer summaries.
- `audit/` — SHA-256 checksums, GPU completion, and lineage audit JSONs.
- `provenance/` — Package manifests, extraction sources, and reproducibility input hashes.
- `requirements/` — Pinned Kaggle GPU and CPU retrospective dependency lists.
