# When Code-Switching Changes Retrieval: An Empirical Analysis of Linguistic Factors and Late Interaction

**Authors:** Minh Tuan Pham, Trinh Dang Nguyen Tu  
**Affiliation:** University of Information Technology, Vietnam National University Ho Chi Minh City

This repository organizes all notebooks, Python modules, datasets, configurations, and experimental outputs for our empirical study of local English–German code-switching in late-interaction neural information retrieval (**Jina-ColBERT-v2**, **ColBERT-X/PLAID-X**, and **ColBERTv2.0**) across two English passage collections (**Corpus A**: 6,637 passages; **Corpus B**: 30,000 passages).

---

## Repository Structure

```text
code-switching-late-interaction-ir/
├── notebooks/                           # End-to-end Jupyter notebooks named by experimental function
│   ├── 01_feasibility_and_baseline/     # Model feasibility, span alignment, tokenization & pilot baseline
│   ├── 02_dataset_and_features/         # Full linguistic feature extraction & EN→DE candidate generation
│   ├── 03_rq1_rq2_analysis/             # GPU MaxSim trace (36 cases) & tokenizer subword features
│   └── 04_validation_and_reproducibility/ # Qrel sensitivity, statistical validation, paraphrase controls & repro
│
├── src/                                 # Deduplicated, modular Python source code
│   ├── core/                            # Model loading, query encoding, exact MaxSim retrieval & evaluation
│   ├── dataset/                         # Preprocessing, linguistic analysis, CS generation, audit & consensus
│   ├── analysis/                        # RQ1 regressions (OLS/HC3/FDR), subword pass, RQ2 MaxSim tracing & audit
│   ├── validation/                      # Qrel sensitivity, paraphrase controls, token alignment & reproducibility
│   └── tests/                           # Unit and QA verification tests
│
├── data/                                # Datasets separated by processing lifecycle
│   ├── raw/                             # Source mMARCO queries (5,283), passages (6,637), qrels (5,638) & pilot
│   ├── corpora/                         # Evaluation corpora A (6,637) & B (30,000), B provenance & inherited qrels
│   ├── intermediate/                    # Full linguistic features, 15,386 CS candidates, quality audit & agreement
│   ├── gold/                            # Final consolidated Gold_1049, main local 1,041 pairs, splits & metadata
│   └── controls/                        # 96-seed English paraphrases, qrel/token review queues & sample pairs
│
├── results/                             # Experimental tables, figures, traces & raw rankings
│   ├── 01_feasibility_and_baseline/     # Model feasibility, span alignment, tokenization, pilot & full baselines
│   ├── 02_paired_retrieval/             # Main paired retrieval tables (6,246 pairs), figures & Top-100 rankings
│   ├── 03_rq1_linguistic_and_subword/   # RQ1 group statistics, OLS/HC3/FDR tables, subword tables & figures
│   ├── 04_rq2_maxsim_traces/            # 36-case MaxSim traces (144 scores), case embeddings (.npz) & figures
│   └── 05_validation_and_reproducibility/ # Qrel sensitivity (incl. pilot), paraphrase contrast, alignment & repro
│
└── configs/                             # Experiment configs, corpus manifests, audit/provenance metadata & requirements
```

For a detailed directory-by-directory reference, see [`STRUCTURE.md`](STRUCTURE.md).

---

## End-to-End Experimental Workflow

### 1. Feasibility, Tokenization & Pilot Baseline (`notebooks/01_feasibility_and_baseline/`)
- `model_feasibility_benchmark.ipynb` — Verifies Jina-ColBERT-v2, ColBERT-X/PLAID-X (via `src/core/plaidx_worker.py`), and ColBERTv2.0 latency, memory, and exact MaxSim parity.
- `span_alignment_feasibility.ipynb` — Checks RQ2 span-to-vector alignment feasibility (`src/core/span_colbertx_worker.py`).
- `subword_tokenization_analysis.ipynb` — Explores subword fragmentation across English–German query pairs.
- `pilot_baseline_evaluation.ipynb` — Runs pilot monolingual baseline evaluation (`src/core/retrieval.py`, `src/core/evaluation.py`).

### 2. Dataset Construction & Linguistic Features (`notebooks/02_dataset_and_features/`)
- `linguistic_feature_extraction.ipynb` — Extracts POS, NER, span type, and structural features over all 5,283 aligned EN–DE mMARCO pairs (`src/dataset/prepare_linguistic_dataset.py`, `src/dataset/linguistic_feature_analysis.py`).
- `codeswitch_candidate_generation.ipynb` — Generates 15,386 EN→DE single-span candidates via spaCy + SimAlign (`src/dataset/EN_DE_CodeSwitch_Generation.py`), followed by quality audit (`src/dataset/Candidate_Quality_Audit.py`) and human/LLM consensus finalization (`src/dataset/Consensus_LLM_Evaluation.py`) to produce `data/gold/cs_gold_main_local_1041.csv`.

### 3. Paired Retrieval, RQ1 & RQ2 (`notebooks/03_rq1_rq2_analysis/` & `src/analysis/`)
- **Paired Retrieval (6 settings = 3 models × 2 corpora):** Produces 6,246 paired observations (`results/02_paired_retrieval/tables/paper_table1_main_effectiveness.csv` and `results/02_paired_retrieval/raw_rankings/paired_retrieval.csv`).
- **RQ1 Linguistic & Subword Analysis:** `src/analysis/rq1_linguistic_regression.py`, `rq1_tokenizer_subword_pass.py`, and `recompute_rq1_subword.py` compute subgroup statistics, Spearman correlations, and HC3/FDR-adjusted OLS regressions (`results/03_rq1_linguistic_and_subword/`).
- **RQ2 MaxSim Score Decomposition:** `rq2_maxsim_gpu_trace_and_subword.ipynb` (backed by `src/analysis/rq2_prepare_trace_cases.py`, `rq2_maxsim_gpu_trace.py`, `rq2_plot_maxsim_figures.py`, and `audit_retrieval_and_traces.py`) traces 36 outcome-stratified cases (144 scores, 4,608 MaxSim contributions) and saves case embeddings and audits (`results/04_rq2_maxsim_traces/`).

### 4. Validation & Reproducibility (`notebooks/04_validation_and_reproducibility/`)
- `qrel_sensitivity_and_statistical_validation.ipynb` — CPU runner reproducing qrel sensitivity scenarios (inherited vs. Top-1/Top-3 promotions), paired bootstrap CIs, sign-flip tests, and figures (`src/validation/run_statistical_and_qrel_validation.py`).
- `paraphrase_controls_alignment_and_repro.ipynb` — GPU runner executing the four validation checks (`src/validation/gpu_paraphrase_controls_and_repro.py`, `gpu_native_alignment.py`, `review_sensitivity.py`):
  - AI-assisted relevance review sensitivity (`results/05_validation_and_reproducibility/qrel_sensitivity/`)
  - Same-language English paraphrase control across 96 seeds (`results/05_validation_and_reproducibility/rq1_robustness_and_paraphrase/`)
  - Native scoring-vector-to-token alignment diagnostic (`results/05_validation_and_reproducibility/rq2_token_alignment/`)
  - Fresh-process Top-10 ranking reproducibility audit (`results/05_validation_and_reproducibility/reproducibility_audit/`)

---

## Paper-to-Artifact Mapping

| Paper Section / Element | Supporting Data & Results | Source Code |
| :--- | :--- | :--- |
| **Sec. II — Dataset Construction (1,041 local pairs, splits)** | `data/gold/cs_gold_main_local_1041.csv`, `data/gold/statistics/`, `data/intermediate/annotation_agreement/` | `src/dataset/EN_DE_CodeSwitch_Generation.py`, `Candidate_Quality_Audit.py`, `Consensus_LLM_Evaluation.py` |
| **Sec. IV — Corpora A (6,637) & B (30,000)** | `data/corpora/documents_A.csv`, `documents_B.csv`, `B_additions_provenance.csv`, `configs/experiment_configs/corpus_B_manifest.json` | `src/dataset/data_preprocessing.py`, `src/core/model_loader.py`, `src/core/retrieval.py` |
| **Sec. V-A / Table I — Main Retrieval Effectiveness** | `results/02_paired_retrieval/tables/paper_table1_main_effectiveness.csv`, `rq1_ceiling_vs_ranking_churn.csv` | `src/core/retrieval.py`, `src/core/evaluation.py` |
| **Sec. V-B / Span Type & Subword Sensitivity** | `results/03_rq1_linguistic_and_subword/tables/rq1_subword_adjusted_associations_FDR.csv`, `rq1_adjusted_OLS_HC3_confirmation.csv`, `results/03_rq1_linguistic_and_subword/figures/` | `src/analysis/rq1_linguistic_regression.py`, `rq1_tokenizer_subword_pass.py`, `recompute_rq1_subword.py` |
| **Sec. V-B / Table II & MaxSim Margin Analysis (36 cases)** | `results/04_rq2_maxsim_traces/tables/rq2_trace_fixed_document_margins_36.csv`, `rq2_trace_score_reproduction_144.csv`, `maxsim_trace.csv`, `results/04_rq2_maxsim_traces/case_embeddings/` | `src/analysis/rq2_prepare_trace_cases.py`, `rq2_maxsim_gpu_trace.py`, `rq2_plot_maxsim_figures.py`, `audit_retrieval_and_traces.py` |
| **Sec. V-C / Table III — Qrel Scenarios & Paraphrase Controls** | `results/05_validation_and_reproducibility/qrel_sensitivity/`, `rq1_robustness_and_paraphrase/paraphrase_retrieval/paraphrase_effect_summary.csv` | `src/validation/recompute_qrel_scenarios_from_raw.py`, `gpu_paraphrase_controls_and_repro.py`, `review_sensitivity.py` |
| **Sec. V-C — Token Alignment & Repeatability Audit** | `results/05_validation_and_reproducibility/rq2_token_alignment/`, `reproducibility_audit/` | `src/validation/gpu_native_alignment.py`, `verify_token_alignment_gate.py` |

---

## Environment Setup

```bash
pip install -r requirements.txt
```

- For **Kaggle GPU** reproduction of retrieval, MaxSim tracing, and validation checks, see `configs/requirements/requirements_gpu_kaggle.txt`.
- For **CPU-only** statistical validation and figure regeneration, see `configs/requirements/requirements_retrospective_cpu.txt`.
- **Evaluated pretrained checkpoints:**
  - `jinaai/jina-colbert-v2`
  - `colbert-ir/colbertv2.0`
  - `hltcoe/plaidx-large-clef-mtd-mix-entries-mt5xxl-engeng` (ColBERT-X / PLAID-X)
