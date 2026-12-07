# Methodological limitations

- SciFact-EN and GermanQuAD-DE are DIFFERENT evaluation tasks; no cross-language performance attribution.
- GermanQuAD positive labels are QA-derived; unjudged documents are treated as non-relevant for standard nDCG/MRR.
- The study English-German code-switching qrels are NOT provided by these public datasets.
- No ANN index: exact MaxSim scoring over the full listed corpus, sampled queries only.
- Model selection uses public test splits as external pilot; do not reuse them as independent final confirmation.
- Hidden-state observation alone does not prove alignment. PLAID-X also checks token-id/position to scoring vectors; character-span offsets remain a separate RQ2 task.
- Raw MaxSim scores are not comparable between models.
- Small sample confidence intervals quantify uncertainty on sampled queries only.
- ColBERT-X checkpoint training documents EN→ZH/FA/RU; EN–DE applicability is not established by model card.
- Performance depends on model-specific tokenization, query expansion, truncation, and masks; these are left at native defaults.