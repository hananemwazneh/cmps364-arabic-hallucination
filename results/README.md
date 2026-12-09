# Results

Tables and figures produced by the notebooks.

| File | Notebook | Content |
|---|---|---|
| `baselines.csv` | 01 | Majority class and the two TF-IDF baselines on the ARAFA test set |
| `arabert.csv`, `arabert_full_cw.csv`, `arabert_full.csv`, `arabert_full_aug.csv` | 02 | Test results of each AraBERT run |
| `summary_all_models.csv` | 03 | All ARAFA results in one table |
| `calibration_*.csv`, `reliability_*.png` | 03 | Temperature scaling: T, ECE and NLL before/after |
| `by_type_arabert_full.csv` | 03 | Accuracy by ARAFA mutation type |
| `synth_before_arabert_full.csv` | 05 | Synthetic hallucinations detected before augmentation |
| `real_agreement.csv` | 06 | Annotator agreement |
| `real_results.csv` | 06 | Checker vs. human labels: both models × 4 evidence strategies, with 95% CIs |
| `real_llm_comparison.csv` | 06 | Hallucination rate per LLM (human labels and checker) |
| `real_errors.csv`, `real_errors_categorized.csv` | 06 + manual | The 66 errors of the best setting, with our error category |
| `fig_real_strategies.png`, `fig_llm_hallucination.png` | 06 | Figures of the report |
