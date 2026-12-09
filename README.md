# Detecting Hallucinations in Arabic LLM Outputs

**CMPS 364 (American University of Beirut), Project 5** · Hanane Wazneh, Zahraa Hussein

A lightweight Arabic **faithfulness checker**: given a source text and an LLM output, it splits the output into sentences, finds evidence in the source, and labels each sentence **supported**, **contradicted** or **unverifiable** with a calibrated confidence. The classifier is AraBERTv2 fine-tuned on [ARAFA](https://zenodo.org/records/16762969) (182k Arabic claim–evidence pairs). We test how well it transfers to **real summaries** written by ChatGPT, Gemini and Fanar for 30 recent Arabic news articles, which we labeled by hand.

## Main results

| Setting | Macro-F1 |
|---|---|
| Best baseline on ARAFA (TF-IDF + logistic regression, claim + evidence) | 0.502 |
| **AraBERT on ARAFA test** (95% CI [0.792, 0.807]) | **0.800** |
| AraBERT on 438 real summary sentences, top-3 retrieved evidence | 0.307 |
| **AraBERT on real summaries, all windows of the article** | **0.389** |

- Temperature scaling (T = 1.20) cuts calibration error (ECE) from 3.7% to 0.9% on ARAFA.
- Checking every 3-sentence window instead of the top-3 retrieved sentences is significantly better (+0.081, paired bootstrap CI [+0.024, +0.147]) and fixes 72% of retrieval misses.
- Real hallucinations are rare (28 of 438 sentences) and subtle (added clauses, removed hedges), so transfer from ARAFA is weak.
- Human labels: Gemini hallucinated in 9.0% of sentences, Fanar 5.1%, ChatGPT 4.9%.

All numbers are in the report and in `results/`.

## Repository structure

```
├── notebooks/                     # the full pipeline, run in this order
│   ├── 01_data_and_baselines.ipynb       download ARAFA, normalize, split by article, 3 baselines
│   ├── 02_finetune_arabert.ipynb         fine-tune AraBERT (GPU), test results, logits
│   ├── 03_analysis_calibration.ipynb     model comparison, bootstrap CIs, temperature scaling, errors by mutation type
│   ├── 04_checker_pipeline.ipynb         the checker on real summaries (4 evidence strategies), labeling sheets
│   ├── 05_synthetic_hallucinations.ipynb build the augmentation data and synthetic test set
│   └── 06_final_evaluation.ipynb         agreement, checker vs. human labels, LLM comparison, figures, errors
├── src/checker.py                 # the checker as a reusable module and command-line tool
├── demo/app.py                    # live web demo (Gradio)
├── data/
│   ├── README.md                  # where every dataset comes from
│   └── real/                      # our real-summary test set: articles, summaries, human labels
├── docs/labeling_guideline.md     # the annotation guideline
├── results/                       # result tables (CSV) and figures (PNG)
└── requirements.txt
```

## Setup

The notebooks were run on **Google Colab** (and Kaggle for some training runs). Each notebook installs what it needs.

- **Colab:** upload the notebook, and create the folder `MyDrive/cmps364_project` in Google Drive; the notebooks mount Drive and work there. Use a **T4 GPU** for notebooks 02 and 04; the others run on CPU.
- **Kaggle:** notebook 02 also detects Kaggle: add a dataset with `train/val/test.parquet` (from notebook 01) as input and enable the GPU and Internet.
- **Locally:** `pip install -r requirements.txt`, then run the notebooks from the repository root (they switch to it automatically when opened from `notebooks/`).

## Reproducing the results

| Step | Notebook | Settings | Produces | Hardware / time |
|---|---|---|---|---|
| 1 | 01 | — | `data/{train,val,test}.parquet`, `results/baselines.csv` | CPU, ~15 min |
| 2 | 02 | `RUN_NAME="arabert"`, `TRAIN_N=60_000` | 60k run (ablation) | T4, ~15 min |
| 3 | 02 | `RUN_NAME="arabert_full_cw"`, `USE_CLASS_WEIGHTS=True` | class-weights run (ablation) | T4, ~35 min |
| 4 | 02 | `RUN_NAME="arabert_full"` (default) | **main model** `models/arabert_full` | T4, ~35 min |
| 5 | 03 | `MAIN_RUN="arabert_full"` | comparison, CIs, calibration `T` | CPU, ~5 min |
| 6 | 05 | — | `data/train_aug.parquet`, `data/synth_test.parquet` | CPU, ~10 min |
| 7 | 02 | `RUN_NAME="arabert_full_aug"`, `TRAIN_FILE="train_aug.parquet"` | augmented model | T4, ~40 min |
| 8 | 03 | `MAIN_RUN="arabert_full_aug"` | its temperature | CPU, ~5 min |
| 9 | 04 | `RUN="arabert_full"`, then `RUN="arabert_full_aug"` | `results/real_predictions_*.csv` | T4 ~5 min (CPU ~1.5 h) |
| 10 | 06 | — | `results/real_*.csv`, both figures, error list | CPU, ~5 min |

Notebook 04 reads `real/articles.csv` and `real/summaries.csv` and notebook 06 reads the human labels; copy them from `data/real/` into a `real/` folder of the working directory (or Drive project folder) first. Seeds are fixed (42); small differences in the last digit can come from GPU nondeterminism. We trained the augmented model twice (Kaggle and Colab) and obtained 0.801 both times.

## Trained models

The fine-tuned models (~540 MB each) are too large for GitHub:
- `arabert_full` (main model): [model_arabert_full.zip](https://drive.google.com/file/d/1MqDDLhperIQSa_sfNZUCON_Z4L9NHAvk/view?usp=sharing)
- `arabert_full_aug` (with synthetic hallucinations): not kept; retrain it with notebook 05 then notebook 02 (steps 6 and 7 above). Its results are in `results/`.

Unzip a model into `models/<name>/`, or retrain it with notebook 02 (steps 4 and 7 above).

## Using the checker

```bash
# command line (from the repository root)
python src/checker.py --model models/arabert_full --source article.txt --summary summary.txt --strategy windows

# live demo in the browser
python demo/app.py --model models/arabert_full          # add --share for a public link
```

```python
from src.checker import Checker
checker = Checker("models/arabert_full")
df = checker.check(article_text, summary_text, strategy="windows")   # or "concat", "best_sentence", "full"
```

## Data and licenses

- **ARAFA:** Khalil, Elbassuoni and Assaf (2026), *ARAFA: An LLM-Generated Arabic Fact-Checking Dataset*, arXiv:2609.25833. Data: Zenodo, doi:10.5281/zenodo.16762969, **CC BY-NC-SA 4.0**. It is downloaded automatically by notebook 01 and not redistributed here.
- **News articles** in `data/real/articles.csv` belong to their publishers (Al Jazeera, Asharq Al-Awsat, Euronews Arabic, An-Nahar). They are included only so that the evaluation can be reproduced, for non-commercial research. Please do not redistribute them.
- **LLM summaries and human labels** (`data/real/`) were produced by us.

## Use of AI

We used Claude (Anthropic) as a coding and writing assistant; see the AI use statement in the report.
