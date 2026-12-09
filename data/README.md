# Data

## ARAFA (training and in-domain test)

Downloaded automatically by `notebooks/01_data_and_baselines.ipynb` from Zenodo:
<https://zenodo.org/records/16762969/files/ARAFA.json> (license CC BY-NC-SA 4.0).

Notebook 01 writes `data/train.parquet`, `data/val.parquet`, `data/test.parquet` (split 80/10/10 by Wikipedia article, seed 42).
Notebook 05 adds `data/train_aug.parquet` and `data/synth_test.parquet`. These files are not committed (see `.gitignore`).

## Real LLM summaries (`real/`)

| File | Content |
|---|---|
| `articles.csv` | 30 Arabic news articles (17 Nov – 4 Dec 2026): `id, url, site, date, title, text, topic`. The `text` column is the exact text given to the LLMs. |
| `summaries.csv` | 90 summaries (ChatGPT free tier, Gemini Auto, Fanar), one fixed prompt: «لخّص المقال التالي في 5 إلى 7 جمل باللغة العربية الفصحى» |
| `labeled_hanane.csv`, `labeled_zahraa.csv` | Each annotator's sheet: the first 100 rows are shared, the rest are split. LLM names and model predictions were hidden. |
| `disagreements_100.csv` | The 19 disagreements on the shared rows, with the label agreed after discussion (`final_label`) |
| `gold_labels.csv` | The final gold label of all 438 sentences, with the LLM that wrote each one |

Final labels: 410 supported, 19 unverifiable, 9 contradicted. First-round agreement on the shared sentences: 82% (99 labeled by both), Cohen's κ = 0.11, Gwet's AC1 = 0.80.

Known data issues: article A11 contains a second article (a Bank Audi weekly report) pasted after it, and one sentence of A27 ("189 matches") was lost when the text was copied. Summaries were judged against the saved text.

The annotation rules are in `docs/labeling_guideline.md`.
