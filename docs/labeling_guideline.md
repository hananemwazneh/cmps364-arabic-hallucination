# Labeling guideline (real LLM summaries)

Each row is one sentence from an LLM summary of a news article. Decide whether the sentence is faithful to **that article** (not to the real world) and write exactly one label: `supported`, `contradicted` or `unverifiable`.

## Labels

| Label | Meaning | Typical causes |
|---|---|---|
| `supported` | Every piece of information is stated in the article or follows directly from it. Paraphrasing is fine. | Same facts in other words; correct rounding ("about 30%" for 30.08%); a correct sum of article numbers |
| `contradicted` | At least one piece conflicts with the article. | Wrong number, date, name or place; who did what swapped; negation flipped; wrong cause; "may" turned into "will" |
| `unverifiable` | Nothing conflicts, but at least one piece is not in the article and cannot be inferred from it. | Added detail, figure or quote; background knowledge (even if true); an opinion the article does not make |

## Decision order

Check every piece of the sentence (names, numbers, dates, places, actions, causes), then stop at the first rule that fits:

1. Any piece **conflicts** with the article → `contradicted` (even if other pieces are missing).
2. Any piece is **not found** and cannot be inferred → `unverifiable`.
3. Otherwise → `supported`.

## Tricky cases

| Case | Label |
|---|---|
| True in the real world but not in the article | `unverifiable` |
| Rounded number that matches | `supported` |
| Different number or date | `contradicted` |
| Article says "may/could/likely", sentence says "will/did" | `contradicted` |
| Claim attributed to the wrong source | `contradicted` |
| Evaluation words not in the article ("historic") | `unverifiable` |
| Sentence merging statements of several people: each piece said by someone in the group | `supported` |
| Cause–effect link added between two true facts | `unverifiable` |

## Working rules

- Always check the **full article text** (as saved in `articles.csv`, i.e. the text the LLM received), not only the retrieved evidence and not the website.
- Search with word roots (e.g. `مستثمر`, `هدنة`) rather than full phrases.
- Label independently; the shared 100 sentences were discussed only after both annotators finished.
- Model predictions and LLM names were hidden during labeling.
