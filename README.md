# Evaluating Classical Machine Learning Baselines on Cantonese NLU

CSCI 3052U — Machine Learning I  
Fall 2026 — **Group 3, Team CantoneseNLU**

## Team Members

- Kharintirasakar Uthayanan
- David Zajac
- Diana Riyahi
- Shawn Xiao
- Gamze Esen-Erdemir

## Final Release (Milestone 6): Reproducing the Main Result

### 1. Summary

We add the missing naive and classical baseline layer to the CantoNLU benchmark on two tasks,
**sentiment analysis** (OpenRice reviews, 3 balanced classes) and **language detection**
(Cantonese / Mandarin / code-mixed). Models: majority and stratified baselines, character n-gram
TF-IDF with Multinomial Naive Bayes and with L2 logistic regression, and kNN on frozen LaBSE
sentence embeddings. Hyperparameters were selected on validation only; the locked test split was
used **once** (Nov 29, 2026, run E17 in [`experiments/LOG.md`](experiments/LOG.md)). Main result
(test macro-F1, 95% bootstrap CI): TF-IDF + logistic regression is best on both tasks,
**0.741 [0.715, 0.765]** on sentiment (not reliably better than Naive Bayes, 0.728) and
**0.752 [0.731, 0.770]** on language detection, where frozen LaBSE + kNN stays near chance (0.383).

### 2. Environment

- **Python 3.12 or newer** (the pinned scipy 1.18.1 does not install on 3.11 or older). Tested on
  Windows 11 with Python 3.13.14 and, from a fresh clone on a second machine, Python 3.13.9; CPU
  only, no GPU or API keys.
- Package versions pinned in [`requirements.txt`](requirements.txt); install steps under [Setup](#setup).
- About 2 GB of extra disk only if LaBSE is downloaded (`--knn` without the embedding cache).

### 3. Data

The data are not redistributed (CC BY 4.0, attributed to the CantoNLU authors). Download them from
upstream CantoNLU at commit `2283874` as described in [`data/README.md`](data/README.md) and
[Getting the Data](#getting-the-data). The train, validation **and** test files of both tasks must
be present (`data/sentiment/*.jsonl`, `data/ld/ld_*.jsonl`); the test files are only read to
recompute the committed test table, never to fit or apply a model again.

### 4. Main Result Regeneration

From the repository root, with the environment active and the data in place:

```bash
python reproduce.py
```

- **What it does:** (1) fits every model again on train, with the hyperparameters read from the
  committed tuning CSVs, and scores it on validation; (2) recomputes the main test table, its
  confidence intervals and the main figure from the committed per-sentence test predictions
  (`results/final_test_predictions_*.csv`). The test split is locked: no model is fitted or
  applied to the test sentences again, and `scripts/final_test.py --final` refuses a second run.
  Both tables are then compared, model by model, with the committed ones.
- **Seeds:** 3052 for everything (bootstrap with B = 1000 resamples, LD resampled by `source_id`);
  stratified baseline with seeds 3052, 3053 and 3054 (mean ± SD).
- **Runtime:** about 3–5 minutes on a laptop CPU (303 s and 152 s on our two test machines; most
  of it is fitting the two logistic regressions). Installing the requirements takes about 5 more
  minutes the first time, mostly for PyTorch (needed by sentence-transformers). `python reproduce.py --knn` also refits LaBSE + kNN on validation; that
  downloads LaBSE and encodes about 56,000 train and validation sentences unless the `embeddings/` cache is present.
- **Outputs** (in `results/reproduced/`, git-ignored, so nothing committed is overwritten):
  `final_test.csv` (main table), `final_test.png` (main figure), `final_test_paired.csv` (paired
  differences), `final_test_all.csv` (every seed), and the same four `final_valid*` files.
  The committed originals are in `results/`.

### 5. Expected Output

The script ends with two comparisons and exits with code 0 if both match:

```text
MATCH: all 8 macro-F1 values agree with results/final_valid.csv (within 0.001).
...
     task                        model  macro_f1_committed  macro_f1_new  difference  match
sentiment                     majority               0.167         0.167         0.0   True
sentiment stratified (mean of 3 seeds)               0.328         0.328         0.0   True
sentiment           tfidf + NB (tuned)               0.728         0.728         0.0   True
sentiment           tfidf + LR (tuned)               0.741         0.741         0.0   True
sentiment                  LaBSE + kNN               0.645         0.645         0.0   True
       ld                     majority               0.265         0.265         0.0   True
       ld stratified (mean of 3 seeds)               0.334         0.334         0.0   True
       ld           tfidf + NB (tuned)               0.632         0.632         0.0   True
       ld           tfidf + LR (tuned)               0.752         0.752         0.0   True
       ld                  LaBSE + kNN               0.383         0.383         0.0   True

MATCH: all 10 macro-F1 values agree with results/final_test.csv (within 0.001).
```

Main table, `results/final_test.csv` (test split, macro-F1 with 95% bootstrap CI):

| Model | Sentiment | Language detection |
|---|---|---|
| Majority | 0.167 | 0.265 |
| Stratified (mean ± SD, 3 seeds) | 0.328 ± 0.006 | 0.334 ± 0.008 |
| TF-IDF + Naive Bayes (tuned) | 0.728 [0.700, 0.754] | 0.632 [0.605, 0.658] |
| **TF-IDF + logistic regression (tuned)** | **0.741 [0.715, 0.765]** | **0.752 [0.731, 0.770]** |
| LaBSE + kNN (tuned k) | 0.645 [0.618, 0.673] | 0.383 [0.367, 0.398] |

Paired bootstrap, logistic regression minus Naive Bayes: +0.013 [−0.011, +0.039] on sentiment
(not significant), +0.120 [+0.095, +0.145] on language detection.

![Test macro-F1 with 95% bootstrap CI](results/final_test.png)

## Project Overview

Cantonese remains relatively under-resourced in natural language processing compared with higher-resource languages. The [CantoNLU benchmark](https://arxiv.org/abs/2510.20670) evaluates Cantonese natural language understanding across seven tasks using pretrained language models.

This project investigates how well simpler and more traditional machine learning approaches perform on selected CantoNLU tasks. Our main goal is to establish clear and reproducible naive and classical baselines, then compare them with published pretrained-model results where a fair comparison is possible.

The project currently focuses on:

- **Sentiment analysis**
- **Language detection**

The goal is not necessarily to outperform pretrained language models. Instead, we want to determine how much performance can be achieved using simpler methods and where pretrained representations provide a clear advantage.

## Research Questions

- **RQ1.** How close do naive and classical feature-based models come to published CantoNLU pretrained-model results on the selected tasks?
- **RQ2.** Does a fixed multilingual embedding representation improve performance over character-level TF-IDF without requiring full fine-tuning?
- **RQ3.** How does performance change with training-set size, and what types of examples are most often misclassified?

## Models

| Tier | Model | Status |
|---|---|---|
| Naive | Majority-class prediction | done |
| Naive | Stratified-random prediction (3 seeds) | done |
| Classical | Character n-gram TF-IDF + Multinomial Naive Bayes (tuned: char 1–3, α = 0.01 / 0.003) | done |
| Classical | Character n-gram TF-IDF + L2 logistic regression (tuned: char 1–2, C = 30) | done |
| Embedding | kNN on fixed multilingual sentence embeddings (LaBSE, inference only; tuned k = 41 / 1) | done |
| Complex | Gradient boosting or MLP | not pursued (optional in the plan) |
| Stretch | Pilot zero-/few-shot evaluation of one generative LLM on one task | not pursued (stretch goal) |

Tuned values are given as sentiment / language detection where they differ; the search spaces are
in `experiments/LOG.md` (E06–E10).

## Experimental Protocol

These rules come from the M1 proposal and are not negotiable per-experiment:

- The **training split** is used to fit models.
- The **validation split** is used for model selection and hyperparameter tuning.
- **The test split is used once**, for the final reported evaluation.
- **Fixed seed 3052** everywhere; at least three seeds where results are stochastic, with
  variability reported.
- TF-IDF vectorizers, scalers, and other fitted preprocessing tools are fitted on **training data
  only**, inside an sklearn `Pipeline`.
- The primary metric is **macro-F1**, chosen for cross-task consistency and per-class visibility,
  *not* for class imbalance (the sentiment set is deliberately balanced, so accuracy is reported
  alongside).
- Secondary measures include:
  - accuracy
  - per-class precision
  - per-class recall
  - confusion matrices
- One sensitivity analysis is required: a learning curve at 10 / 25 / 50 / 100% of the training set.
- Every number in a report, slide or table must regenerate from a script in this repository.

## Data

The project currently uses data from the CantoNLU repository:

https://github.com/Aatlantise/canto-nlu

Raw dataset files are stored locally and are **not committed to this repository**.

See:

- [`data/README.md`](data/README.md)
- [`DATA_CARD.md`](DATA_CARD.md)

for dataset organization, provenance, known issues, and planned treatment.

### Sentiment Analysis

The sentiment-analysis task uses OpenRice restaurant reviews.

Local files:

    data/sentiment/train.jsonl
    data/sentiment/valid.jsonl
    data/sentiment/test.jsonl

Current split sizes:

| Split | Rows |
|---|---:|
| Train | 9,999 |
| Validation | 999 |
| Test | 999 |

Labels:

- `smile`
- `ok`
- `cry`

The three classes are balanced in each split.

Initial inspection found no duplicate examples within the sentiment splits and no overlap between the train, validation, and test sets.

### Language Detection

The language-detection dataset currently contains three classes:

- `0` = Cantonese
- `1` = Mandarin
- `2` = code-mixed / corrupted sentence

Local files:

    data/ld/ld_train.jsonl
    data/ld/ld_val.jsonl
    data/ld/ld_test.jsonl

Current split sizes:

| Split | Rows |
|---|---:|
| Train | 42,753 |
| Validation | 2,425 |
| Test | 2,341 |

We keep all three classes, as in the CantoNLU paper, so that our results are comparable with the published ones. A two-class version (Cantonese vs. Mandarin) was not run; it is listed as a next step in the final report.

Initial inspection identified possible data-quality issues, including:

- identical sentences with different labels
- a small amount of overlap between splits
- possible label noise in code-mixed examples
- inconsistencies between some documentation and dataset-generation code

These issues were verified in the EDA (`notebooks/language_detection_eda.ipynb`; details in
`DATA_CARD.md`). No cleaning was applied: all results use the released data unchanged, so that
they stay comparable with the published scores; the label conflicts are reported as a limitation.

## Repository Structure

```text
.
├── data/
│   ├── README.md
│   ├── sentiment/              # local only, ignored by Git
│   └── ld/                     # local only, ignored by Git
├── notebooks/                  # exploratory data analysis (one notebook per task)
├── src/
│   ├── data.py                 # loads and checks the official splits
│   └── train_baselines.py      # naive and TF-IDF baselines, writes results/
├── scripts/                    # tuning, uncertainty, learning curves, final_test.py (run from the repo root)
├── experiments/LOG.md          # experiment log with run index (E01–E18)
├── results/                    # generated result tables (tracked on purpose); final_test* = main result
├── embeddings/                 # LaBSE embedding cache; local only, ignored by Git
├── reproduce.py                # one command: regenerate and check the main result
├── report/                     # milestone submissions (PDF)
├── AI_USE.md                   # AI assistance log
├── CONTRIBUTIONS.md            # team contribution record
├── DATA_CARD.md                # dataset documentation
├── LICENSE                     # MIT license for our code
├── requirements.txt            # pinned Python dependencies
├── .gitignore
└── README.md
```

## Setup

Tested with Python 3.13.14 and 3.13.9; **Python 3.12 or newer is required** (the pinned scipy
1.18.1 does not install on older versions). Package versions are pinned in `requirements.txt`.

**Windows: clone into a short path** (e.g. `C:\dev\cantonlu`). Inside a long or deeply nested
folder, installing PyTorch can fail because of the Windows path-length limit. Alternatively,
enable long paths in Windows.

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Activate it on macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Getting the Data

The raw data is not redistributed in this repository. The CantoNLU authors confirmed by email that
the data and code are released under CC BY 4.0 (see "License and Attribution" below); we still keep
the data local so that everyone downloads the same version from the source.

Follow [`data/README.md`](data/README.md) for the exact steps to clone the upstream CantoNLU repository and copy the required dataset files.

The upstream repository should be cloned into a folder named canto-nlu inside this project root and
checked out at commit `2283874` (Sept 28, 2026), the data version used in this project. Upstream replaced
the language-detection data on Oct 11–12, 2026, so the latest upstream version does not contain the
`ld_*.jsonl` files; `data/README.md` has the exact commands.

After copying the data, the expected local structure is:

```text
.
├── canto-nlu/                  # upstream CantoNLU clone; local only
├── data/
│   ├── sentiment/
│   │   ├── train.jsonl
│   │   ├── valid.jsonl
│   │   └── test.jsonl
│   └── ld/
│       ├── ld_train.jsonl
│       ├── ld_val.jsonl
│       └── ld_test.jsonl
└── ...
```

The raw data files and upstream canto-nlu clone are excluded from Git using `.gitignore`.

Source, license, and dataset details are recorded in `DATA_CARD.md`.

## Running the Baselines

From the repository root, after copying the data (see `data/README.md`):

```bash
python src/data.py              # optional: checks that the data files load correctly
python src/train_baselines.py   # trains all baselines, evaluates on the validation split
```

This writes `results/baseline_valid.csv`. All randomness uses seed 3052 (three seeds, 3052–3054
for the stratified benchmark).

The committed table was generated in the tested Python 3.13.14 environment. Other Python versions
may produce very small numerical differences.

Final evaluation on the locked test split happens **once**, after model selection is complete.
In Milestone 6 this was done with `python scripts/final_test.py --final --knn` (Nov 29, 2026, run
E17), which evaluates the tuned models rather than these defaults; the `--final` flag of
`train_baselines.py` was never used. To check the final results, run `python reproduce.py` (see
[Main Result Regeneration](#4-main-result-regeneration)).

## Results

The final results (test split, Milestone 6) are in the
[Expected Output](#5-expected-output) section above. The table below is kept as the Milestone 3
record: default settings, validation split.

Baselines on the **validation** split (Milestone 3), from `results/baseline_valid.csv`.
Default hyperparameters; character 1–3-gram TF-IDF.

| Task | Model | Accuracy | Macro-F1 | Micro-F1 | Weighted-F1 |
|---|---|---:|---:|---:|---:|
| Sentiment | Majority class | 0.333 | 0.167 | 0.333 | 0.167 |
| Sentiment | Stratified random (3 seeds) | 0.323–0.334 | 0.323–0.334 | 0.323–0.334 | 0.323–0.334 |
| Sentiment | TF-IDF + Naive Bayes | 0.698 | 0.686 | 0.698 | 0.686 |
| Sentiment | TF-IDF + Logistic Regression | 0.751 | 0.751 | 0.751 | 0.751 |
| Language detection | Majority class | 0.671 | 0.268 | 0.671 | 0.539 |
| Language detection | Stratified random (3 seeds) | 0.503–0.523 | 0.320–0.345 | 0.503–0.523 | 0.499–0.518 |
| Language detection | TF-IDF + Naive Bayes | 0.671 | 0.268 | 0.671 | 0.539 |
| Language detection | TF-IDF + Logistic Regression | 0.756 | 0.599 | 0.756 | 0.721 |

Naive Bayes predicts the code-mixed class for every language-detection sentence, so it does not
beat the majority benchmark; this is analysed in the Milestone 3 memo. (Fixed in Milestone 5:
with a tuned smoothing parameter, alpha = 0.003, Naive Bayes reaches 0.646 validation macro-F1.)

**Reproducibility across machines.** Team members re-ran the script on their own Windows machines
(Python 3.10, 3.11, 3.12 and 3.13). Every value matched except language-detection logistic regression,
where some machines get macro-/weighted-F1 of 0.600 / 0.722 instead of the committed 0.599 / 0.721.
The difference persists with the pinned package versions, so it comes from floating-point differences
in the optimiser across environments (Python build, CPU-specific BLAS kernels). The unrounded values of
the committed run (0.59915 and 0.72148) lie just below the rounding boundaries, so a single changed
prediction can be enough to change the third decimal. Published CantoNLU scores
are test-set results of pretrained models and are not directly comparable with these validation
results.

No result should be treated as final unless it can be regenerated from code in this repository.

## Current Status

Milestones 1–5 are complete. The test split was used once on Nov 29, 2026 (run E17). Current work:
**Milestone 6**, final report, presentation and repository release.

## Milestones

| Milestone | Deliverable | Due |
|---|---|---|
| M1 | Proposal, team contract, repository setup, topic declaration | Sept. 18, 2026 |
| M2 | Dataset/data card, EDA, split and metric plan, approval | Oct. 2, 2026 |
| M3 | Pipeline, naive and classical baselines, environment specification, baseline table | Oct. 19, 2026 |
| M4 | Progress presentation, theory, preliminary results, revised plan | Oct. 30, 2026 |
| M5 | Final model comparison, tuning, robustness/sensitivity analysis, error analysis | Nov. 20, 2026 |
| M6 | Final report, reproducible repository, presentation/demo | Dec. 4, 2026 |
| M7 | Individual reflection and oral/code defence | Dec. 7, 2026 |

Every deliverable is finished at least 48 hours before its official milestone date. The team meets
Mondays 20:00–21:00; day-to-day communication is on Discord.

## Working Practices

- Substantial changes should go through pull requests and be reviewed by at least one other group member.
- Milestone submissions should be reviewed by the full group.
- No API keys, passwords, or credentials should be committed to the repository.
- Secrets should be stored in a Git-ignored `.env` file if needed.
- AI assistance is recorded in [`AI_USE.md`](AI_USE.md) at the time of use. Generative models studied
  as an *object of the experiment* are logged separately from AI assistance.
- Team contributions are recorded in [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md).
- Raw datasets should not be manually edited.
- Any cleaning or filtering should be performed through reproducible code.

## Scope Limits

A third CantoNLU task will only be added if sentiment analysis and language detection are completed successfully.

Human-performance measurement is outside the scope of this CSCI 3052U course project; it belongs to
the Lee Language Lab's parallel annotation effort.

A small pilot evaluation of one generative LLM on one task was a stretch goal and was not pursued; it did not affect the project's core success criteria. No third CantoNLU task was added.

## License and Attribution

- **Our code and documentation** are released under the MIT License (see [`LICENSE`](LICENSE)).
- **Data and upstream code:** this project uses datasets and code from
  [CantoNLU](https://github.com/Aatlantise/canto-nlu) by Min, Ng, Chan, Zhao, and Lee (2025),
  released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The CantoNLU authors
  confirmed this license and permission for our use by email; they ask that derivative work be
  attributed to them. The data is not included in this repository.

## References

- Min, J., Ng, Y. H., Chan, S., Zhao, H. S., & Lee, E.-S. A. (2025). *CantoNLU: A benchmark for Cantonese natural language understanding.* arXiv:2510.20670.
- Feng, F., Yang, Y., Cer, D., Arivazhagan, N., & Wang, W. (2022). *Language-agnostic BERT sentence embedding.* ACL 2022, 878–891.
- Lee, J. L., Chen, L., Lam, C., Lau, C. M., & Tsui, T.-H. (2022). *PyCantonese: Cantonese linguistics and NLP in Python.* LREC 2022.
- Zhang, Z., Ye, Q., Zhang, Z., & Li, Y. (2011). *Sentiment classification of internet restaurant reviews written in Cantonese.* Expert Systems with Applications, 38(6), 7674–7682.
- Xiang, R., et al. (2025). *Cantonese natural language processing in the transformers era: A survey and current challenges.* Language Resources and Evaluation, 59(2), 1747–1773.
