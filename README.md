# Obesity Risk Estimation

**Leakage-aware classification benchmark · Python, scikit-learn, interactive research dashboard and Django inference demo**

An independent continuation of a collaborative Coding Week project. My original contributions included data preparation, exploratory notebooks, model experiments, figures and documentation. This edition reimplements the experimental pipeline and creates a dashboard from the public source dataset to make the evidence reproducible and its limitations explicit.


[Open the Django inference experiment](https://obesity-risk-estimation.vercel.app/) | [Open the interactive research dashboard](https://justeogodja.github.io/Obesity-Risk-Estimation/)

![Research dashboard](docs/dashboard.webp)

## Results

The task is **classification of existing dataset labels**, not prediction of future disease or clinical diagnosis. The dataset contains 2,111 observations and seven target classes. After removing 24 exact duplicates, the grouped holdout contains 418 records; 1,669 are used for training and four-fold model selection.

| Feature set | CV-selected model | Train CV macro F1 | Holdout macro F1 | Holdout accuracy |
| --- | --- | ---: | ---: | ---: |
| All 16 source features | Gradient boosting | 96.77% | 97.79% | 97.85% |
| Lifestyle / demographics (no measured weight or height) | Gradient boosting | 83.49% | 81.14% | 81.34% |
| Height, weight and derived BMI | Random forest | 96.93% | 96.86% | 96.89% |

The strongest model without height or weight achieves a notably lower score. This is the central result: anthropometric measurements explain much of the original classification performance. The benchmark uses a single holdout of the same partly synthetic dataset, so it cannot establish external or clinical validity.

The dashboard shows the dummy baseline, logistic regression, random forest and gradient boosting on each feature set, cross-validation and test macro F1, feature permutation importance and class-level confusion matrices. The selected model is determined by training CV, not by the holdout.

## Reproduce locally

Python 3.11–3.13. No API keys, accounts, GPU or cloud services.

```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install . -r django_app/requirements.txt
python -m obesity_lab.benchmark
python -m unittest discover -s tests -v
python -m http.server 8000 --bind 127.0.0.1 --directory web
```

Open <http://127.0.0.1:8000>. The report is generated locally and checked into the repository to allow review without rerunning training. The dashboard does not collect personal data, offer individual predictions or transmit requests to a service. A separate Django experiment runs two real fitted classifiers on predefined fictional profiles only. It returns class-score comparisons, not personal diagnoses.


## Django inference experiment

The independently written [Django app](django_app/README.md) restores the original experiment flow: overview, choose a fictional scenario, run a classifier, inspect the seven normalized class scores, compare the feature-set variant, and review methods and limitations. It contains no original team code, trained artifacts, interface assets or personal records. Only the independently selected models are fitted on the benchmark training set and exported to portable numeric trees; Python inference is evaluated against scikit-learn across all 418 holdout records and three predefined scenarios. See `tools/export_demo_models.py` for the parity test. The online runtime does not need a training package or ML API. No health diagnosis or personalised prediction is supported.
## Architecture

```text
data/                  Official UCI CSV and attribution
src/obesity_lab/        Schema checks, grouped splits, sklearn pipelines, evaluation
tests/                 Dataset integrity, leakage guards, report and Django checks
django_app/            Stateless Django experiment and portable inference
tools/                 Model export and held-out inference parity verification
web/                   Accessible interactive dashboard and benchmark JSON
docs/                  Experiment audit and limitations
.github/workflows/      Isolated CI reproduction and tests
```

```mermaid
flowchart LR
  A[UCI CSV] --> B[Schema + exact dedup]
  B --> C[Grouped train / holdout split]
  C --> D[Training folds]
  D --> E[Pipeline preprocessing + models]
  E --> F[Select by mean macro F1]
  F --> G[Holdout evaluation]
  C --> G
  G --> H[Report JSON]
  H --> I[Dashboard]
```

See [methodology audit](docs/methodology.md), [model card](docs/model-card.md), and [data provenance](data/README.md).

## Acknowledgments

The original project was developed collectively. The full history remains in [Coding_week](https://github.com/OrensObenas/Coding_week), including contributions by OrensObenas, JusteOgodja, twnny-carine, Sam84-TECH and salahou-dine. My commit history is available in [my fork](https://github.com/JusteOgodja/Coding_week). This independent edition does not reuse the group's source code, trained model artifacts, screenshots or notebooks. The publicly licensed UCI data is cited separately.

**Educational/research artifact only. Not a medical device or clinical recommendation.**
