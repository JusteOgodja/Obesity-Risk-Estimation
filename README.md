# Obesity Risk Estimation

**Leakage-aware classification benchmark · Python, scikit-learn, interactive research dashboard**

An independent continuation of a collaborative Coding Week project. My original contributions included data preparation, exploratory notebooks, model experiments, figures and documentation. This edition reimplements the experimental pipeline and creates a dashboard from the public source dataset to make the evidence reproducible and its limitations explicit.


[Open the interactive research dashboard](https://justeogodja.github.io/Obesity-Risk-Estimation/)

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
python -m pip install .
python -m obesity_lab.benchmark
python -m unittest discover -s tests -v
python -m http.server 8000 --bind 127.0.0.1 --directory web
```

Open <http://127.0.0.1:8000>. The report is generated locally and checked into the repository to allow review without rerunning training. The frontend does not collect personal data, offer individual predictions or transmit requests to a service.

## Architecture

```text
data/                  Official UCI CSV and attribution
src/obesity_lab/        Schema checks, grouped splits, sklearn pipelines, evaluation
tests/                 Dataset integrity, leakage guards and report consistency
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
