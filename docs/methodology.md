# Methodology audit

## Historical baseline

The original collective notebook [Notebook/Final.ipynb at 2db813d](https://github.com/OrensObenas/Coding_week/blob/2db813d0dbe5219f8928232daf3291f1e53dcaf8/Notebook/Final.ipynb) fits categorical encoders, applies SMOTE to the whole dataset, scales the resampled features, and only then splits training/testing. The generated samples and preprocessing statistics can therefore carry information across the purported holdout; the historical scores are not a clean out-of-sample estimate. Integer encoding nominal categories followed by ordinary SMOTE can also produce artificial fractional category codes. Removing age outliers or observations over 50 without a defined target population is another source of selection bias. This audit concerns the method rather than an individual contributor.

## Revised protocol

- Official UCI dataset (SHA-256 pinned in code); reject missing fields or unexpected labels. Keep all ages and remove 24 exact duplicate rows only.
- Group by exact values of all inputs except weight and height, then use the first shuffled stratified group split of five folds (seed 42) as holdout. Both full and reduced experiments share that split. Identical lifestyle input groups cannot span partitions. The UCI release does not identify source participants or synthetic progenitors, so nearby synthetic relatives may still cross partitions.
- On the training rows, four stratified group folds, seed 43. One-hot encode nominal categories, standardize numeric features inside the estimator pipeline. No extra SMOTE because the distributed dataset is already substantially synthetic and relatively balanced.
- Compare fixed candidate models: dummy prior, balanced logistic regression, balanced random forest, histogram gradient boosting. Select per track by training mean macro F1, then fit on the entire training set. Report all candidate scores on the fixed holdout for transparency, not additional model shopping.
- Accuracy, balanced accuracy, macro F1 and log loss; class-level confusion matrices. Permutation importance for selected model with five shuffles on holdout: descriptive, not causal.
- Compare 16 original features, 14 without height/weight, and height/weight plus derived BMI. BMI is computed deterministically from the two measurements; variable removal is not a claim of causal independence.
- Results JSON records data hash, dependency versions, seeds, dataset sizes, group counts, model selection, and aggregate evaluation. No raw personal health information is requested by the app.

## Caveats

The 77% synthetic fraction reported by UCI and shared origin of synthetic samples mean that even grouped validation may overestimate generalization. Known labels describe current weight categories rather than future outcomes. The feature ablation is particularly important here; strong performance from height and weight alone is not evidence that behavioural data can predict future obesity. No independent hospital, clinical or population cohort is evaluated. No fairness or calibration guarantees follow from aggregate scores. The dataset includes self-reported measurements from three Latin American countries; it cannot establish broad applicability.
