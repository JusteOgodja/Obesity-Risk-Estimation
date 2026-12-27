# Model card

**Intended use:** offline reproducibility, comparison and evaluation of multiclass classifiers for UCI dataset 544 in an educational research context. **Not intended:** diagnosing people, giving medical advice, screening patients, future risk prediction, insurance or employment decisions.

**Inputs:** numeric and categorical fields in UCI dataset. **Outputs:** seven dataset labels and aggregate evaluation metrics; interactive frontend is a benchmark explorer, not a patient assessment interface.

**Training:** 1,669 deduplicated observations; 4-fold group-aware training CV; no additional synthetic rows. **Evaluation:** 418 held-out observations from original release, grouped by reduced feature inputs. Model picks: histogram gradient boosting (all and lifestyle-only), random forest (body measurements). The source dataset is mostly synthetic; this is not external validation.

**Reliability:** only single-seed performance; no external cohort, causal analysis, calibration study or subgroup fairness analysis. An apparently high score with body measurements is expected in a weight-label classification task and cannot be interpreted as prognosis.

**Monitoring:** not deployed as a model service. CI verifies reproducibility, data integrity and report consistency. Re-evaluate if dependencies, source data or preprocessing change.
