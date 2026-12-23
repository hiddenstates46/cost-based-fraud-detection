# Cost-Based Credit Card Fraud Detection
 
Picks the fraud model and decision threshold by monetary cost instead of accuracy or a default 0.5.
 
**Selected model: XGBoost + SMOTE.** On the test set it reaches 0.861 PR-AUC, 83.7% recall and 87.2% precision, and cuts cost from €10,644.93 (no model) to €2,079.98, an 80.5% reduction.
 
## Dataset
 
[Kaggle: Credit Card Fraud Detection (ULB)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
 
- 284,807 transactions, 492 frauds (0.17%)
- `V1`–`V28` are anonymised PCA components, plus `Time`, `Amount`, `Class`
- No missing values; 1,081 duplicate rows are retained
 
## Method
 
1. Stratified 60/20/20 train/validation/test split
2. `Time` and `Amount` scaled, with the scaler fitted on train only
3. SMOTE and random undersampling, applied to train only
4. Logistic Regression, Random Forest and XGBoost, each with both resampling methods
5. Model and threshold chosen on validation cost, then applied unchanged to test
 
## Cost Model
 
- Missed fraud (FN): the transaction amount is lost
- False alert (FP): fixed review cost, base case €5
- Correct alerts are assumed to cost nothing
 
## Results (review cost €5, sorted by validation cost)
 
| Model | Val PR-AUC | Test PR-AUC | Threshold | Recall | Precision | FP | FN | Val cost (€) | Test cost (€) |
|---|---|---|---|---|---|---|---|---|---|
| **XGB SMOTE** | 0.805 | 0.861 | 0.872 | 0.837 | 0.872 | 12 | 16 | 2,912.91 | 2,079.98 |
| RF SMOTE | 0.802 | 0.851 | 0.470 | 0.837 | 0.845 | 15 | 16 | 2,934.46 | 2,097.77 |
| RF Under | 0.702 | 0.719 | 0.930 | 0.806 | 0.823 | 17 | 19 | 3,191.32 | 2,395.54 |
| LR SMOTE | 0.674 | 0.724 | ~1.000 | 0.837 | 0.683 | 38 | 16 | 3,357.31 | 2,023.72 |
| XGB Under | 0.533 | 0.611 | 0.999 | 0.786 | 0.538 | 66 | 21 | 3,459.35 | 5,102.69 |
| LR Under | 0.486 | 0.563 | ~1.000 | 0.847 | 0.407 | 121 | 15 | 3,968.06 | 2,437.72 |
 
LR SMOTE has a slightly lower test cost, but selection uses validation only.
 
## Sensitivity to Review Cost (XGB SMOTE, test set)
 
| Review cost (€) | Threshold | Recall | Precision | FP | FN | Cost (€) | Cost at 0.5 (€) | Saving |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.004 | 0.898 | 0.147 | 512 | 10 | 1,806.71 | 2,045.98 | 11.7% |
| 5 | 0.872 | 0.837 | 0.872 | 12 | 16 | 2,079.98 | 2,153.98 | 3.4% |
| 25 | 0.872 | 0.837 | 0.872 | 12 | 16 | 2,319.98 | 2,693.98 | 13.9% |
 
## Exploratory: K-Means
 
With k=2, the small test-set cluster has a 76.7% fraud rate (446x enrichment) but captures only 34% of frauds. It was fitted on SMOTE-balanced data, so labels influenced the fit. It is not a detector.
 
## Limitations
 
- Random split, not time-based
- Single split, no cross-validation; the top two models are very close
- No hyperparameter tuning
- Only 98–99 frauds each in validation and test
 
