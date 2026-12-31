\# Model comparison (synthetic data)



Fit: Jan to Sep 2019. Validation: Oct to Dec 2019.

Recall and precision are measured at a 1% false-positive rate.



| Model | PR-AUC | Recall | Precision |

|---|---|---|---|

| Logistic Regression | 0.595 | 0.754 | 0.279 |

| Random Forest | 0.941 | 0.976 | 0.334 |

| XGBoost | 0.962 | 0.990 | 0.337 |

| XGBoost + class weights | 0.967 | 0.990 | 0.337 |

| XGBoost + SMOTE | 0.963 | 0.985 | 0.336 |

| XGBoost + class weights + Isolation Forest | 0.966 | 0.989 | 0.337 |



Chosen: XGBoost with class weights. Isolation Forest was not kept.



\## Hyperparameter tuning



Random search: 20 trials, including the current settings. Best PR-AUC 0.9712 against 0.9669.

The gain (0.004) was below the 0.005 margin set beforehand, so the settings were not changed.

All trials: tuning\_results.csv.

