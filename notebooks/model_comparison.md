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

