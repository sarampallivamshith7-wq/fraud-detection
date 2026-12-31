\# Final test (fraudTest.csv, synthetic data)



Model: XGBoost with class weights and sigmoid calibration.

Threshold: 0.013, chosen with an assumed $5 review cost.



\- 555,719 transactions, 2,145 frauds.

\- PR-AUC 0.952, Brier score 0.000603.

\- 4,298 alerts: recall 0.972, precision 0.485.

\- Cost $31,456, against $1,133,325 with no model (assumes reviewed frauds are stopped).

