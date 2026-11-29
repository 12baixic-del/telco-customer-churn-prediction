# Telco Customer Churn Prediction

GitHub repository: [telco-customer-churn-prediction](https://github.com/12baixic-del/telco-customer-churn-prediction).

This portfolio project uses the IBM sample dataset to quantify associations with customer churn, estimate churn risk, and evaluate how outreach capacity changes the coverage of at-risk customers.

The workflow covers data quality, independent SQLite summaries, Pearson’s chi-square with Cramér’s V, Welch’s t-tests with confidence intervals, Mann–Whitney U, and a separate adjusted logistic model for odds ratios. Predictive candidates include a class-prior baseline, logistic regression, random forest, and XGBoost. A stratified 60/20/20 split and seed 42 define training, validation, and test data. Five-fold training CV tunes models by Average Precision (AP). Validation determines the model, probability calibration, and thresholds. The test set estimates performance under those frozen choices.

See the [measured results](reports/model_comparison.csv), [methodology and inference](MODEL_REPORT.md), [business recommendations](BUSINESS_REPORT.md), and [dataset dictionary](DATA_DICTIONARY.md). Model explanations include adjusted odds ratios, permutation importance and TreeSHAP for raw XGBoost predictions. Business costs and retention outcomes are illustrative. The sample lacks timestamps suitable for a prospective test and contains no intervention outcomes.

## Reproduce locally

For full reproduction, review the source terms, download the CSV from the [IBM sample data page](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv), and save it to `data/raw/Telco-Customer-Churn.csv`. Verify the normalized SHA-256 using the [data dictionary instructions](DATA_DICTIONARY.md#获取和校验数据). Then run these commands from the repository root in an activated Python 3.13 virtual environment:

```bash
python -m pip install -r requirements.txt
python scripts/run_pipeline.py
python scripts/build_site.py
python -m unittest discover -s tests -v
python -m http.server 8765 --bind 127.0.0.1 --directory docs
```

Open [the local project site](http://127.0.0.1:8765/). The portfolio snapshot contains aggregate results and figures. The source and cleaned row-level CSVs are local inputs and outputs. The site and saved notebook outputs can be viewed directly. Without the local CSV, the test suite skips five dataset-dependent tests.
