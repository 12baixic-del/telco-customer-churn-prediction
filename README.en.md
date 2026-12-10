# Telco Customer Churn Prediction

[中文说明](README.md) · [Live demo](https://12baixic-del.github.io/telco-customer-churn-prediction/)

If a support team can contact only one in five customers, how many customers who will churn can it reach? I used IBM's sample dataset to compare four ways to rank customer risk. I also checked which customer groups had higher observed churn and set out how to test an outreach policy.

## What the held-out test showed

- **XGBoost achieved an average precision (AP) of 0.6470**, compared with 0.6272 for random forest and 0.6224 for logistic regression. Churn accounted for 26.54% of the sample. AP measures how well a ranking concentrates positive cases near the top, where the team would start calling.
- Contacting the 282 highest-scored customers in the test set would cover **48.4%** of observed churn cases, a lift of **2.42** against random selection.

[Model results](reports/model_comparison.csv) · [Model and statistical report](MODEL_REPORT.md)

## Choices that affect the result

I kept a stratified 60/20/20 split. Five-fold cross-validation within the training split tuned the models by AP. I used the validation split to choose the model, calibration and thresholds, then evaluated those choices on the test split. The statistical analysis reports effect sizes and uncertainty separately from the prediction task.

The sample lacks usable dates for testing on a later period, and it records no outreach outcomes. A retention pilot would need a control group to estimate how many customers the calls actually retain. The [business report](BUSINESS_REPORT.md) treats costs and returns as scenario assumptions.

## Reproduce locally

Use an activated Python 3.13 virtual environment. To rerun the pipeline, obtain the CSV from IBM under the applicable terms, save it as `data/raw/Telco-Customer-Churn.csv`, and verify its normalized SHA-256. [IBM sample data](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv) · [Data dictionary and verification](DATA_DICTIONARY.md#获取和校验数据)

```bash
python -m pip install -r requirements.txt
python scripts/run_pipeline.py
python scripts/build_site.py
python -m unittest discover -s tests -v
python -m http.server 8765 --bind 127.0.0.1 --directory docs
```

Open [the local project site](http://127.0.0.1:8765/). The repository includes aggregate results and figures. The source and cleaned row-level CSVs remain local. The test suite skips five dataset-dependent tests when the CSV is absent.

## License

The [MIT license](LICENSE) applies to project code eligible for MIT licensing. The source data is subject to its own terms. [Data source and terms](DATA_DICTIONARY.md)
