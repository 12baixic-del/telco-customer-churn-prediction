# 电信客户流失预测

**Telco Customer Churn Prediction** · [English overview](README.en.md)

GitHub 仓库：[telco-customer-churn-prediction](https://github.com/12baixic-del/telco-customer-churn-prediction)。

在客服触达名额有限时，如何覆盖更多可能流失的客户？本项目用 IBM 电信示例数据量化合同、在网时长和费用与流失的关联，比较四种预测模型，并用触达成本情景和随机试验设计支持留存决策。

**7,043 名客户 · 1,869 名流失 · 26.54% 流失率**（95% Wilson CI 25.52%–27.58%）

[数据字典](DATA_DICTIONARY.md) · [统计与建模报告](MODEL_REPORT.md) · [业务报告](BUSINESS_REPORT.md) · [静态页面源码](docs/index.html)

## 关键发现

- 合同流失率为 Month-to-month 42.71%（1,655/3,875）、One year 11.27%（166/1,473）、Two year 2.83%（48/1,695）。Pearson χ² = 1184.597，Cramér’s V = 0.410。
- Welch 检验显示，流失组平均在网时长约少 19.59 个月，月费用高 13.18 个账单单位。报告同时展示置信区间、Mann–Whitney U、调整 OR 与多重校正。
- **XGBoost** 由验证集 AP 选出。测试集按风险触达前 20% 客户（282 人），覆盖 48.4% 的真实流失者，Lift 2.42。这是离线风险排序结果。

![流失构成、合同分组和在网时长](reports/figures/01_churn_overview.png)

## 实验设计与测试结果

Python、pandas、SQLite、SciPy、statsmodels、scikit-learn、imbalanced-learn、XGBoost、Matplotlib。按标签分层拆分训练 / 验证 / 测试为 4,225 / 1,409 / 1,409。训练内 5 折交叉验证和超参搜索比较原始、权重和折内随机过采样。验证集选择模型、校准和阈值，冻结后对测试集做最终评估。以流失为正类；PR-AUC 用 Average Precision（AP）估算。

| 模型 | Accuracy | Precision | Recall | F1 | ROC-AUC | AP | Brier | TN/FP/FN/TP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dummy Baseline | 0.7346 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.2654 | 0.1950 | 1035/0/374/0 |
| Logistic Regression | 0.7736 | 0.5626 | 0.6604 | 0.6076 | 0.8321 | 0.6224 | 0.1415 | 843/192/127/247 |
| Random Forest | 0.7750 | 0.5610 | 0.7005 | 0.6231 | 0.8325 | 0.6272 | 0.1410 | 830/205/112/262 |
| XGBoost | 0.7771 | 0.5721 | 0.6364 | 0.6025 | 0.8375 | 0.6470 | 0.1389 | 857/178/136/238 |

![训练交叉验证与测试集模型 AP 对比](reports/figures/09_model_comparison.png)

[ROC / PR / 概率可靠性](reports/figures/03_model_evaluation_curves.png) · [TreeSHAP Summary](reports/figures/10_shap_summary.png) · [风险层与阈值](reports/figures/11_risk_and_threshold.png)

## 本地复现

在项目根目录和已激活的 Python 3.13 虚拟环境执行。完整复现前，请按[数据获取和校验说明](DATA_DICTIONARY.md#获取和校验数据)自行获取 IBM 示例 CSV，并保存到 `data/raw/Telco-Customer-Churn.csv`。

```bash
python -m pip install -r requirements.txt
python scripts/run_pipeline.py
python scripts/build_site.py
python -m unittest discover -s tests -v
python -m http.server 8765 --bind 127.0.0.1 --directory docs
```

浏览 [本地展示页](http://127.0.0.1:8765/)。流水线将汇总数据和图表写到 `reports/`，页面产物位于 `docs/`。静态页面与 [Notebook](notebooks/01_telco_churn.ipynb) 的已保存汇总输出可直接浏览。未准备本地 CSV 时，自动化测试会跳过五项依赖该文件的用例。

## 商业应用与局限

结合短在网期、网络服务与账单特征开展服务诊断。将高风险客户纳入随机对照试点，测量实际流失、增量毛利、投诉与组间差异。示例数据缺少可用的时间切片和干预记录。观察性关联、模型贡献和挽留措施的因果效果需要分别验证。成本与收益均属于假设情景。


## License

MIT 许可证仅适用于本仓库中有权按 MIT 授权的项目代码，见 LICENSE 文件。数据集的原有授权、来源和使用限制保持不变：原始 CSV 不随本仓库上传，CSV 未见独立数据许可声明，数据的使用与再分发权限需依据适用的数据条款核实。
