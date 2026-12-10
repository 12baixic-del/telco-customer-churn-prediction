# 电信客户流失预测

**Telco Customer Churn Prediction** · [English overview](README.en.md) · [在线演示](https://12baixic-del.github.io/telco-customer-churn-prediction/)

如果客服只能回访五分之一的客户，按流失风险排序能覆盖多少后来流失的人？我用 IBM 电信样例，把这个问题拆成两步：先看哪些客户特征与流失有关，再比较几种模型的排序效果。

## 测试集上发生了什么

在样本的 7,043 名客户中，1,869 名出现流失。按 XGBoost 的预测分数选测试集风险最高的 282 人，覆盖了 **48.4%** 的实际流失客户，是随机选取同等人数时预期覆盖率的 **2.42 倍**。

| 模型 | 测试集 AP | ROC-AUC |
| --- | ---: | ---: |
| Dummy Baseline | 0.2654 | 0.5000 |
| Logistic Regression | 0.6224 | 0.8321 |
| Random Forest | 0.6272 | 0.8325 |
| XGBoost | **0.6470** | **0.8375** |

AP 衡量风险排序能否把更多流失客户排在名单前面。合同分组也给出一个值得查的线索：按月签约客户的观察流失率为 42.71%，两年合同组为 2.83%。合同和流失的关联无法回答改签合同会带来多少影响。 [完整模型指标](reports/model_comparison.csv) · [统计与建模报告](MODEL_REPORT.md)

![训练交叉验证与测试集模型 AP 对比](reports/figures/09_model_comparison.png)

## 怎么做比较

先按标签分层，把数据拆成训练、验证和测试集。只在训练集做五折交叉验证和参数搜索，用验证集选模型、校准和阈值，再用测试集评估固定后的方案。统计检验提供效应量和置信区间，SHAP 用来查看哪些特征影响模型打分。 [风险层与阈值](reports/figures/11_risk_and_threshold.png) · [SHAP 图](reports/figures/10_shap_summary.png)

## 如果要用在回访里

风险排序可以帮助决定先联系谁。回答「回访能挽留多少人」需要在高风险客户中做随机对照试点，记录实际流失、增量毛利和投诉率。示例数据缺少可用的时间切片和干预记录，报告中的成本与收益按假设情景计算。 [业务报告](BUSINESS_REPORT.md)

## 本地复现

在项目根目录和已激活的 Python 3.13 虚拟环境中执行。完整复现前，请按数据字典自行获取并校验 IBM 示例 CSV，放到 `data/raw/Telco-Customer-Churn.csv`。 [数据获取和校验](DATA_DICTIONARY.md#获取和校验数据)

```bash
python -m pip install -r requirements.txt
python scripts/run_pipeline.py
python scripts/build_site.py
python -m unittest discover -s tests -v
python -m http.server 8765 --bind 127.0.0.1 --directory docs
```

汇总数据和图表写入 `reports/`，静态页面写入 `docs/`。没有本地 CSV 时，测试会跳过五项依赖该文件的用例。 [本地展示页](http://127.0.0.1:8765/) · [Notebook](notebooks/01_telco_churn.ipynb)

## 许可

[MIT 许可证](LICENSE)适用于本仓库中有权按 MIT 授权的代码。IBM 原始 CSV 留在本地。CSV 未见独立数据许可声明，使用和再分发需按适用条款核实。 [数据来源与许可](DATA_DICTIONARY.md)
