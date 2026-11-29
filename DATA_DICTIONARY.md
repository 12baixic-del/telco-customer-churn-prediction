# 电信客户流失预测｜数据字典

IBM Telco Customer Churn 示例 CSV 含 7,043 条客户记录、21 列。交付文件提供聚合统计、模型评估和图表。原始 CSV 与清洗后的行级 CSV 仅在本地保留。

[IBM 上游项目](https://github.com/IBM/telco-customer-churn-on-icp4d#license)的代码示例使用 Apache-2.0，附有[上游许可文本](data/raw/IBM-LICENSE.txt)。CSV 未见独立数据许可声明。数据的使用与再分发权限需依据适用的数据条款核实，项目代码的许可范围也应单独确认。

## 获取和校验数据

1. 在 [IBM 官方源文件页面](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv)查阅适用条款。确认有权获取和本地使用后，使用页面的下载按钮保存原文件至 `data/raw/Telco-Customer-Churn.csv`。如页面要求登录或确认条款，请先完成上游流程。
2. 在项目根目录运行下面的校验命令。校验仅统一 Windows CRLF 与 LF 换行，源文件保留原样。

   ```bash
   python -c "from pathlib import Path; from hashlib import sha256; print(sha256(Path('data/raw/Telco-Customer-Churn.csv').read_bytes().replace(b'\r\n', b'\n')).hexdigest())"
   ```

   预期 SHA-256 为 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`。如不同，请核对下载内容与来源，再执行[复现实验](README.md#本地复现)。

## 字段说明

| 字段 | 含义 | 类型与取值 |
| --- | --- | --- |
| customerID | 样例客户标识 | 字符串，校验唯一性后排除建模 |
| gender | 数据记录的性别类别 | Female / Male |
| SeniorCitizen | 年长客户标记 | 0 / 1，建模作为类别 |
| Partner | 是否有伴侣 | Yes / No |
| Dependents | 是否有受抚养人 | Yes / No |
| tenure | 在网时长 | 月，非负整数 |
| PhoneService | 是否使用电话服务 | Yes / No |
| MultipleLines | 是否使用多条电话线路 | Yes / No / No phone service |
| InternetService | 网络服务类型 | DSL / Fiber optic / No |
| OnlineSecurity | 在线安全服务 | Yes / No / No internet service |
| OnlineBackup | 在线备份 | Yes / No / No internet service |
| DeviceProtection | 设备保护 | Yes / No / No internet service |
| TechSupport | 技术支持 | Yes / No / No internet service |
| StreamingTV | 电视串流 | Yes / No / No internet service |
| StreamingMovies | 电影串流 | Yes / No / No internet service |
| Contract | 合同类型 | Month-to-month / One year / Two year |
| PaperlessBilling | 是否启用电子账单 | Yes / No |
| PaymentMethod | 支付方式 | Electronic check / Mailed check / Bank transfer (automatic) / Credit card (automatic) |
| MonthlyCharges | 月费用 | 连续数值，账单金额单位 |
| TotalCharges | 累计费用 | 连续数值，原始空白转为缺失 |
| Churn | 流失标签 | Yes / No，正类为 Yes |

前后空白统一清理。服务缺失状态是产品结构信息，保留 `No internet service` 和 `No phone service`。累计费用的 11 个空白均出现在在网 0 月的客户。描述统计对累计费用使用有效样本，保留全部客户做合同和流失分析。训练流水线以训练折中位数填充费用缺失。IQR 用于筛查合法极端值，二元年龄标志用域检查。原始文件只读。
