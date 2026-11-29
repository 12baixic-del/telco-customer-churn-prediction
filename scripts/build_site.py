"""用离线实验结果生成 GitHub Pages 静态页面。"""

import csv
import json
import shutil
from html import escape
from pathlib import Path
from string import Template

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
SITE = ROOT / "docs"
FIGURES = {
    "01_churn_overview.png": "客户构成、合同与在网时长",
    "07_statistical_results.png": "数值分布、服务与支付方式及关联效应量",
    "08_welch_intervals.png": "流失组与留存组的均值差和 95% 置信区间",
    "09_model_comparison.png": "训练交叉验证与测试集 AP",
    "03_model_evaluation_curves.png": "ROC、Precision–Recall 和可靠性曲线",
    "04_confusion_and_topk.png": "主模型混淆矩阵和触达覆盖率",
    "10_shap_summary.png": "XGBoost 原始预测的 TreeSHAP 分布",
    "11_risk_and_threshold.png": "测试集风险分层与验证集成本情景",
}


def read(name):
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def row(cells):
    return "<tr>" + "".join(f"<td>{escape(str(cell))}</td>" for cell in cells) + "</tr>"


def figure(name):
    caption = FIGURES[name]
    return (f'<figure><a href="assets/{name}"><img src="assets/{name}" '
            f'alt="{caption}" loading="lazy"></a><figcaption>{caption}</figcaption></figure>')


def build_site():
    eda = read("eda_stats_summary.json")
    cv = read("model_cv_summary.json")
    biz = read("business_scenarios.json")
    explain = read("explainability_summary.json")
    overall = eda["overall"]
    contract = next(x for x in eda["categorical_tests"] if x["feature"] == "Contract")
    with (REPORTS / "model_comparison.csv").open(encoding="utf-8", newline="") as stream:
        metrics = list(csv.DictReader(stream))
    cv_rows = {record["model"]: record for record in cv["cv_summary"]}
    model_rows = []
    for record in metrics:
        name = record["model"]
        train = cv_rows[name]
        model_rows.append(row([
            name, f'{train["cv_pr_auc_mean"]:.3f} ± {train["cv_pr_auc_std"]:.3f}',
            *(f"{float(record[key]):.3f}" for key in ("pr_auc", "roc_auc", "recall", "f1", "brier_score")),
        ]))
    tiers = "".join(row([r["risk_tier"], r["customers"], f'{r["actual_churn_rate"]:.1%}'])
                    for r in biz["risk_tiers"])
    welch = "".join(row([r["feature"], f'{r["difference"]:+.2f}',
                         f'[{r["ci_low"]:+.2f}, {r["ci_high"]:+.2f}]',
                         f'{r["p_value"]:.2e}', f'{r["cohen_d"]:+.2f}'])
                    for r in eda["welch_tests"])
    drivers = "、".join(f'{escape(x["feature"])} ({x["mean_abs_shap"]:.3f})'
                       for x in explain["xgboost_treeshap"]["raw_feature_shap"][:3])
    asset_dir = SITE / "assets"
    asset_dir.mkdir(exist_ok=True)
    for name in FIGURES:
        shutil.copyfile(REPORTS / "figures" / name, asset_dir / name)
    html = Template((ROOT / "scripts" / "site_template.html").read_text(encoding="utf-8"))
    rendered = html.substitute(
        customers=f'{overall["customers"]:,}', churned=f'{overall["churned"]:,}',
        rate=f'{overall["churn_rate"]:.2%}', rate_ci=f'{overall["ci_low"]:.2%}–{overall["ci_high"]:.2%}',
        chi2=f'{contract["chi2"]:.2f}', chi2_p=f'{contract["p_value"]:.2e}',
        cramers=f'{contract["cramers_v"]:.3f}', welch=welch, models="".join(model_rows),
        selected=escape(cv["selected_model"]), tests=f'{cv["split"]["test"]["n"]:,}',
        drivers=drivers, tiers=tiers,
        cost_threshold=f'{biz["validation_cost_choice"]["threshold"]:.2f}',
        test_contacts=biz["test_cost_at_frozen_threshold"]["contacts"],
        test_missed=biz["test_cost_at_frozen_threshold"]["missed"],
        **{f"chart{i}": figure(name) for i, name in enumerate(FIGURES, 1)},
    )
    (SITE / "index.html").write_text(rendered, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    build_site()
