"""运行可复现的电信客户流失预测实验。"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.business_value import run_business_scenarios
from src.config import FIGURES_DIR, REPORTS_DIR
from src.data_prep import load_and_clean_data, split_train_valid_test
from src.decisions import choose_cost_threshold, cost_curve, subgroup_metrics
from src.eda_analysis import run_full_eda
from src.explainability import run_explainability, compute_raw_permutation_importance
from src.inference import adjusted_odds_ratios, numeric_profile, sql_audit, welch_tests
from src.modeling import evaluate_candidates, evaluate_threshold_sensitivity, fit_candidates
from src.portfolio_plots import plot_model_summary, plot_risk_and_cost, plot_statistics
from src.visualization import (
    plot_budget_scenarios, plot_churn_overview, plot_confusion_and_topk,
    plot_cross_segments, plot_explainability, plot_model_curves,
)


def save(data, name):
    (REPORTS_DIR / name).write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8",
    )


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df, audit = load_and_clean_data(save_processed=False)
    eda = run_full_eda(df)
    eda.update(data_audit=audit, sql=sql_audit(df), welch_tests=welch_tests(df),
               adjusted_logistic=adjusted_odds_ratios(df), numeric_profile=numeric_profile(df))
    save(eda, "eda_stats_summary.json")
    print(f"清洗、独立 SQL、EDA 和统计推断完成。样本量 {len(df):,}", flush=True)

    X_train, X_valid, X_test, y_train, y_valid, y_test = split_train_valid_test(df)
    candidates, selected, cv, ablation = fit_candidates(X_train, y_train, X_valid, y_valid)
    spec = candidates[selected]
    threshold = spec["threshold"]
    valid_cost = choose_cost_threshold(y_valid.to_numpy(), spec["valid_prob"])
    print(f"已冻结主模型 {selected}、验证 AP {spec['valid_ap']:.4f}、F1 阈值 {threshold:.4f}", flush=True)

    result = evaluate_candidates(candidates, X_test, y_test)
    metrics = result["metrics_df"]
    metrics.to_csv(REPORTS_DIR / "model_comparison.csv")
    save(dict(selected_model=selected, cv_summary=cv, imbalance_ablation=ablation,
              split={k: dict(n=len(y), churned=int(y.sum())) for k, y in
                     (("train", y_train), ("validation", y_valid), ("test", y_test))},
              threshold_sensitivity={
                  name: evaluate_threshold_sensitivity(y_valid, setup["valid_prob"])
                  for name, setup in candidates.items() if name != "Dummy Baseline"
              },
              **{k: result[k] for k in ("calibration_summary", "calibration_curves", "bootstrap_cis", "topk_results")}),
         "model_cv_summary.json")
    print(metrics.round(4).to_string(), flush=True)

    raw_models = {name: setup["raw"] for name, setup in candidates.items()}
    explanations = run_explainability(raw_models, X_test, y_test, FIGURES_DIR)
    explanations["selected_model_permutation"] = dict(
        model=selected, features=compute_raw_permutation_importance(spec["final"], X_test, y_test),
    )
    save(explanations, "explainability_summary.json")

    prob = result["test_probs"][selected]
    biz = run_business_scenarios(X_test, y_test, selected, prob)
    contact = prob >= valid_cost["threshold"]
    missed = int((~contact & y_test.eq(1).to_numpy()).sum())
    biz.update(validation_cost_curve=cost_curve(y_valid.to_numpy(), spec["valid_prob"]),
               validation_cost_choice=valid_cost,
               test_cost_at_frozen_threshold=dict(contacts=int(contact.sum()), missed=missed,
                                                  cost=int(20 * contact.sum() + 80 * missed)),
               subgroup_audit=subgroup_metrics(X_test, y_test.to_numpy(), prob, threshold))
    save(biz, "business_scenarios.json")

    plot_churn_overview(eda)
    plot_cross_segments(eda)
    plot_model_curves(y_test, result["test_probs"], result["calibration_curves"])
    plot_confusion_and_topk(y_test, selected, prob, threshold, result["topk_results"][selected])
    plot_explainability(explanations)
    plot_budget_scenarios(biz)
    plot_statistics(df, eda, FIGURES_DIR)
    plot_model_summary(metrics, cv, FIGURES_DIR)
    plot_risk_and_cost(biz, FIGURES_DIR)
    print("模型归因、情景与图表已生成。", flush=True)


if __name__ == "__main__":
    main()
