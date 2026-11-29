"""用于静态展示的补充统计、建模与业务图表。"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from .visualization import _apply_style, PALETTE_PRIMARY, PALETTE_ACCENT, PALETTE_TEAL


def save(fig, folder, filename):
    fig.tight_layout()
    fig.savefig(folder / filename, dpi=135, bbox_inches="tight")
    plt.close(fig)


def plot_statistics(df, eda, folder):
    _apply_style()
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, field in zip(axes[0], ["tenure", "MonthlyCharges", "TotalCharges"]):
        values = df[field].dropna()
        bins = np.linspace(values.min(), values.max(), 24)
        for group, color in [("No", PALETTE_PRIMARY), ("Yes", PALETTE_ACCENT)]:
            series = df.loc[df.Churn.eq(group), field].dropna()
            ax.hist(series, bins=bins, weights=np.ones(len(series)) / len(series), histtype="step",
                    linewidth=2, color=color, label=f"Churn: {group}")
        ax.set(xlabel=field, ylabel="Share within outcome")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0, 0].legend()
    categorical = {row["feature"]: row for row in eda["categorical_tests"]}
    for ax, feature in zip(axes[1, :2], ("InternetService", "PaymentMethod")):
        groups = pd.DataFrame(categorical[feature]["groups"]).iloc[::-1]
        rates = groups["churn_rate"]
        ax.barh(groups[feature], rates, color=PALETTE_TEAL,
                xerr=[rates - groups.ci_low, groups.ci_high - rates], capsize=3)
        ax.set(xlabel="Churn rate (95% Wilson CI)", title=feature)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
    effects = pd.DataFrame(eda["categorical_tests"]).iloc[::-1]
    axes[1, 2].barh(effects.feature, effects.cramers_v, color=PALETTE_PRIMARY)
    axes[1, 2].set(xlabel="Cramer's V", title="Association with churn")
    save(fig, folder, "07_statistical_results.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3))
    for ax, row, unit in zip(axes, eda["welch_tests"], ("months", "billing units")):
        diff = row["difference"]
        ax.errorbar(diff, 0, xerr=[[diff - row["ci_low"]], [row["ci_high"] - diff]],
                    fmt="o", color=PALETTE_PRIMARY, capsize=5)
        ax.set(yticks=[], xlabel=f"Churned minus retained ({unit})", title=row["feature"])
        ax.text(0.5, 0.83, f"95% CI [{row['ci_low']:.2f}, {row['ci_high']:.2f}]",
                transform=ax.transAxes, ha="center")
    save(fig, folder, "08_welch_intervals.png")


def plot_model_summary(metrics, cv, folder):
    _apply_style()
    names = list(metrics.index)
    pos = np.arange(len(names))
    cv = pd.DataFrame(cv).set_index("model").loc[names]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.barh(pos - 0.18, cv.cv_pr_auc_mean, xerr=cv.cv_pr_auc_std, height=0.33,
            label="Training CV AP ± SD", color=PALETTE_TEAL, capsize=3)
    ax.barh(pos + 0.18, metrics.pr_auc, height=0.33, label="Test AP", color=PALETTE_PRIMARY)
    ax.set(yticks=pos, yticklabels=names, xlim=(0, 1), xlabel="Average precision")
    ax.legend(loc="lower right")
    save(fig, folder, "09_model_comparison.png")


def plot_shap_summary(values, encoded, names, folder):
    """按贡献值分箱堆叠散点。颜色表示字段自身取值分位。"""
    _apply_style()
    features = np.argsort(np.abs(values).mean(axis=0))[-12:]
    fig, ax = plt.subplots(figsize=(9, 5.8))
    for row, col in enumerate(features):
        contribution = values[:, col]
        bins = np.floor((contribution - contribution.min()) / max(np.ptp(contribution), 1e-12) * 70)
        jitter = np.zeros(len(bins))
        for bucket in np.unique(bins):
            mask = bins == bucket
            jitter[mask] = np.linspace(-0.27, 0.27, mask.sum()) if mask.sum() > 1 else 0
        scaled = pd.Series(encoded[:, col]).rank(pct=True).to_numpy()
        dots = ax.scatter(contribution, row + jitter, c=scaled, cmap="coolwarm", s=8,
                          alpha=0.65, vmin=0, vmax=1, edgecolors="none")
    ax.axvline(0, color="#97a5ae", lw=1)
    ax.set(yticks=range(len(features)), yticklabels=[names[j].split("__", 1)[-1] for j in features],
           xlabel="TreeSHAP contribution to raw log-odds", title="XGBoost SHAP summary")
    fig.colorbar(dots, ax=ax, ticks=[0, 1], label="Encoded feature value rank")
    save(fig, folder, "10_shap_summary.png")


def plot_risk_and_cost(biz, folder):
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    tiers = pd.DataFrame(biz["risk_tiers"]).iloc[::-1]
    tick_labels = [f"{label}\n(n={n})" for label, n in zip(tiers.risk_tier, tiers.customers)]
    axes[0].bar(range(len(tiers)), tiers.actual_churn_rate, color=PALETTE_PRIMARY)
    axes[0].set(xticks=range(len(tiers)), xticklabels=tick_labels, ylabel="Observed test churn",
                ylim=(0, 1), title="Fixed probability bands")
    axes[0].tick_params(axis="x", labelrotation=12, labelsize=8)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    curve = pd.DataFrame(biz["validation_cost_curve"])
    axes[1].plot(curve.threshold, curve.cost, color=PALETTE_PRIMARY, label="Validation scenario cost")
    axes[1].axvline(biz["validation_cost_choice"]["threshold"], color=PALETTE_ACCENT,
                    linestyle="--", label="Frozen cost threshold")
    axes[1].set(xlabel="Score threshold", ylabel="Assumed cost units", title="Contact 20 / missed 80")
    axes[1].legend()
    save(fig, folder, "11_risk_and_threshold.png")
