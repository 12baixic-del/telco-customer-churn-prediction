"""训练、验证与独立测试评估。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as SamplingPipeline
from xgboost import XGBClassifier

from .config import RANDOM_STATE
from .data_prep import get_feature_groups


def build_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    """构建仅在训练集拟合的预处理 ColumnTransformer。"""
    num_cols, cat_cols = get_feature_groups(X_train)
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler()),
                ]),
                num_cols,
            ),
            (
                "cat",
                Pipeline([
                    ("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                cat_cols,
            ),
        ],
        remainder="drop",
    )


def select_f1_threshold(y_true: pd.Series, prob: np.ndarray) -> float:
    """在验证集上选择 F1 最大化分类阈值（禁止在测试集调用）。"""
    precision, recall, thresholds = precision_recall_curve(y_true, prob)
    if len(thresholds) == 0:
        return 0.5
    f1_scores = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.argmax(f1_scores))])


def bootstrap_metric_ci(
    y_true: np.ndarray,
    prob: np.ndarray,
    n_boot: int = 1000,
    seed: int = RANDOM_STATE,
) -> dict[str, dict[str, float]]:
    """对测试集预测概率进行分层 Bootstrap，计算 ROC-AUC 与 PR-AUC 的 95% CI。"""
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    roc_vals, pr_vals = [], []
    for _ in range(n_boot):
        s_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        s_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([s_pos, s_neg])
        y_b, p_b = y_true[idx], prob[idx]
        roc_vals.append(roc_auc_score(y_b, p_b))
        pr_vals.append(average_precision_score(y_b, p_b))
    return {
        "roc_auc": {
            "mean": float(np.mean(roc_vals)),
            "std": float(np.std(roc_vals)),
            "ci_low": float(np.quantile(roc_vals, 0.025)),
            "ci_high": float(np.quantile(roc_vals, 0.975)),
        },
        "pr_auc": {
            "mean": float(np.mean(pr_vals)),
            "std": float(np.std(pr_vals)),
            "ci_low": float(np.quantile(pr_vals, 0.025)),
            "ci_high": float(np.quantile(pr_vals, 0.975)),
        },
    }


def evaluate_topk(y_true: np.ndarray, prob: np.ndarray, top_fractions: tuple[float, ...] = (0.10, 0.15, 0.20, 0.30, 0.40)) -> list[dict[str, Any]]:
    """评估不同触达预算（Top-K 比例）下的精确率、召回率与 Lift。"""
    n = len(y_true)
    total_pos = int(y_true.sum())
    base_rate = float(total_pos / n) if n > 0 else 0.0
    order = np.argsort(-prob, kind="stable")
    rows = []
    for frac in top_fractions:
        k = max(1, int(round(n * frac)))
        sel = order[:k]
        tp = int(y_true[sel].sum())
        prec = float(tp / k)
        rec = float(tp / total_pos) if total_pos > 0 else 0.0
        lift = float(prec / base_rate) if base_rate > 0 else 0.0
        cutoff_prob = float(prob[sel[-1]])
        rows.append({
            "top_pct": int(round(frac * 100)),
            "k_customers": k,
            "tp_captured": tp,
            "fp_wasted": k - tp,
            "precision_at_k": prec,
            "recall_at_k": rec,
            "lift": lift,
            "prob_cutoff": cutoff_prob,
        })
    return rows


def evaluate_threshold_sensitivity(y_true: np.ndarray, prob: np.ndarray) -> list[dict[str, Any]]:
    """计算 0.10 ~ 0.80 阈值区间内的精确率、召回率、F1 与预计触达人数。"""
    rows = []
    for thr in np.round(np.arange(0.10, 0.81, 0.05), 2):
        pred = (prob >= thr).astype(int)
        rows.append({
            "threshold": float(thr),
            "contacted": int(pred.sum()),
            "contacted_pct": float(pred.mean()),
            "precision": float(precision_score(y_true, pred, zero_division=0)),
            "recall": float(recall_score(y_true, pred, zero_division=0)),
            "f1": float(f1_score(y_true, pred, zero_division=0)),
        })
    return rows


def model_searches(y_train):
    """固定小规模搜索网格。类别权重与重采样仅在训练阶段使用。"""
    ratio = float((y_train == 0).sum() / y_train.sum())
    return {
        "Dummy Baseline": (DummyClassifier(strategy="prior"), {}),
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            [
                {"model__C": [0.05, 0.5, 5.0], "model__class_weight": [None, "balanced"]},
                {"model__C": [0.05, 0.5, 5.0],
                 "sample": [RandomOverSampler(random_state=RANDOM_STATE)]},
            ],
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=160, random_state=RANDOM_STATE, n_jobs=1),
            {"model__max_depth": [6, 10], "model__min_samples_leaf": [5, 20],
             "model__class_weight": [None, "balanced_subsample"]},
        ),
        "XGBoost": (
            XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=1,
                          subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0),
            {"model__n_estimators": [120, 240], "model__max_depth": [2, 3],
             "model__learning_rate": [0.04, 0.08],
             "model__scale_pos_weight": [1.0, ratio]},
        ),
    }


def fit_candidates(X_train, y_train, X_valid, y_valid):
    """先冻结模型、校准和阈值。此接口只接收训练和验证数据。"""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    records, ablation, candidates = [], [], {}
    for name, (estimator, grid) in model_searches(y_train).items():
        pipe = SamplingPipeline([
            ("preprocess", build_preprocessor(X_train)), ("sample", "passthrough"),
            ("model", estimator),
        ])
        search = GridSearchCV(
            pipe, grid, cv=cv, n_jobs=1, error_score="raise",
            scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc"}, refit="pr_auc",
        ).fit(X_train, y_train)
        res = search.cv_results_
        index = search.best_index_
        params = {k: str(v) if isinstance(v, RandomOverSampler) else v
                  for k, v in search.best_params_.items()}
        records.append(dict(model=name, best_params=params, candidates=len(res["params"]),
                            cv_pr_auc_mean=float(res["mean_test_pr_auc"][index]),
                            cv_pr_auc_std=float(res["std_test_pr_auc"][index]),
                            cv_roc_auc_mean=float(res["mean_test_roc_auc"][index]),
                            cv_roc_auc_std=float(res["std_test_roc_auc"][index])))
        if name != "Dummy Baseline":
            modes = {}
            for i, config in enumerate(res["params"]):
                mode = "original"
                if "sample" in config:
                    mode = "random_oversampling"
                elif config.get("model__class_weight") or config.get("model__scale_pos_weight", 1) != 1:
                    mode = "class_weight"
                modes.setdefault(mode, []).append(float(res["mean_test_pr_auc"][i]))
            ablation.extend(dict(model=name, treatment=mode, best_cv_ap=max(scores), candidates=len(scores))
                            for mode, scores in modes.items())

        raw = search.best_estimator_
        valid_raw = raw.predict_proba(X_valid)[:, 1]
        raw_brier = float(brier_score_loss(y_valid, valid_raw))
        final, valid_prob, cal_brier = raw, valid_raw, None
        if name != "Dummy Baseline":
            calibrated = CalibratedClassifierCV(raw, method="sigmoid", cv=cv).fit(X_train, y_train)
            valid_cal = calibrated.predict_proba(X_valid)[:, 1]
            cal_brier = float(brier_score_loss(y_valid, valid_cal))
            if cal_brier < raw_brier - 1e-4:
                final, valid_prob = calibrated, valid_cal
        threshold = 0.5 if name == "Dummy Baseline" else select_f1_threshold(y_valid, valid_prob)
        candidates[name] = dict(raw=raw, final=final, valid_prob=valid_prob, threshold=threshold,
                                valid_brier_raw=raw_brier, valid_brier_sigmoid=cal_brier,
                                valid_ap=float(average_precision_score(y_valid, valid_prob)))

    # 验证集 AP 最高者用于触达排序。平局按定义顺序处理。
    selected = max((name for name in candidates if name != "Dummy Baseline"),
                   key=lambda name: candidates[name]["valid_ap"])
    return candidates, selected, records, ablation


def classification_metrics(y_true, prob, threshold):
    y_pred = prob >= threshold
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return dict(validation_threshold=float(threshold), accuracy=float(np.mean(y_true == y_pred)),
                roc_auc=float(roc_auc_score(y_true, prob)),
                pr_auc=float(average_precision_score(y_true, prob)),
                brier_score=float(brier_score_loss(y_true, prob)),
                precision=float(precision_score(y_true, y_pred, zero_division=0)),
                recall=float(recall_score(y_true, y_pred, zero_division=0)),
                f1=float(f1_score(y_true, y_pred, zero_division=0)),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), contacted=int(y_pred.sum()))


def evaluate_candidates(candidates, X_test, y_test):
    rows, probabilities, curves, intervals, topk, calibration = [], {}, {}, {}, {}, []
    labels = y_test.to_numpy()
    for name, spec in candidates.items():
        prob = spec["final"].predict_proba(X_test)[:, 1]
        row = classification_metrics(labels, prob, spec["threshold"])
        rows.append(dict(model=name, **row))
        probabilities[name] = prob
        actual, predicted = calibration_curve(labels, prob, n_bins=10, strategy="quantile")
        curves[name] = dict(mean_predicted_prob=predicted.tolist(), fraction_of_positives=actual.tolist())
        intervals[name] = bootstrap_metric_ci(labels, prob, n_boot=500)
        if name != "Dummy Baseline":
            topk[name] = evaluate_topk(labels, prob)
        calibration.append(dict(model=name, valid_brier_raw=spec["valid_brier_raw"],
                                valid_brier_sigmoid=spec["valid_brier_sigmoid"],
                                valid_ap=spec["valid_ap"],
                                selected_calibrated=spec["final"] is not spec["raw"],
                                test_brier_final=row["brier_score"]))
    return dict(metrics_df=pd.DataFrame(rows).set_index("model"),
                test_probs=probabilities, calibration_curves=curves, bootstrap_cis=intervals,
                topk_results=topk, calibration_summary=calibration)


def train_and_evaluate_models(X_train, y_train, X_valid, y_valid, X_test, y_test):
    """为既有入口保留一站式接口。"""
    candidates, selected, cv, ablation = fit_candidates(X_train, y_train, X_valid, y_valid)
    result = evaluate_candidates(candidates, X_test, y_test)
    return dict(result, selected_model=selected, cv_summary=cv, imbalance_ablation=ablation,
                fitted_models={name: spec["raw"] for name, spec in candidates.items()},
                valid_probs={name: spec["valid_prob"] for name, spec in candidates.items()},
                threshold_sensitivity={
                    name: evaluate_threshold_sensitivity(y_valid, spec["valid_prob"])
                    for name, spec in candidates.items() if name != "Dummy Baseline"
                })
