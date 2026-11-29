"""独立复算关键统计量、评估指标和静态展示资源。"""

import csv
import json
import unittest
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from scipy import stats

from src.config import DATA_RAW_PATH, REPORTS_DIR, ROOT_DIR
from src.data_prep import load_and_clean_data
from src.decisions import choose_cost_threshold
from src.inference import sql_audit, welch_tests
from src.modeling import classification_metrics


class LocalReferences(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.references = []

    def handle_starttag(self, tag, attributes):
        for key, value in attributes:
            if key == "id":
                self.ids.add(value)
            elif key in {"href", "src"} and not urlsplit(value).scheme:
                self.references.append(value)


class TestPortfolio(unittest.TestCase):
    @unittest.skipUnless(DATA_RAW_PATH.is_file(), "请先按数据字典获取本地 IBM CSV")
    def test_sql_and_independent_pearson(self):
        df, _ = load_and_clean_data(save_processed=False)
        data = sql_audit(df)
        self.assertEqual(data["overall"][0]["churned"], int(df.Churn.eq("Yes").sum()))
        self.assertEqual([r["churned"] for r in data["contract"]], [1655, 166, 48])
        self.assertEqual([r["churned"] for r in data["internet"]], [1297, 459, 113])
        counts = pd.crosstab(df.Contract, df.Churn).to_numpy()
        expected = np.outer(counts.sum(axis=1), counts.sum(axis=0)) / counts.sum()
        chi2 = ((counts - expected) ** 2 / expected).sum()
        self.assertAlmostEqual(float(chi2), 1184.596572, places=6)
        summary = json.loads((REPORTS_DIR / "eda_stats_summary.json").read_text(encoding="utf-8"))
        row = next(r for r in summary["categorical_tests"] if r["feature"] == "Contract")
        self.assertAlmostEqual(row["chi2"], float(chi2), places=10)
        self.assertAlmostEqual(row["p_value"] / stats.chi2.sf(chi2, 2), 1, places=10)

    @unittest.skipUnless(DATA_RAW_PATH.is_file(), "请先按数据字典获取本地 IBM CSV")
    def test_manual_welch(self):
        df, _ = load_and_clean_data(save_processed=False)
        for row in welch_tests(df):
            yes = df.loc[df.Churn.eq("Yes"), row["feature"]]
            no = df.loc[df.Churn.eq("No"), row["feature"]]
            a = yes.var() / len(yes)
            b = no.var() / len(no)
            se = np.sqrt(a + b)
            dof = (a + b) ** 2 / (a ** 2 / (len(yes) - 1) + b ** 2 / (len(no) - 1))
            self.assertAlmostEqual((yes.mean() - no.mean()) / se, row["t"])
            self.assertAlmostEqual(dof, row["df"])
            self.assertAlmostEqual(row["ci_high"], row["difference"] + stats.t.ppf(0.975, dof) * se)

    def test_simple_threshold_and_metrics(self):
        y = np.array([0, 0, 1, 1])
        p = np.array([0.1, 0.6, 0.4, 0.9])
        scores = classification_metrics(y, p, 0.5)
        self.assertEqual([scores[k] for k in ("tn", "fp", "fn", "tp")], [1, 1, 1, 1])
        self.assertAlmostEqual(scores["pr_auc"], (1 + 2 / 3) / 2)
        self.assertAlmostEqual(scores["roc_auc"], 0.75)
        self.assertAlmostEqual(scores["brier_score"], (0.01 + 0.36 + 0.36 + 0.01) / 4)
        self.assertEqual(choose_cost_threshold(y, p), dict(threshold=0.4, contacts=3, missed=0, cost=60))

    def test_generated_choices_and_confusion_metrics(self):
        cv = json.loads((REPORTS_DIR / "model_cv_summary.json").read_text(encoding="utf-8"))
        contenders = [r for r in cv["calibration_summary"] if r["model"] != "Dummy Baseline"]
        self.assertEqual(cv["selected_model"], max(contenders, key=lambda r: r["valid_ap"])["model"])
        self.assertTrue(any(r["treatment"] == "random_oversampling" for r in cv["imbalance_ablation"]))
        with (REPORTS_DIR / "model_comparison.csv").open(encoding="utf-8", newline="") as source:
            for row in csv.DictReader(source):
                tn, fp, fn, tp = [int(row[key]) for key in ("tn", "fp", "fn", "tp")]
                self.assertEqual(tn + fp + fn + tp, cv["split"]["test"]["n"])
                self.assertEqual(fn + tp, cv["split"]["test"]["churned"])
                self.assertAlmostEqual(float(row["accuracy"]), (tn + tp) / (tn + fp + fn + tp))
                self.assertAlmostEqual(float(row["recall"]), tp / (tp + fn))
        explain = json.loads((REPORTS_DIR / "explainability_summary.json").read_text(encoding="utf-8"))
        self.assertLess(explain["xgboost_treeshap"]["max_additivity_error"], 1e-4)
        self.assertNotIn("case_studies", explain)
        self.assertNotIn("_raw_shap_matrix", explain["xgboost_treeshap"])

    def test_static_site_assets(self):
        docs = ROOT_DIR / "docs"
        page = LocalReferences()
        page.feed((docs / "index.html").read_text(encoding="utf-8"))
        for reference in page.references:
            url = urlsplit(reference)
            if url.fragment:
                self.assertIn(url.fragment, page.ids)
            if url.path:
                path = docs / url.path
                self.assertTrue(path.is_file(), reference)
                if path.suffix == ".png":
                    self.assertEqual(path.read_bytes(), (REPORTS_DIR / "figures" / path.name).read_bytes())


if __name__ == "__main__":
    unittest.main()
