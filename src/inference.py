"""均值差、调整后优势比与独立 SQL 核对。"""

import sqlite3

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

from .config import ROOT_DIR, NUMERIC_COLS


def sql_audit(df):
    """以 SQLite 独立计算总体、合同和网络服务汇总。"""
    queries = (ROOT_DIR / "sql" / "audit.sql").read_text(encoding="utf-8")
    with sqlite3.connect(":memory:") as db:
        df.to_sql("cleaned_data", db, index=False)
        return {
            key: pd.read_sql_query(query, db).to_dict(orient="records")
            for key, query in zip(("overall", "contract", "internet"), queries.split(";"))
        }


def welch_tests(df):
    rows = []
    for feature in ("tenure", "MonthlyCharges"):
        yes = df.loc[df.Churn.eq("Yes"), feature].dropna()
        no = df.loc[df.Churn.eq("No"), feature].dropna()
        result = stats.ttest_ind(yes, no, equal_var=False)
        ci = result.confidence_interval()
        diff = yes.mean() - no.mean()
        pooled_sd = np.sqrt(((len(yes) - 1) * yes.var() + (len(no) - 1) * no.var())
                            / (len(yes) + len(no) - 2))
        rows.append(dict(feature=feature, n_churn=len(yes), n_retain=len(no),
                         difference=float(diff), ci_low=float(ci.low), ci_high=float(ci.high),
                         t=float(result.statistic), df=float(result.df),
                         p_value=float(result.pvalue), cohen_d=float(diff / pooled_sd)))
    adjusted = multipletests([row["p_value"] for row in rows], method="holm")[1]
    for row, p in zip(rows, adjusted):
        row["holm_p"] = float(p)
    return rows


def adjusted_odds_ratios(df):
    sample = df.assign(churn=df.Churn.eq("Yes").astype(int),
                       tenure_years=df.tenure / 12, monthly_10=df.MonthlyCharges / 10)
    formula = ('churn ~ C(Contract, Treatment("Month-to-month"))'
               ' + C(InternetService, Treatment("No"))'
               ' + C(PaymentMethod, Treatment("Electronic check"))'
               ' + tenure_years + monthly_10 + SeniorCitizen + C(gender)')
    fit = smf.logit(formula, data=sample).fit(disp=False, cov_type="HC1")
    ci = np.exp(fit.conf_int())
    terms = fit.params.index.drop("Intercept")
    p_adj = multipletests(fit.pvalues.loc[terms], method="holm")[1]
    return dict(formula=formula, n=int(fit.nobs), converged=bool(fit.mle_retvals["converged"]),
                condition_number=float(np.linalg.cond(fit.model.exog)),
                tests=[
                    dict(term=term, coefficient=float(fit.params[term]), z=float(fit.tvalues[term]),
                         odds_ratio=float(np.exp(fit.params[term])), ci_low=float(ci.loc[term, 0]),
                         ci_high=float(ci.loc[term, 1]), p_value=float(fit.pvalues[term]), holm_p=float(p))
                    for term, p in zip(terms, p_adj)
                ])


def numeric_profile(df):
    return df[NUMERIC_COLS].describe().T.assign(median=df[NUMERIC_COLS].median()).to_dict(orient="index")
