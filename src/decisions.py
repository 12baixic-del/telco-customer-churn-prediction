"""在验证集确定触达规则，在测试集量化表现与组间差异。"""

import numpy as np

from .modeling import classification_metrics


def cost_curve(labels, probabilities, contact_cost=20, missed_cost=80):
    rows = []
    for threshold in np.linspace(0, 1, 101):
        contact = probabilities >= threshold
        missed = int((~contact & (labels == 1)).sum())
        count = int(contact.sum())
        rows.append(dict(threshold=float(threshold), contacts=count, missed=missed,
                         cost=int(contact_cost * count + missed_cost * missed)))
    return rows


def choose_cost_threshold(labels, probabilities):
    return min(cost_curve(labels, probabilities), key=lambda row: (row["cost"], -row["threshold"]))


def subgroup_metrics(features, labels, probabilities, threshold):
    rows = []
    for column in ("gender", "SeniorCitizen"):
        for group in sorted(features[column].unique()):
            mask = features[column].eq(group).to_numpy()
            y = labels[mask]
            p = probabilities[mask]
            row = classification_metrics(y, p, threshold)
            rows.append(dict(feature=column, group=group, n=int(mask.sum()), churned=int(y.sum()),
                             contact_rate=float((p >= threshold).mean()),
                             false_positive_rate=row["fp"] / (row["fp"] + row["tn"]),
                             recall=row["recall"], precision=row["precision"],
                             brier=row["brier_score"]))
    return rows
