#!/usr/bin/env python3
"""
SafeMind-IPV: Explainable Epidemiological & ML Risk Stratification Pipeline
Author: Dr. Shakiba Mahvash, MD (Research & Educational Prototype)

Generates a literature-calibrated synthetic epidemiological cohort (n = 2,500)
modeling Intimate Partner Violence (IPV) subtypes, sociodemographic risk factors,
and comorbid moderate-to-severe mental illness (PHQ-9 >= 10 or GAD-7 >= 10).

Fits an exact multivariable Logistic Regression model via Iteratively Reweighted
Least Squares (IRLS), computes Adjusted Odds Ratios (aOR) with 95% Wald CIs and
p-values, evaluates 5-fold stratified cross-validation (ROC-AUC, Brier score,
calibration deciles, sensitivity/specificity), and runs a subgroup fairness audit.

Zero external dependencies (Python 3 standard library only) for 100% reproducibility.
DISCLAIMER: Synthetic cohort calibrated to published WHO / epidemiological literature
for research and educational demonstration only; NOT validated for clinical diagnosis.
"""

import csv
import json
import math
import os
import random
from typing import Dict, List, Tuple

SEED = 20261129
N_SAMPLES = 2500

FEATURES = [
    ("hark_humiliation", "Psychological Abuse / Humiliation (HARK-H)"),
    ("hark_afraid", "Fear of Partner / Coercive Threat (HARK-A)"),
    ("hark_sexual", "Sexual Violence / Coercion (HARK-R)"),
    ("hark_physical", "Physical Violence (HARK-K)"),
    ("economic_control", "Economic Abuse / Financial Restriction"),
    ("childhood_violence", "Childhood Exposure to Family Violence"),
    ("partner_substance", "Partner Substance / Alcohol Misuse"),
    ("low_social_support", "Low Social / Family Support"),
    ("unemployed_dependent", "Financial Dependence / Unemployment"),
    ("higher_education", "Higher Education (University Degree — Protective)"),
]

# Literature-calibrated log-odds parameters (synthetic DGP grounded in WHO /
# Devries et al. / regional Iranian & global IPV-mental health meta-analyses)
TRUE_INTERCEPT = -2.25
TRUE_BETAS = {
    "hark_humiliation": 0.92,       # ~OR 2.5
    "hark_afraid": 1.05,            # ~OR 2.9
    "hark_sexual": 1.15,            # ~OR 3.2
    "hark_physical": 0.88,          # ~OR 2.4
    "economic_control": 0.65,       # ~OR 1.9
    "childhood_violence": 0.55,     # ~OR 1.7
    "partner_substance": 0.48,      # ~OR 1.6
    "low_social_support": 0.78,     # ~OR 2.2
    "unemployed_dependent": 0.36,   # ~OR 1.4
    "higher_education": -0.38,      # ~OR 0.68 (protective)
}


def sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def generate_synthetic_cohort(n: int = N_SAMPLES, seed: int = SEED) -> List[Dict]:
    """Generate a realistic correlated epidemiological cohort."""
    rng = random.Random(seed)
    rows = []
    for idx in range(1, n + 1):
        age = max(18, min(65, int(rng.gauss(34, 9.5))))
        urban = 1 if rng.random() < 0.72 else 0
        higher_ed = 1 if rng.random() < (0.48 if urban else 0.28) else 0
        unemployed_dep = 1 if rng.random() < (0.34 if higher_ed else 0.58) else 0
        childhood_v = 1 if rng.random() < 0.22 else 0
        partner_sub = 1 if rng.random() < 0.16 else 0
        low_support = 1 if rng.random() < (0.28 + 0.12 * childhood_v) else 0

        # Latent relationship vulnerability calibrated to WHO / EMR primary-care IPV prevalence (~30-38%)
        latent_risk = (
            -2.75
            + 0.65 * childhood_v
            + 0.95 * partner_sub
            + 0.45 * unemployed_dep
            + 0.50 * low_support
            - 0.35 * higher_ed
            + rng.gauss(0, 0.85)
        )

        hark_h = 1 if rng.random() < sigmoid(latent_risk + 0.35) else 0
        hark_a = 1 if rng.random() < sigmoid(latent_risk - 0.25 + 0.8 * hark_h) else 0
        hark_k = 1 if rng.random() < sigmoid(latent_risk - 0.55 + 0.9 * hark_a) else 0
        hark_r = 1 if rng.random() < sigmoid(latent_risk - 1.10 + 0.8 * hark_k) else 0
        econ = 1 if rng.random() < sigmoid(latent_risk - 0.15 + 0.65 * unemployed_dep) else 0

        any_ipv = 1 if (hark_h or hark_a or hark_r or hark_k or econ) else 0

        feats = {
            "hark_humiliation": hark_h,
            "hark_afraid": hark_a,
            "hark_sexual": hark_r,
            "hark_physical": hark_k,
            "economic_control": econ,
            "childhood_violence": childhood_v,
            "partner_substance": partner_sub,
            "low_social_support": low_support,
            "unemployed_dependent": unemployed_dep,
            "higher_education": higher_ed,
        }

        lin_pred = TRUE_INTERCEPT + sum(TRUE_BETAS[k] * feats[k] for k in TRUE_BETAS)
        prob_mi = sigmoid(lin_pred)
        mental_illness = 1 if rng.random() < prob_mi else 0

        row = {
            "id": idx,
            "age": age,
            "age_group": "18-29" if age < 30 else ("30-44" if age < 45 else "45-65"),
            "urban": urban,
            "any_ipv": any_ipv,
            **feats,
            "mental_illness": mental_illness,
        }
        rows.append(row)
    return rows


def invert_matrix(mat: List[List[float]]) -> List[List[float]]:
    """Gauss-Jordan matrix inversion with partial pivoting."""
    p = len(mat)
    aug = [row[:] + [1.0 if i == j else 0.0 for j in range(p)] for i, row in enumerate(mat)]
    for col in range(p):
        pivot = max(range(col, p), key=lambda r: abs(aug[r][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        diag = aug[col][col]
        if abs(diag) < 1e-12:
            raise ValueError("Singular Hessian matrix")
        aug[col] = [v / diag for v in aug[col]]
        for r in range(p):
            if r != col:
                factor = aug[r][col]
                if factor != 0.0:
                    aug[r] = [aug[r][c] - factor * aug[col][c] for c in range(2 * p)]
    return [row[p:] for row in aug]


def fit_logistic_irls(
    X: List[List[float]], y: List[int], l2_reg: float = 1e-4, max_iter: int = 35
) -> Tuple[List[float], List[List[float]]]:
    """Fit logistic regression using Newton-Raphson / IRLS; return (betas, cov_matrix)."""
    n = len(X)
    p = len(X[0])
    beta = [0.0] * p

    for _ in range(max_iter):
        grad = [0.0] * p
        hess = [[0.0] * p for _ in range(p)]
        for i in range(n):
            xi = X[i]
            eta = sum(beta[j] * xi[j] for j in range(p))
            pi = sigmoid(eta)
            wi = max(pi * (1.0 - pi), 1e-9)
            err = y[i] - pi
            for j in range(p):
                xij = xi[j]
                grad[j] += xij * err
                for k in range(j, p):
                    hess[j][k] += wi * xij * xi[k]
        for j in range(p):
            if j > 0:  # do not penalize intercept
                grad[j] -= l2_reg * beta[j]
                hess[j][j] += l2_reg
            for k in range(j):
                hess[j][k] = hess[k][j]

        cov = invert_matrix(hess)
        step = [sum(cov[j][k] * grad[k] for k in range(p)) for j in range(p)]
        beta = [beta[j] + step[j] for j in range(p)]
        if max(abs(s) for s in step) < 1e-7:
            break

    return beta, cov


def compute_roc_auc(y_true: List[int], y_score: List[float]) -> Tuple[float, List[Dict]]:
    """Exact ROC-AUC via Mann-Whitney U / trapezoidal rule + downsampled ROC points."""
    paired = sorted(zip(y_score, y_true), key=lambda t: t[0], reverse=True)
    pos = sum(y_true)
    neg = len(y_true) - pos
    if pos == 0 or neg == 0:
        return 0.5, []

    tp = 0
    fp = 0
    prev_fpr = 0.0
    prev_tpr = 0.0
    auc = 0.0
    curve = [{"fpr": 0.0, "tpr": 0.0}]

    for idx, (score, label) in enumerate(paired):
        if label == 1:
            tp += 1
        else:
            fp += 1
        if idx == len(paired) - 1 or paired[idx + 1][0] != score:
            tpr = tp / pos
            fpr = fp / neg
            auc += (fpr - prev_fpr) * (tpr + prev_tpr) / 2.0
            curve.append({"fpr": round(fpr, 4), "tpr": round(tpr, 4)})
            prev_fpr, prev_tpr = fpr, tpr

    # Downsample curve to ~40 evenly spaced points for clean JSON/SVG rendering
    if len(curve) > 42:
        step = len(curve) / 40.0
        sampled = [curve[int(i * step)] for i in range(40)] + [curve[-1]]
    else:
        sampled = curve
    return auc, sampled


def compute_calibration(y_true: List[int], y_score: List[float], n_bins: int = 8) -> List[Dict]:
    paired = sorted(zip(y_score, y_true), key=lambda t: t[0])
    bin_size = len(paired) // n_bins
    bins = []
    for b in range(n_bins):
        start = b * bin_size
        end = len(paired) if b == n_bins - 1 else (b + 1) * bin_size
        chunk = paired[start:end]
        mean_pred = sum(s for s, _ in chunk) / len(chunk)
        mean_obs = sum(y for _, y in chunk) / len(chunk)
        bins.append({
            "bin": b + 1,
            "n": len(chunk),
            "mean_predicted": round(mean_pred, 4),
            "observed_rate": round(mean_obs, 4),
        })
    return bins


def compute_threshold_metrics(y_true: List[int], y_score: List[float], thresh: float) -> Dict:
    tp = fp = tn = fn = 0
    for yt, ys in zip(y_true, y_score):
        pred = 1 if ys >= thresh else 0
        if pred == 1 and yt == 1:
            tp += 1
        elif pred == 1 and yt == 0:
            fp += 1
        elif pred == 0 and yt == 0:
            tn += 1
        else:
            fn += 1
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    ppv = tp / (tp + fp) if (tp + fp) else 0.0
    npv = tn / (tn + fn) if (tn + fn) else 0.0
    return {
        "threshold": thresh,
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "ppv": round(ppv, 4),
        "npv": round(npv, 4),
    }


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    rows = generate_synthetic_cohort(N_SAMPLES, SEED)

    # Save synthetic cohort CSV for transparency & reproducibility
    csv_path = os.path.join(out_dir, "synthetic_ipv_cohort.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    feat_keys = [k for k, _ in FEATURES]
    X = [[1.0] + [float(r[k]) for k in feat_keys] for r in rows]
    y = [int(r["mental_illness"]) for r in rows]

    # 1. Full multivariable logistic regression for Adjusted Odds Ratios (aOR & 95% CI)
    beta, cov = fit_logistic_irls(X, y)
    feature_means = {k: sum(r[k] for r in rows) / len(rows) for k in feat_keys}

    coef_table = []
    for idx, (key, label) in enumerate(FEATURES, start=1):
        b = beta[idx]
        se = math.sqrt(max(cov[idx][idx], 1e-12))
        z = b / se
        p_val = 2.0 * (1.0 - normal_cdf(abs(z)))
        aor = math.exp(b)
        ci_low = math.exp(b - 1.96 * se)
        ci_high = math.exp(b + 1.96 * se)
        coef_table.append({
            "key": key,
            "label": label,
            "beta": round(b, 4),
            "se": round(se, 4),
            "aor": round(aor, 2),
            "ci_low": round(ci_low, 2),
            "ci_high": round(ci_high, 2),
            "p_value": round(p_val, 5),
            "prevalence": round(feature_means[key], 4),
        })

    # 2. Stratified 5-Fold Cross-Validation
    rng = random.Random(SEED + 1)
    pos_idx = [i for i, label in enumerate(y) if label == 1]
    neg_idx = [i for i, label in enumerate(y) if label == 0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)

    k_folds = 5
    folds = [[] for _ in range(k_folds)]
    for i, idx in enumerate(pos_idx):
        folds[i % k_folds].append(idx)
    for i, idx in enumerate(neg_idx):
        folds[i % k_folds].append(idx)

    oof_preds = [0.0] * len(rows)
    fold_aucs = []
    for f_idx in range(k_folds):
        val_set = set(folds[f_idx])
        X_tr = [X[i] for i in range(len(rows)) if i not in val_set]
        y_tr = [y[i] for i in range(len(rows)) if i not in val_set]
        b_fold, _ = fit_logistic_irls(X_tr, y_tr)
        val_y = []
        val_p = []
        for i in folds[f_idx]:
            p_i = sigmoid(sum(b_fold[j] * X[i][j] for j in range(len(b_fold))))
            oof_preds[i] = p_i
            val_y.append(y[i])
            val_p.append(p_i)
        f_auc, _ = compute_roc_auc(val_y, val_p)
        fold_aucs.append(round(f_auc, 4))

    cv_auc, roc_curve = compute_roc_auc(y, oof_preds)
    brier = sum((p - yt) ** 2 for p, yt in zip(oof_preds, y)) / len(y)
    calibration = compute_calibration(y, oof_preds, n_bins=8)

    # 3. Epidemiological Prevalence Summary
    n_any_ipv = sum(r["any_ipv"] for r in rows)
    mi_with_ipv = sum(r["mental_illness"] for r in rows if r["any_ipv"] == 1) / max(n_any_ipv, 1)
    mi_no_ipv = sum(r["mental_illness"] for r in rows if r["any_ipv"] == 0) / max(len(rows) - n_any_ipv, 1)

    # 4. Subgroup Fairness Audit (Out-of-Fold AUC & Sensitivity at 0.35 screening threshold)
    fairness = []
    subgroups = [
        ("Age 18–29", [i for i, r in enumerate(rows) if r["age_group"] == "18-29"]),
        ("Age 30–44", [i for i, r in enumerate(rows) if r["age_group"] == "30-44"]),
        ("Age 45–65", [i for i, r in enumerate(rows) if r["age_group"] == "45-65"]),
        ("Urban Residence", [i for i, r in enumerate(rows) if r["urban"] == 1]),
        ("Rural Residence", [i for i, r in enumerate(rows) if r["urban"] == 0]),
        ("University Degree", [i for i, r in enumerate(rows) if r["higher_education"] == 1]),
        ("No University Degree", [i for i, r in enumerate(rows) if r["higher_education"] == 0]),
    ]
    for sg_name, idxs in subgroups:
        sg_y = [y[i] for i in idxs]
        sg_p = [oof_preds[i] for i in idxs]
        sg_auc, _ = compute_roc_auc(sg_y, sg_p)
        sg_m = compute_threshold_metrics(sg_y, sg_p, 0.35)
        fairness.append({
            "subgroup": sg_name,
            "n": len(idxs),
            "outcome_rate": round(sum(sg_y) / len(sg_y), 4),
            "auc": round(sg_auc, 4),
            "sensitivity_at_35": sg_m["sensitivity"],
            "specificity_at_35": sg_m["specificity"],
        })

    artifacts = {
        "meta": {
            "project": "SafeMind-IPV",
            "author": "Dr. Shakiba Mahvash, MD",
            "n_samples": N_SAMPLES,
            "seed": SEED,
            "data_source": "Synthetic epidemiological cohort calibrated to published WHO & IPV-mental health literature (educational & research prototype)",
        },
        "prevalence": {
            "any_ipv": round(n_any_ipv / N_SAMPLES, 4),
            "overall_mental_illness": round(sum(y) / N_SAMPLES, 4),
            "mental_illness_given_ipv": round(mi_with_ipv, 4),
            "mental_illness_no_ipv": round(mi_no_ipv, 4),
            "subtypes": {
                k: round(feature_means[k], 4)
                for k in ["hark_humiliation", "hark_afraid", "hark_physical", "hark_sexual", "economic_control"]
            },
        },
        "model": {
            "type": "Multivariable Logistic Regression (IRLS, L2=1e-4)",
            "intercept": round(beta[0], 4),
            "coefficients": coef_table,
            "cv_5fold_auc": round(cv_auc, 4),
            "fold_aucs": fold_aucs,
            "brier_score": round(brier, 4),
            "threshold_35": compute_threshold_metrics(y, oof_preds, 0.35),
            "threshold_50": compute_threshold_metrics(y, oof_preds, 0.50),
            "roc_curve": roc_curve,
            "calibration": calibration,
            "fairness_audit": fairness,
        },
    }

    json_path = os.path.join(out_dir, "model_artifacts.json")
    with open(json_path, "w") as f:
        json.dump(artifacts, f, indent=2)

    print(f"Cohort N = {N_SAMPLES}")
    print(f"Any IPV prevalence: {artifacts['prevalence']['any_ipv']*100:.1f}%")
    print(f"Mental illness | Any IPV: {mi_with_ipv*100:.1f}% vs No IPV: {mi_no_ipv*100:.1f}%")
    print(f"5-Fold CV ROC-AUC: {cv_auc:.4f} (folds: {fold_aucs}) | Brier: {brier:.4f}")
    print("Top Adjusted Odds Ratios:")
    for c in sorted(coef_table, key=lambda x: x["aor"], reverse=True)[:5]:
        print(f"  {c['label']}: aOR {c['aor']} (95% CI {c['ci_low']}-{c['ci_high']}, p={c['p_value']})")
    print(f"Saved: {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
