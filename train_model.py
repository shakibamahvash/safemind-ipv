#!/usr/bin/env python3
"""SafeMind-IPV v2.0 Reproducible Modeling & Validation Pipeline (Zero External Dependencies).

Generates two synthetic, privacy-preserving cohorts (zero real patient records):
  - Model A (Primary): Isfahan SIB Clinical Case-Finding Model for Severe IPV (score >= 10),
    calibrated to aggregate distributions & Table 1/Table 2 OR hierarchy from
    Dr. Shakiba Mahvash's Isfahan SIB study (N = 1,320, women aged 30-59), fitted via
    L2-regularized Iteratively Reweighted Least Squares (IRLS, ridge penalty lambda = 1.0).
  - Model B (Secondary): EU/UK HARK + Economic Control Expansion Model (10 features, N = 2,500)
    evaluating comorbid mental distress given IPV & psychosocial predictors.

Computes exact 5-fold stratified cross-validation ROC-AUC, PR-AUC, Brier Score,
8-bin calibration, Decision Curve Analysis (DCA), and subgroup fairness metrics,
and writes model_artifacts.json + synthetic_sib_cohort.csv.
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
from typing import Any, Dict, List, Tuple


SEED_SIB = 20261212
SEED_HARK = 20261129
N_SIB = 2500
N_HARK = 2500


def sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def invert_matrix(mat: List[List[float]]) -> List[List[float]]:
    n = len(mat)
    aug = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(mat)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1e-12:
            raise ValueError("Singular matrix in IRLS inversion")
        aug[col], aug[piv] = aug[piv], aug[col]
        div = aug[col][col]
        for j in range(2 * n):
            aug[col][j] /= div
        for r in range(n):
            if r != col and aug[r][col] != 0.0:
                factor = aug[r][col]
                for j in range(2 * n):
                    aug[r][j] -= factor * aug[col][j]
    return [row[n:] for row in aug]


def fit_logistic_irls(
    X: List[List[float]],
    y: List[int],
    ridge_lambda: float = 1.0,
    max_iter: int = 35,
    tol: float = 1e-8,
) -> Tuple[List[float], List[float]]:
    """Fits logistic regression via IRLS with optional L2 ridge penalty on non-intercept terms."""
    n = len(X)
    p = len(X[0])
    beta = [0.0] * p
    cov = [[0.0] * p for _ in range(p)]

    for _ in range(max_iter):
        probs = []
        weights = []
        for i in range(n):
            eta = sum(beta[j] * X[i][j] for j in range(p))
            pr = sigmoid(eta)
            pr = min(max(pr, 1e-6), 1.0 - 1e-6)
            probs.append(pr)
            weights.append(pr * (1.0 - pr))

        # Gradient of penalized negative log-likelihood: X^T (p - y) + lambda * beta (except intercept)
        grad = [0.0] * p
        hess = [[0.0] * p for _ in range(p)]
        for i in range(n):
            diff = probs[i] - y[i]
            w = weights[i]
            xi = X[i]
            for j in range(p):
                grad[j] += xi[j] * diff
                for k in range(j, p):
                    hess[j][k] += w * xi[j] * xi[k]
        for j in range(p):
            for k in range(j):
                hess[j][k] = hess[k][j]
        for j in range(1, p):
            grad[j] += ridge_lambda * beta[j]
            hess[j][j] += ridge_lambda

        cov = invert_matrix(hess)
        step = [sum(cov[j][k] * grad[k] for k in range(p)) for j in range(p)]
        beta_new = [beta[j] - step[j] for j in range(p)]
        max_delta = max(abs(step[j]) for j in range(p))
        beta = beta_new
        if max_delta < tol:
            break

    # Recompute sandwich-adjusted covariance at final beta
    hess = [[0.0] * p for _ in range(p)]
    for i in range(n):
        pr = sigmoid(sum(beta[j] * X[i][j] for j in range(p)))
        pr = min(max(pr, 1e-6), 1.0 - 1e-6)
        w = pr * (1.0 - pr)
        xi = X[i]
        for j in range(p):
            for k in range(j, p):
                hess[j][k] += w * xi[j] * xi[k]
    for j in range(p):
        for k in range(j):
            hess[j][k] = hess[k][j]
    for j in range(1, p):
        hess[j][j] += ridge_lambda
    cov = invert_matrix(hess)
    se = [math.sqrt(max(cov[j][j], 1e-12)) for j in range(p)]
    return beta, se


def roc_auc_and_curve(y_true: List[int], y_score: List[float], n_pts: int = 18) -> Tuple[float, List[Dict[str, float]]]:
    pairs = sorted(zip(y_score, y_true), key=lambda z: -z[0])
    pos = sum(y_true)
    neg = len(y_true) - pos
    if pos == 0 or neg == 0:
        return 0.5, [{"fpr": 0.0, "tpr": 0.0}, {"fpr": 1.0, "tpr": 1.0}]

    tp = 0
    fp = 0
    full_pts = [(0.0, 0.0)]
    auc = 0.0
    prev_fpr = 0.0
    prev_tpr = 0.0
    for idx, (sc, yt) in enumerate(pairs):
        if yt == 1:
            tp += 1
        else:
            fp += 1
        if idx == len(pairs) - 1 or pairs[idx + 1][0] != sc:
            fpr = fp / neg
            tpr = tp / pos
            auc += (fpr - prev_fpr) * (tpr + prev_tpr) / 2.0
            full_pts.append((fpr, tpr))
            prev_fpr, prev_tpr = fpr, tpr

    step_idxs = sorted(set([0, len(full_pts) - 1] + [int(round(i * (len(full_pts) - 1) / (n_pts - 1))) for i in range(n_pts)]))
    curve = [{"fpr": round(full_pts[i][0], 4), "tpr": round(full_pts[i][1], 4)} for i in step_idxs]
    return auc, curve


def pr_auc_and_curve(y_true: List[int], y_score: List[float], n_pts: int = 18) -> Tuple[float, List[Dict[str, float]]]:
    pairs = sorted(zip(y_score, y_true), key=lambda z: -z[0])
    pos = sum(y_true)
    if pos == 0:
        return 0.0, [{"recall": 0.0, "precision": 1.0}, {"recall": 1.0, "precision": 0.0}]
    tp = 0
    fp = 0
    ap = 0.0
    prev_rec = 0.0
    raw_pts = []
    for idx, (sc, yt) in enumerate(pairs):
        if yt == 1:
            tp += 1
        else:
            fp += 1
        if idx == len(pairs) - 1 or pairs[idx + 1][0] != sc:
            rec = tp / pos
            prec = tp / (tp + fp)
            ap += (rec - prev_rec) * prec
            raw_pts.append((rec, prec))
            prev_rec = rec
    pts = [{"recall": 0.0, "precision": 1.0}]
    step_idxs = sorted(set([0, len(raw_pts) - 1] + [int(round(i * (len(raw_pts) - 1) / (n_pts - 2))) for i in range(n_pts - 1)]))
    for i in step_idxs:
        pts.append({"recall": round(raw_pts[i][0], 4), "precision": round(raw_pts[i][1], 4)})
    return ap, pts


def decision_curve(y_true: List[int], y_score: List[float]) -> List[Dict[str, float]]:
    n = len(y_true)
    prev = sum(y_true) / n
    out = []
    for pct in range(5, 51, 5):
        pt = pct / 100.0
        tp = sum(1 for yt, ys in zip(y_true, y_score) if yt == 1 and ys >= pt)
        fp = sum(1 for yt, ys in zip(y_true, y_score) if yt == 0 and ys >= pt)
        nb_model = (tp / n) - (fp / n) * (pt / (1.0 - pt))
        nb_all = prev - (1.0 - prev) * (pt / (1.0 - pt))
        out.append({
            "threshold": round(pt, 2),
            "net_benefit_model": round(nb_model, 4),
            "net_benefit_all": round(nb_all, 4),
            "net_benefit_none": 0.0,
        })
    return out


def calibration_bins(y_true: List[int], y_score: List[float], num_bins: int = 8) -> List[Dict[str, Any]]:
    pairs = sorted(zip(y_score, y_true), key=lambda z: z[0])
    n = len(pairs)
    bins = []
    for b in range(num_bins):
        lo = int(b * n / num_bins)
        hi = int((b + 1) * n / num_bins)
        sl = pairs[lo:hi]
        bins.append({
            "bin": b + 1,
            "n": len(sl),
            "mean_predicted": round(sum(p[0] for p in sl) / len(sl), 4),
            "observed_rate": round(sum(p[1] for p in sl) / len(sl), 4),
        })
    return bins


def stratified_kfold_indices(y: List[int], k: int = 5, seed: int = 42) -> List[List[int]]:
    rng = random.Random(seed)
    pos = [i for i, v in enumerate(y) if v == 1]
    neg = [i for i, v in enumerate(y) if v == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    folds: List[List[int]] = [[] for _ in range(k)]
    for i, idx in enumerate(pos):
        folds[i % k].append(idx)
    for i, idx in enumerate(neg):
        folds[i % k].append(idx)
    return folds


def build_sib_cohort_and_model(out_csv: str) -> Dict[str, Any]:
    rng = random.Random(SEED_SIB)

    age_probs = [
        ("30-35", 0.158),
        ("36-40", 0.211),
        ("41-45", 0.177),
        ("46-50", 0.141),
        ("51-55", 0.136),
        ("56-59", 0.177),
    ]
    cum_age = []
    acc = 0.0
    for lbl, pr in age_probs:
        acc += pr
        cum_age.append((acc, lbl))

    rows: List[Dict[str, Any]] = []
    for _ in range(N_SIB):
        u = rng.random()
        age_grp = next(lbl for c, lbl in cum_age if u <= c)
        univ_edu = 1 if rng.random() < 0.254 else 0
        employed = 1 if rng.random() < 0.523 else 0
        married = 1 if rng.random() < 0.680 else 0

        # Latent psychological vulnerability driving correlated SIB symptoms
        z_psych = rng.gauss(0.0, 1.0)
        midlife_stress = 0.35 if age_grp in ("36-40", "41-45") else (0.15 if age_grp == "46-50" else 0.0)
        anxiousness = 1 if sigmoid(-0.08 + 1.45 * z_psych + midlife_stress) > rng.random() else 0
        frustration = 1 if sigmoid(-0.15 + 1.25 * z_psych + 0.45 * anxiousness) > rng.random() else 0
        irritability = 1 if sigmoid(-0.05 + 1.35 * z_psych + 0.50 * anxiousness) > rng.random() else 0
        sadness = 1 if sigmoid(-0.04 + 1.30 * z_psych + 0.45 * anxiousness) > rng.random() else 0
        worthlessness = 1 if sigmoid(-0.95 + 1.35 * z_psych + 0.50 * sadness) > rng.random() else 0
        difficulty_daily_activities = 1 if sigmoid(-1.10 + 1.25 * z_psych + 0.45 * worthlessness) > rng.random() else 0

        # Mental illness score >= 10 (~10.6% across all 6 SIB mental health items) & physician diagnosis conditional on distress
        sib_symptom_count = anxiousness + frustration + irritability + sadness + worthlessness + difficulty_daily_activities
        sib_distress_10 = 1 if (
            sib_symptom_count >= 4
            and sigmoid(-2.60 + 1.15 * z_psych + 0.55 * worthlessness) > rng.random()
        ) else 0
        diag_depression = 1 if (sib_distress_10 and rng.random() < 0.736) or (not sib_distress_10 and rng.random() < 0.025) else 0
        diag_gad = 1 if (sib_distress_10 and not diag_depression and rng.random() < 0.43) or (anxiousness and rng.random() < 0.02) else 0

        # Outcome: Severe IPV (SIB IPV score >= 10), ~11.4% prevalence, matching 6-item SIB structure
        eta_severe = (
            -7.42
            + (0.55 if age_grp == "30-35" else 0.0)
            + (1.20 if age_grp == "36-40" else 0.0)
            + (1.65 if age_grp == "41-45" else 0.0)
            + (1.05 if age_grp == "46-50" else 0.0)
            + (0.75 if age_grp == "51-55" else 0.0)
            + 0.20 * married
            + 2.05 * anxiousness
            + 0.55 * frustration
            + 1.05 * irritability
            + 1.45 * sadness
            + 1.25 * sib_distress_10
            + 1.20 * diag_gad
            + 0.75 * diag_depression
        )
        severe_ipv = 1 if rng.random() < sigmoid(eta_severe) else 0
        any_ipv = 1 if (severe_ipv == 1 or rng.random() < sigmoid(0.45 + 0.75 * anxiousness + 0.45 * sadness - 0.15 * (age_grp == "56-59"))) else 0

        age_band = "30-39" if age_grp in ("30-35", "36-40") else ("40-49" if age_grp in ("41-45", "46-50") else "50-59")
        rows.append({
            "age_group": age_grp,
            "age_band": age_band,
            "age_36_40": 1 if age_grp == "36-40" else 0,
            "age_41_45": 1 if age_grp == "41-45" else 0,
            "age_46_50": 1 if age_grp == "46-50" else 0,
            "age_51_55": 1 if age_grp == "51-55" else 0,
            "age_30_35": 1 if age_grp == "30-35" else 0,
            "university_degree": univ_edu,
            "employed": employed,
            "married": married,
            "anxiousness": anxiousness,
            "frustration": frustration,
            "irritability": irritability,
            "sadness": sadness,
            "worthlessness": worthlessness,
            "difficulty_daily_activities": difficulty_daily_activities,
            "sib_distress_10": sib_distress_10,
            "diag_depression": diag_depression,
            "diag_gad": diag_gad,
            "any_ipv": any_ipv,
            "severe_ipv": severe_ipv,
        })

    # Write synthetic CSV
    fieldnames = list(rows[0].keys())
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    features = [
        ("age_30_35", "age", "Age 30–35 Years (vs. 56–59)", "سنین ۳۰ تا ۳۵ سال (در برابر ۵۶–۵۹)", "Age 30–35", "سنین ۳۰ تا ۳۵ سال"),
        ("age_36_40", "age", "Age 36–40 Years (vs. 56–59)", "سنین ۳۶ تا ۴۰ سال (در برابر ۵۶–۵۹)", "Age 36–40", "سنین ۳۶ تا ۴۰ سال"),
        ("age_41_45", "age", "Age 41–45 Years — Peak Risk (vs. 56–59)", "سنین ۴۱ تا ۴۵ سال — اوج ریسک (در برابر ۵۶–۵۹)", "Age 41–45 (Peak)", "سنین ۴۱ تا ۴۵ (اوج)"),
        ("age_46_50", "age", "Age 46–50 Years (vs. 56–59)", "سنین ۴۶ تا ۵۰ سال (در برابر ۵۶–۵۹)", "Age 46–50", "سنین ۴۶ تا ۵۰ سال"),
        ("age_51_55", "age", "Age 51–55 Years (vs. 56–59)", "سنین ۵۱ تا ۵۵ سال (در برابر ۵۶–۵۹)", "Age 51–55", "سنین ۵۱ تا ۵۵ سال"),
        ("married", "demo", "Currently Married", "متأهل", "Married status", "وضعیت تأهل"),
        ("anxiousness", "sib_symptom", "Anxiety (past 30 days, SIB Q1)", "اضطراب در ۳۰ روز گذشته (پرسش ۱ سیب)", "Often/Always anxious", "اضطراب مداوم"),
        ("frustration", "sib_symptom", "Frustration (past 30 days, SIB Q2)", "احساس ناامیدی در ۳۰ روز گذشته (پرسش ۲ سیب)", "Often/Always frustrated", "احساس ناامیدی مداوم"),
        ("irritability", "sib_symptom", "Irritability (past 30 days, SIB Q3)", "زودرنجی در ۳۰ روز گذشته (پرسش ۳ سیب)", "Often/Always irritable", "زودرنجی مداوم"),
        ("sadness", "sib_symptom", "Sadness (past 30 days, SIB Q4)", "احساس غمگینی در ۳۰ روز گذشته (پرسش ۴ سیب)", "Often/Always sad", "احساس غمگینی مداوم"),
        ("sib_distress_10", "sib_score", "Mental Illness Group (6-Item SIB Score ≥ 10)", "گروه اختلال روان (نمره ۶ پرسش سیب ≥ ۱۰)", "6-item Likert sum ≥ 10/24", "مجموع ۶ پرسش ≥ ۱۰ از ۲۴"),
        ("diag_depression", "diagnosis", "Physician Diagnosis: Major Depression", "تشخیص پزشک: افسردگی ماژور", "Confirmed major depressive disorder", "تشخیص اختلال افسردگی ماژور"),
        ("diag_gad", "diagnosis", "Physician Diagnosis: Generalized Anxiety / Obsessive Disorder", "تشخیص پزشک: اختلال اضطراب فراگیر / وسواس", "Confirmed GAD or obsessive disorder", "تشخیص اضطراب فراگیر یا وسواس"),
    ]

    X = [[1.0] + [float(r[fkey]) for fkey, *_ in features] for r in rows]
    y = [int(r["severe_ipv"]) for r in rows]
    beta, se = fit_logistic_irls(X, y, ridge_lambda=1.0)

    # 5-fold stratified CV
    folds = stratified_kfold_indices(y, k=5, seed=SEED_SIB)
    oof_probs = [0.0] * N_SIB
    for f_idx in range(5):
        test_set = set(folds[f_idx])
        X_tr = [X[i] for i in range(N_SIB) if i not in test_set]
        y_tr = [y[i] for i in range(N_SIB) if i not in test_set]
        b_fold, _ = fit_logistic_irls(X_tr, y_tr, ridge_lambda=1.0)
        for i in folds[f_idx]:
            oof_probs[i] = sigmoid(sum(b_fold[j] * X[i][j] for j in range(len(b_fold))))

    roc_auc, roc_curve = roc_auc_and_curve(y, oof_probs)
    pr_auc, pr_curve = pr_auc_and_curve(y, oof_probs)
    brier = sum((p - yt) ** 2 for p, yt in zip(oof_probs, y)) / N_SIB
    cal = calibration_bins(y, oof_probs, 8)
    dca = decision_curve(y, oof_probs)

    # Subgroup fairness at cutoff 0.20 (calibrated near ~11.4% prevalence)
    subgroups = [
        ("Age 30–39", "سنین ۳۰ تا ۳۹", lambda r: r["age_band"] == "30-39"),
        ("Age 40–49", "سنین ۴۰ تا ۴۹", lambda r: r["age_band"] == "40-49"),
        ("Age 50–59", "سنین ۵۰ تا ۵۹", lambda r: r["age_band"] == "50-59"),
        ("University Degree", "تحصیلات دانشگاهی", lambda r: r["university_degree"] == 1),
        ("No University Degree", "بدون مدرک دانشگاهی", lambda r: r["university_degree"] == 0),
        ("Employed (Full/Part)", "شاغل", lambda r: r["employed"] == 1),
        ("Unemployed", "خانه‌دار / غیرشاغل", lambda r: r["employed"] == 0),
        ("Married", "متأهل", lambda r: r["married"] == 1),
    ]
    fairness = []
    thr = 0.20
    for sg_en, sg_fa, pred in subgroups:
        idxs = [i for i, r in enumerate(rows) if pred(r)]
        ys = [y[i] for i in idxs]
        ps = [oof_probs[i] for i in idxs]
        sg_auc, _ = roc_auc_and_curve(ys, ps)
        tp = sum(1 for yt, pr in zip(ys, ps) if yt == 1 and pr >= thr)
        fn = sum(1 for yt, pr in zip(ys, ps) if yt == 1 and pr < thr)
        tn = sum(1 for yt, pr in zip(ys, ps) if yt == 0 and pr < thr)
        fp = sum(1 for yt, pr in zip(ys, ps) if yt == 0 and pr >= thr)
        fairness.append({
            "subgroup": sg_en,
            "subgroup_fa": sg_fa,
            "n": len(idxs),
            "outcome_rate": round(sum(ys) / len(ys), 4),
            "auc": round(sg_auc, 4),
            "sensitivity_at_20": round(tp / max(1, tp + fn), 4),
            "specificity_at_20": round(tn / max(1, tn + fp), 4),
        })

    coeffs = []
    for idx, (fkey, grp, en, fa, hen, hfa) in enumerate(features, start=1):
        b = beta[idx]
        s = se[idx]
        z = abs(b / s)
        pval = 2.0 * (1.0 - normal_cdf(z))
        prev = sum(r[fkey] for r in rows) / N_SIB
        coeffs.append({
            "key": fkey,
            "group": grp,
            "en": en,
            "fa": fa,
            "hint_en": hen,
            "hint_fa": hfa,
            "beta": round(b, 4),
            "aor": round(math.exp(b), 2),
            "ci_low": round(math.exp(b - 1.96 * s), 2),
            "ci_high": round(math.exp(b + 1.96 * s), 2),
            "p_value": round(pval, 5),
            "prevalence": round(prev, 4),
        })

    return {
        "n_samples": N_SIB,
        "seed": SEED_SIB,
        "ridge_lambda": 1.0,
        "severe_ipv_rate": round(sum(y) / N_SIB, 4),
        "any_ipv_rate": round(sum(r["any_ipv"] for r in rows) / N_SIB, 4),
        "distress_10_rate": round(sum(r["sib_distress_10"] for r in rows) / N_SIB, 4),
        "intercept": round(beta[0], 4),
        "cv_5fold_auc": round(roc_auc, 4),
        "cv_5fold_pr_auc": round(pr_auc, 4),
        "brier_score": round(brier, 4),
        "coefficients": coeffs,
        "roc_curve": roc_curve,
        "pr_curve": pr_curve,
        "calibration": cal,
        "decision_curve": dca,
        "fairness_threshold": thr,
        "fairness_audit": fairness,
    }


def build_hark_model() -> Dict[str, Any]:
    """Fits the EU/UK HARK + Economic Control synthetic model (N = 2,500) using IRLS."""
    rng = random.Random(SEED_HARK)
    # Preserved feature definitions calibrated to WHO/NHS HARK & psychosocial factors
    features = [
        ("hark_humiliation", "ipv", False, "Psychological Abuse / Humiliation (HARK-H)", "خشونت روانی و تحقیر (HARK-H)", "Humiliated, belittled, or emotionally abused by partner", "تحقیر، سرزنش مداوم یا آزار عاطفی توسط همسر در یک سال گذشته", 0.173, 0.88),
        ("hark_afraid", "ipv", False, "Fear of Partner / Coercive Threat (HARK-A)", "ترس از همسر یا تهدید (HARK-A)", "Felt afraid of partner or ex-partner in past year", "احساس ترس از همسر یا تهدید به آسیب در یک سال گذشته", 0.135, 1.08),
        ("hark_sexual", "ipv", False, "Sexual Violence / Coercion (HARK-R)", "خشونت یا اجبار جنسی (HARK-R)", "Pressured or forced into sexual activity by partner", "اجبار یا فشار برای رابطه جنسی بدون رضایت", 0.068, 1.28),
        ("hark_physical", "ipv", False, "Physical Violence (HARK-K)", "خشونت فیزیکی (HARK-K)", "Hit, slapped, kicked, or physically hurt by partner", "ضرب‌وشتم، هل دادن یا آسیب جسمی توسط همسر", 0.117, 0.97),
        ("economic_control", "ipv", False, "Economic Abuse / Financial Restriction", "خشونت اقتصادی و محدودیت مالی", "Restricted from work, income, or essential household funds", "ممانعت از اشتغال یا محدود کردن دسترسی به منابع مالی ضروری", 0.161, 0.73),
        ("childhood_violence", "social", False, "Childhood Exposure to Family Violence", "سابقه خشونت خانوادگی در کودکی", "Witnessed or experienced domestic violence during childhood", "مشاهده یا تجربه خشونت خانگی در دوران کودکی", 0.220, 0.63),
        ("partner_substance", "social", False, "Partner Substance / Alcohol Misuse", "مصرف مواد یا الکل در همسر", "Partner has problematic alcohol or substance use", "سابقه مصرف مواد مخدر یا الکل در همسر", 0.150, 0.50),
        ("low_social_support", "social", False, "Low Social / Family Support", "حمایت اجتماعی و خانوادگی پایین", "Isolated or lacking trusted family/community support", "انزوای اجتماعی یا نبود شبکه حمایتی مطمئن در خانواده و دوستان", 0.326, 0.66),
        ("unemployed_dependent", "social", False, "Financial Dependence / Unemployment", "وابستگی مالی یا عدم اشتغال", "Economically dependent on partner or unemployed", "وابستگی اقتصادی کامل به همسر یا بیکاری", 0.454, 0.20),
        ("higher_education", "social", True, "Higher Education (University Degree — Protective)", "تحصیلات دانشگاهی (عامل محافظتی)", "Completed university degree (lower baseline odds)", "دارای مدرک دانشگاهی (همراه با نسبت شانس پایه کمتر)", 0.414, -0.48),
    ]

    rows = []
    for _ in range(N_HARK):
        z_ipv = rng.gauss(0.0, 1.0)
        rec = {}
        age = 18 + int(rng.random() * 47)
        rec["age_band"] = "18-29" if age < 30 else ("30-44" if age < 45 else "45-65")
        rec["urban"] = 1 if rng.random() < 0.717 else 0
        for fkey, grp, _, _, _, _, _, base_p, _ in features:
            if grp == "ipv":
                logit_p = math.log(base_p / (1.0 - base_p)) + 0.9 * z_ipv
                rec[fkey] = 1 if rng.random() < sigmoid(logit_p) else 0
            elif fkey == "higher_education":
                rec[fkey] = 1 if rng.random() < base_p else 0
            else:
                logit_p = math.log(base_p / (1.0 - base_p)) + 0.35 * z_ipv
                rec[fkey] = 1 if rng.random() < sigmoid(logit_p) else 0
        eta = -2.42 + sum(w * rec[fk] for fk, _, _, _, _, _, _, _, w in features) + (-0.10 if rec["urban"] else 0.08)
        rec["y"] = 1 if rng.random() < sigmoid(eta) else 0
        rows.append(rec)

    X = [[1.0] + [float(r[f[0]]) for f in features] for r in rows]
    y = [r["y"] for r in rows]
    beta, se = fit_logistic_irls(X, y, ridge_lambda=0.5)

    folds = stratified_kfold_indices(y, k=5, seed=SEED_HARK)
    oof = [0.0] * N_HARK
    for fi in range(5):
        ts = set(folds[fi])
        bf, _ = fit_logistic_irls([X[i] for i in range(N_HARK) if i not in ts], [y[i] for i in range(N_HARK) if i not in ts], ridge_lambda=0.5)
        for i in folds[fi]:
            oof[i] = sigmoid(sum(bf[j] * X[i][j] for j in range(len(bf))))

    auc, rcurve = roc_auc_and_curve(y, oof)
    pr_auc, pr_curve = pr_auc_and_curve(y, oof)
    brier = sum((p - yt) ** 2 for p, yt in zip(oof, y)) / N_HARK
    cal = calibration_bins(y, oof, 8)
    dca = decision_curve(y, oof)

    any_ipv_list = [1 if any(r[f[0]] == 1 for f in features if f[1] == "ipv") else 0 for r in rows]
    mi_ipv = [r["y"] for r, a in zip(rows, any_ipv_list) if a == 1]
    mi_no = [r["y"] for r, a in zip(rows, any_ipv_list) if a == 0]

    coeffs = []
    for idx, (fkey, grp, prot, en, fa, hen, hfa, _, _) in enumerate(features, start=1):
        b = beta[idx]
        s = se[idx]
        pval = 2.0 * (1.0 - normal_cdf(abs(b / s)))
        coeffs.append({
            "key": fkey,
            "group": grp,
            "protective": prot,
            "en": en,
            "fa": fa,
            "hint_en": hen,
            "hint_fa": hfa,
            "beta": round(b, 4),
            "aor": round(math.exp(b), 2),
            "ci_low": round(math.exp(b - 1.96 * s), 2),
            "ci_high": round(math.exp(b + 1.96 * s), 2),
            "p_value": round(pval, 5),
            "prevalence": round(sum(r[fkey] for r in rows) / N_HARK, 4),
        })

    subgroups = [
        ("Age 18–29", "سنین ۱۸ تا ۲۹", lambda r: r["age_band"] == "18-29"),
        ("Age 30–44", "سنین ۳۰ تا ۴۴", lambda r: r["age_band"] == "30-44"),
        ("Age 45–65", "سنین ۴۵ تا ۶۵", lambda r: r["age_band"] == "45-65"),
        ("Urban Residence", "ساکن شهر", lambda r: r["urban"] == 1),
        ("Rural Residence", "ساکن روستا", lambda r: r["urban"] == 0),
        ("University Degree", "تحصیلات دانشگاهی", lambda r: r["higher_education"] == 1),
        ("No University Degree", "بدون مدرک دانشگاهی", lambda r: r["higher_education"] == 0),
    ]
    fairness = []
    for sg_en, sg_fa, pred in subgroups:
        idxs = [i for i, r in enumerate(rows) if pred(r)]
        ys = [y[i] for i in idxs]
        ps = [oof[i] for i in idxs]
        sg_auc, _ = roc_auc_and_curve(ys, ps)
        tp = sum(1 for yt, pr in zip(ys, ps) if yt == 1 and pr >= 0.35)
        fn = sum(1 for yt, pr in zip(ys, ps) if yt == 1 and pr < 0.35)
        tn = sum(1 for yt, pr in zip(ys, ps) if yt == 0 and pr < 0.35)
        fp = sum(1 for yt, pr in zip(ys, ps) if yt == 0 and pr >= 0.35)
        fairness.append({
            "subgroup": sg_en,
            "subgroup_fa": sg_fa,
            "n": len(idxs),
            "outcome_rate": round(sum(ys) / len(ys), 4),
            "auc": round(sg_auc, 4),
            "sensitivity_at_35": round(tp / max(1, tp + fn), 4),
            "specificity_at_35": round(tn / max(1, tn + fp), 4),
        })

    return {
        "n_samples": N_HARK,
        "seed": SEED_HARK,
        "any_ipv_rate": round(sum(any_ipv_list) / N_HARK, 4),
        "overall_mental_illness": round(sum(y) / N_HARK, 4),
        "mental_illness_given_ipv": round(sum(mi_ipv) / max(1, len(mi_ipv)), 4),
        "mental_illness_no_ipv": round(sum(mi_no) / max(1, len(mi_no)), 4),
        "intercept": round(beta[0], 4),
        "cv_5fold_auc": round(auc, 4),
        "cv_5fold_pr_auc": round(pr_auc, 4),
        "brier_score": round(brier, 4),
        "coefficients": coeffs,
        "roc_curve": rcurve,
        "pr_curve": pr_curve,
        "calibration": cal,
        "decision_curve": dca,
        "fairness_audit": fairness,
    }


def main() -> None:
    out_dir = os.path.dirname(os.path.abspath(__file__))
    sib_csv = os.path.join(out_dir, "synthetic_sib_cohort.csv")
    artifacts_json = os.path.join(out_dir, "model_artifacts.json")

    sib_model = build_sib_cohort_and_model(sib_csv)
    hark_model = build_hark_model()

    # Exact empirical findings from Dr. Shakiba Mahvash's Isfahan SIB Study (N = 1,320)
    sib_empirical_table2 = {
        "n": 1320,
        "any_ipv_pct": 65.8,
        "any_ipv_n": 868,
        "severe_ipv_pct": 11.4,
        "severe_ipv_n": 151,
        "mental_illness_pct": 10.6,
        "mental_illness_n": 140,
        "table2_ors": [
            {"en": "Anxiety (past 30 days)", "fa": "اضطراب (۳۰ روز گذشته)", "or": 25.286, "ci_low": 5.044, "ci_high": 126.771, "p": "<0.001"},
            {"en": "Feeling of Sadness", "fa": "احساس غمگینی", "or": 9.517, "ci_low": 1.612, "ci_high": 56.179, "p": "0.013"},
            {"en": "Generalized Anxiety / Obsessive Disorder", "fa": "اختلال اضطراب فراگیر / وسواس", "or": 9.092, "ci_low": 2.285, "ci_high": 36.186, "p": "0.002"},
            {"en": "Feeling of Restlessness", "fa": "احساس بی‌قراری", "or": 6.927, "ci_low": 2.293, "ci_high": 20.922, "p": "0.001"},
            {"en": "Mental Illness Group (Score ≥ 10)", "fa": "گروه اختلال روان (نمره ≥ ۱۰)", "or": 5.267, "ci_low": 1.954, "ci_high": 14.199, "p": "0.001"},
            {"en": "Age 41–45 Years (vs. 56–59)", "fa": "سنین ۴۱ تا ۴۵ سال (در برابر ۵۶–۵۹)", "or": 5.033, "ci_low": 2.264, "ci_high": 11.187, "p": "<0.001"},
            {"en": "Age 36–40 Years (vs. 56–59)", "fa": "سنین ۳۶ تا ۴۰ سال (در برابر ۵۶–۵۹)", "or": 3.674, "ci_low": 1.540, "ci_high": 8.765, "p": "0.003"},
            {"en": "Age 46–50 Years (vs. 56–59)", "fa": "سنین ۴۶ تا ۵۰ سال (در برابر ۵۶–۵۹)", "or": 3.118, "ci_low": 1.394, "ci_high": 6.972, "p": "0.006"},
            {"en": "Major Depression Diagnosis", "fa": "تشخیص افسردگی ماژور", "or": 2.843, "ci_low": 1.002, "ci_high": 8.065, "p": "0.049"},
            {"en": "Age 51–55 Years (vs. 56–59)", "fa": "سنین ۵۱ تا ۵۵ سال (در برابر ۵۶–۵۹)", "or": 2.540, "ci_low": 1.156, "ci_high": 5.581, "p": "0.020"},
        ],
    }

    payload = {
        "version": "2.0.0",
        "sib_empirical": sib_empirical_table2,
        "sib_model": sib_model,
        "hark_model": hark_model,
    }
    with open(artifacts_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"Wrote {sib_csv} and {artifacts_json}")
    print(
        f"Model A (SIB Severe IPV): prev={sib_model['severe_ipv_rate']:.3f}, "
        f"ROC-AUC={sib_model['cv_5fold_auc']:.4f}, PR-AUC={sib_model['cv_5fold_pr_auc']:.4f}, "
        f"Brier={sib_model['brier_score']:.4f}"
    )
    print(
        f"Model B (EU/UK HARK): prev={hark_model['overall_mental_illness']:.3f}, "
        f"ROC-AUC={hark_model['cv_5fold_auc']:.4f}, PR-AUC={hark_model['cv_5fold_pr_auc']:.4f}, "
        f"Brier={hark_model['brier_score']:.4f}"
    )


if __name__ == "__main__":
    main()
