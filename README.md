# SafeMind-IPV — Iran-First & EU-Ready Explainable AI for Domestic Violence & Mental Health

**Author:** Dr. Shakiba Mahvash, MD (School of Medicine, Isfahan University of Medical Sciences)  
**GitHub:** https://github.com/shakibamahvash/safemind-ipv  
**Live Demo (once GitHub Pages is enabled):** https://shakibamahvash.github.io/safemind-ipv/  
**Domain:** Psychiatric Epidemiology · Public Health · Responsible Clinical AI

> **Regulatory & Research Disclaimer:** SafeMind-IPV is an open-source **research and educational prototype** trained on a reproducible, literature-calibrated synthetic cohort (`N = 2,500`). It runs **100% offline client-side** with zero PII collection or server transmission (GDPR Art. 25 Privacy-by-Design). It is **not** a CE-marked medical device under EU MDR (2017/745) and must not be used for standalone clinical diagnosis.

---

## Why Iran-First, Engineered for EU Expansion?

1. **Immediate Utility in Iran:** Built directly from primary care experience in Isfahan Province (*Tarh*), featuring a **Bilingual English / Persian (فارسی, full RTL)** interface, offline-first zero-server privacy for low-bandwidth Iranian PHC clinics (*Khaneh-ye Behdasht* / urban health centers), and referral mapping to **MOHME Mental Health Psychologists** and **Iran Social Emergency 123 (*Orzhans-e Ejtemaei*)**.
2. **EU Regulatory Readiness from Day 1:** Explicitly architected around **EU MDR (2017/745)** research-only boundaries, **EU AI Act (2024/1689)** transparency & human-in-the-loop oversight, **GDPR (2016/679)** zero-PII client-side execution, and **Istanbul Convention / UK NHS IRIS** cross-population adaptation.
3. **Reproducible Epidemiology & Fairness Audit (`train_model.py`):**
   - Pure Python 3 (zero external dependencies) IRLS multivariable Logistic Regression with **Adjusted Odds Ratios & 95% CIs**.
   - **5-fold stratified CV ROC-AUC = 0.776**, **Brier score = 0.143**, octile calibration, per-patient **SHAP-style log-odds waterfall**, and **subgroup fairness auditing** across age, urban/rural residence, and education.

## Quick Start & GitHub Pages Deployment

```bash
python3 train_model.py   # regenerates synthetic_ipv_cohort.csv & model_artifacts.json
```

To publish live on `https://shakibamahvash.github.io/safemind-ipv/`:
1. Create a public repo named `safemind-ipv` under `github.com/shakibamahvash`.
2. Upload all 7 files (`index.html`, `train_model.py`, `model_artifacts.json`, `synthetic_ipv_cohort.csv`, `README.md`, `LICENSE`, `.gitignore`).
3. Enable **Settings → Pages → Branch: `main` / `/ (root)` → Save**.
