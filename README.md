# SafeMind-IPV v2.0

**Iran-First Bilingual (English & Persian RTL) Explainable AI Prototype for Intimate Partner Violence (IPV) Case-Finding & Mental Health**

- **Author:** Dr. Shakiba Mahvash, MD (Shahid Sadoughi University of Medical Sciences)
- **Live Interactive Demo:** https://shakibamahvash.github.io/safemind-ipv/
- **ORCID:** https://orcid.org/0009-0003-6496-6285
- **Google Scholar:** https://scholar.google.com/citations?user=AO-m584AAAAJ&hl=en
- **Contact:** mhvshakiba1998@gmail.com

> **Research & Educational Prototype Only:** Not a CE-marked medical device under EU MDR (2017/745). Executes 100% client-side in the browser with zero PII storage, zero external network requests after load, and an instant **Quick Exit (`Esc`)** wipe-and-redirect safety mechanism.

---

## Empirical Study Foundation

Grounded in Dr. Shakiba Mahvash's primary-care cross-sectional study of **1,320 women aged 30–59 years** registered in Iran's Integrated Health System (**SIB**) in Isfahan:

- **65.8% (n = 868)** reported a history of IPV; **11.4% (n = 151)** experienced severe IPV (`score >= 10`)
- Peak vulnerability occurred at **41–45 years** (`OR = 5.03, 95% CI: 2.26–11.19`)
- Severe IPV showed extreme associations with **anxiety** (`OR = 25.29, 95% CI: 5.04–126.77`), **sadness** (`OR = 9.52`), and **restlessness** (`OR = 6.93`)

**Zero Real Patient Data Uploaded:** No real SIB records are stored or deployed. `train_model.py` generates reproducible synthetic cohorts (`N = 2,500`) to demonstrate privacy-preserving case-finding and European regulatory readiness.

---

## What's New in SafeMind-IPV v2.0

1. **Dual-Model Architecture (`Model A + Model B`):**
   - **Model A (Default — Isfahan SIB Case-Finding Model):** Uses the **SIB 6-item past-month mental distress Likert scale (`0–24`, `>=10` threshold: `Anxiety`, `Frustration`, `Irritability`, `Sadness`, `Feelings of worthlessness`, `Difficulty performing daily activities` — no `Restlessness`)**, age bracket (`30–59`), physician diagnosis (`Major Depression`, `Generalized Anxiety / Obsessive Disorder`), and optional confidential **4-item SIB IPV scorer (`0–16`)**, fitted via **L2-regularized IRLS logistic regression (`lambda = 1.0`)** to stabilize sparse-cell confidence intervals.
   - **Model B (EU/UK HARK + Economic Control Expansion):** 10-feature international HARK + psychosocial expansion cohort.
2. **Working Clinical Safety Tools:**
   - One-click **Quick Exit (`Esc` key or red header button)** that clears in-memory state and redirects via `window.location.replace(...)` so Back navigation does not reopen the screener.
   - **4-Region WHO LIVES Referral Switcher:** Iran MOHME PHC & **123**, UK NHS IRIS & **0808 2000 247**, Germany **Hilfetelefon 116 016**, Belgium **1712 / 112**.
   - **Copy De-Identified Clinical Summary** button (zero PII clipboard handoff note).
3. **Upgraded Validation & Explainability Suite:**
   - **5-fold stratified CV ROC-AUC**, **Precision-Recall AUC (`PR-AUC`)**, **Brier Score**, **8-bin Calibration Plot**, **Decision Curve Analysis (DCA Net Benefit)** across `5%–50%` thresholds, **Subgroup Fairness Audit**, and side-by-side real Table 2 (`N = 1,320`) vs. synthetic L2 (`N = 2,500`) forest plots.

---

## Reproducing Model Artifacts Locally (Zero Dependencies)

Requires Python 3.8+ (standard library only — no `pip install` needed):

```bash
python3 train_model.py
```

Outputs `model_artifacts.json` and `synthetic_sib_cohort.csv`.
