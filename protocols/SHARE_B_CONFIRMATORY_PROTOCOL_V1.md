# Pre-Registered Confirmatory Protocol: Sealed Share-B One-Shot Validation (V1.0)

**Status:** `LOCKED_PRE_UNSEAL` (Share B has **NEVER** been accessed, queried, enumerated, or inspected.)  
**Repository / Commit Basis:** `codas-v10-discovery` (`v10.1-discovery`, `c34c4e9`)  
**Canonical Split Predicate (Park-Miller Hash):**
- Share A (Discovery, Closed): `MOD(MOD(MOD(MOD(MOD(person_id, 2147483647) * 48271, 2147483647) * MOD(MOD(person_id, 2147483647) * 48271, 2147483647), 2147483647) * 48271, 2147483647), 1000) >= 500`
- Share B (Confirmatory Holdout, Sealed): Same expression `< 500`
- Hard assertion at build time: `len(set(share_a_ids) & set(share_b_ids)) == 0`.

---

## 1. Governance & Zero-Leakage Rules

1. **Single-Shot Execution Only:** Share B may be unsealed **exactly once** after explicit written user approval of this SHA-256-locked protocol. No post-hoc feature tuning, covariate swapping, subgroup shopping, or threshold adjustment is permitted after Share-B unsealing.
2. **Identical Preprocessing & Censoring Pipeline:** Share-B cohorts (`t2d_osa_full` and `osa_full`) MUST be built by the exact same deterministic pipeline (`build_share_a_expanded_pan_disease.py` parameterized with `--split share_b`), including:
   - Sentinel masking (`uint8 == 255` masked to `NaN`) on 1-min HR/Steps;
   - Administrative censoring at `<= 2,500` days; zero fabricated 365-day follow-up;
   - Unit-verified baseline labs (`HbA1c` concept units `{8554, 8737, 9225}`) with same-day median deduplication;
   - Real Fitbit `device_version` / `fitbit_device_gen` / `fitbit_device_switched_in_window` from `device` table and smoking/alcohol from `ds_survey`.
3. **AoU Privacy Compliance:** All participant-level rows and raw logs remain strictly inside AoU Workbench. Any subgroup count in `1..20` is masked as `<=20`.
4. **Full Outcome Reporting:** Whether each hypothesis is `CONFIRMED`, `PARTIAL`, or `FALSIFIED`, all primary and secondary Share-B results MUST be reported verbatim in the manuscript without selective omission.

---

## 2. Pre-Registered Hypotheses & Multiplicity Control

Total primary confirmatory family: **$K = 2$ primary clinical hypotheses** (Bonferroni two-sided $\alpha = 0.025$ each; family-wise error rate $\text{FWER} \le 0.05$) plus **$1$ methodological replication test** (two-sided $\alpha = 0.05$).

### Primary Hypothesis 1 (`H-Confirm-1`): Obesity-Localized, OSA-Independent Nocturnal RHR → Incident T2D
- **Cohort:** Share-B `t2d_osa_full`, **observed-BMI complete cases** (`baseline_bmi` non-null) restricted to **obese adults without diagnosed OSA** (`baseline_bmi >= 30` AND `diagnosed_osa_indicator == 0`).
- **Exposure:** `nocturnal_rhr_bpm` (standardized per 1-SD within Share-B analysis sample).
- **Outcome:** Time to EHR-coded `incident_t2d` (`followup_days <= 2,500`).
- **Locked Covariate Set (all available non-constant confounders):** `age_at_anchor`, `sex_female`, `baseline_bmi`, `baseline_sbp`, `baseline_htn`, `baseline_cvd`, `baseline_ckd`, `baseline_copd`, `med_any_antihypertensive`, `med_statin`, `prior_ehr_visits_1y`, `wear_valid_days`, `smoking_ever`, `smoking_current`, `alcohol_freq_score`, `fitbit_device_gen`, `fitbit_device_switched_in_window` (17 covariates; `diagnosed_osa_indicator` is constant `0` in this stratum).
- **Pre-Registered Direction:** Positive (`HR > 1.0`).
- **Primary Decision Rule:**
  - `CONFIRMED`: `HR > 1.0` AND two-sided $p < 0.025$ in `BMI >= 30, OSA = 0` complete cases, AND consistent positive direction (`HR > 1.0`) in 365-day landmark lag sensitivity.
  - `FALSIFIED`: `HR <= 1.0` OR $p \ge 0.025$.
- **Pre-Registered Secondary Checks (Descriptive / Mechanistic):**
  1. Overall Share-B `t2d_osa_full` observed-BMI complete cases (`ALL_CC`, 18 confounders including `diagnosed_osa_indicator`).
  2. Non-obese stratum (`BMI < 30`) and formal `nocturnal_rhr_bpm × (BMI >= 30)` interaction test (testing obesity localization).
  3. 5-fold participant-grouped CV `ΔC-index` over clinical-only `M0` (in-fold standardization).
  4. Negative control `neg_ctrl_injury` (expect null, $p > 0.05$).

### Primary Hypothesis 2 (`H-Confirm-2`): Daytime Sedentary Bout Variability → Incident OSA Beyond Incumbents
- **Cohort:** Share-B `osa_full`, **observed-BMI complete cases** (`baseline_bmi` non-null).
- **Exposure:** `prosp_sedentary_bout_cv` (standardized per 1-SD within Share-B analysis sample).
- **Outcome:** Time to EHR-coded `incident_osa` (`followup_days <= 2,500`).
- **Locked Covariate Set (17 confounders + 2 incumbents):** `age_at_anchor`, `sex_female`, `baseline_bmi`, `baseline_sbp`, `baseline_htn`, `baseline_cvd`, `baseline_ckd`, `baseline_copd`, `med_any_antihypertensive`, `med_statin`, `prior_ehr_visits_1y`, `wear_valid_days`, `smoking_ever`, `smoking_current`, `alcohol_freq_score`, `fitbit_device_gen`, `fitbit_device_switched_in_window`, PLUS wearable incumbents `nocturnal_rhr_bpm` and `act_steps_mean`.
- **Pre-Registered Direction:** Positive (`HR > 1.0`).
- **Primary Decision Rule:**
  - `CONFIRMED`: `HR > 1.0` AND two-sided $p < 0.025$ on observed-BMI complete cases adjusted for all 17 confounders + 2 incumbents, AND consistent positive direction (`HR > 1.0`) at 365-day landmark lag.
  - `FALSIFIED`: `HR <= 1.0` OR $p \ge 0.025$.
- **Pre-Registered Secondary Checks (Descriptive / Disambiguation):**
  1. 180-day and 365-day landmark lag HRs; drug-naive observed-BMI complete cases (`med_any_antihypertensive == 0` & `med_sedative_hypnotic == 0`).
  2. 5-fold participant-grouped CV `ΔC-index` and DCA net benefit over `M1` (17 confounders + `nocturnal_rhr_bpm` + `act_steps_mean`).
  3. Negative control `neg_ctrl_injury` (expect null, $p > 0.05$).
  4. Mechanistic disambiguation (exploratory secondary): compare `prosp_sedentary_bout_cv` against prolonged-sitting tail duration (`% waking sedentary time in >=60-min uninterrupted bouts`) if extracted identically from Share-B 1-min steps.

### Methodological Replication Check (`H-Method-1`): Reproducibility of the Informative Missing-BMI × Follow-Up Trap
- **Cohort:** Share-B `osa_full` (all rows vs. observed-BMI complete cases).
- **Tests:**
  1. Spearman correlation between `baseline_bmi_is_missing` and `followup_days` (Share A: $\rho = 0.3151, p < 10^{-16}$).
  2. Comparison of `act_steps_mean` → `incident_osa` under pooled MI vs. strict observed-BMI complete cases (Share A: MI `HR = 0.841, p = 0.0028` vs. obs-BMI CC `HR = 0.893, p = 0.129`).
- **Purpose:** Independently verify that CoDaS's autonomously discovered methodological artifact generalizes out-of-sample on Share B.

---

## 3. Execution Gate

- **Current Status:** `AWAITING_USER_APPROVAL_AND_HASH_LOCK`
- Do **NOT** run any Share-B BigQuery or cohort-build script until:
  1. This file is committed to git and its SHA-256 digest is recorded;
  2. The user explicitly authorizes single-shot Share-B unsealing and BigQuery extraction cost (`~$0.11` estimated from Share-A parity).
