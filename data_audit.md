# Data audit: missing and inconsistent values

Files checked: `df_final.csv` (400 patients, 39 columns) and the BICAR-ICU source files.

No value was modified during this audit.

## Summary

| Issue | Patients affected | Severity |
|---|---|---|
| Impossible biological values (PaO₂/FiO₂ or lactate ≤ 0) | 17 (18 values) | High |
| Blood gases inconsistent with each other (Henderson-Hasselbalch) | 111 | High |
| Respiratory SOFA inconsistent with PaO₂/FiO₂ | 268 | High |
| Renal SOFA inconsistent with creatinine | 273 | High |
| Cardiovascular SOFA ≥ 3 without vasopressor | 82 | High |
| Pneumonia in patients who died on day 1 or day 2 | 27 | High |
| Inclusion criteria not met (pH, PaCO₂) | 25 | Medium |
| Non-intubated patients with respiratory SOFA ≥ 3 | 26 | Medium |
| Medical history items inconsistent with each other | 27 | Low |

## 1. Missing data

- `df_final.csv` contains no empty cell.
- The inclusion, admission, biology, SOFA, randomisation and nosocomial infection files are complete. Each contains 400 unique identifiers, with no duplicates.
- Missing values in the source files only concern follow-up. These columns are removed by `data_preparation.py`:
  - `KIDNEY_FAILURE.csv`: `RRT_YN_D1` to `RRT_YN_D28` are missing for 139 patients.
  - `VITAL_STATUS.csv`: missing values increase day by day, from 64 on day 2 to 272 on day 28.
- Only one missing value is created by the analysis. Patient **376** has a PaO₂/FiO₂ ratio equal to 0. This zero is recoded as missing:
  - the patient is excluded from the regressions, which are therefore fitted on 399 patients;
  - the patient is kept in the FAMD after imputation.

## 2. Impossible biological values

These values are currently kept in all models.

**Negative or zero PaO₂/FiO₂**

| SUBJID | PaO₂/FiO₂ | Respiratory SOFA | INCL_IMV |
|---|---|---|---|
| 318 | −37 | 3 | 1 |
| 74 | −12 | 2 | 1 |
| 341 | −70 | 2 | 1 |
| 376 | 0 (recoded as missing) | 2 | 1 |

**Negative or zero lactate**

- 14 patients have a lactate ≤ 0.
- Observed values: −3.6; −3.3; −2.3; −2.3; −1.9; −1.5; −1.1; −0.7; −0.5; −0.3; −0.3; −0.1; −0.1; 0.0.

**Very high PaO₂/FiO₂**

| SUBJID | PaO₂/FiO₂ | Respiratory SOFA |
|---|---|---|
| 371 | 573 | 2 |
| 339 | 507 | 2 |

These values are possible under hyperoxia, but remain inconsistent with a respiratory SOFA of 2.

## 3. Inclusion criteria

This check assumes the BICAR-ICU inclusion criteria: pH ≤ 7.20, PaCO₂ ≤ 45 mmHg, bicarbonate ≤ 20 mmol/L, and SOFA ≥ 4 or lactate ≥ 2 mmol/L.

| Criterion | Not met | Observed range |
|---|---|---|
| pH ≤ 7.20 | 11 | 7.06 to 7.23 |
| PaCO₂ ≤ 45 mmHg | 15 | 22 to 50 |
| Bicarbonate ≤ 20 mmol/L | 0 | 6 to 18 |
| SOFA ≥ 4 or lactate ≥ 2 | 0 | — |

## 4. Blood gases inconsistent with each other

The pH was recomputed with the Henderson-Hasselbalch equation: `6.1 + log10(HCO₃⁻ / (0.03 × PaCO₂))`.

- **111 patients** show a difference of more than 0.1 between the measured and the recomputed pH, with differences up to ±0.28.
- On real measurements, the expected difference does not exceed a few hundredths.

## 5. SOFA scores inconsistent with other variables

**Respiratory SOFA**

- It does not match the PaO₂/FiO₂ ratio for **268 of 400 patients**.
- 26 patients have a PaO₂/FiO₂ ≥ 400 and a respiratory SOFA of 2 or 3.
- 26 non-intubated patients (`INCL_IMV = 0`) have a respiratory SOFA ≥ 3, a level that implies ventilatory support.

**Renal SOFA**

- It does not match creatinine for **273 patients**.
- 49 patients have a creatinine between 1.2 and 2 mg/dL and a renal SOFA of 0.
- 32 patients have a creatinine ≥ 2 mg/dL and a renal SOFA of 0.
- `INCL_AKIN` and the renal SOFA are not associated.

**Cardiovascular SOFA**

- 82 patients without vasopressors have a score of 3 or 4, a level that implies vasopressors.
- 3 patients on vasopressors have a score of 0 or 1.

## 6. Medical history

- `ATCD_Cirrhosis` and `ATCD_Severe_liver_insufficiency` are not associated. 19 patients have severe liver insufficiency without cirrhosis.
- 8 patients have chronic respiratory insufficiency without COPD. This is possible, but worth noting.

## 7. Outcome `PNEUMONIA_YN` and early deaths

- **Pneumonia occurring too early.** 94 patients die on day 1 or day 2, and 27 of them have pneumonia. Hospital-acquired pneumonia usually requires more than 48 hours of hospitalisation.
- **Competing risk.** A patient who dies early has no time to develop pneumonia, yet is coded 0, which biases the outcome.
- **Death counts to be checked.**
  - 279 patients have at least one recorded date of death, including 64 on day 1.
  - This total seems high. The definition of the `DEATH_DATE_Dx` columns remains to be checked.

## 8. Consistent variables

- `ADMIN_MEDICAL + ADMIN_SURGICAL = 1` for all patients.
- `AGE_CLASS` agrees with `BIRTH`. The overlap on 1958–1959 is explained by the inclusion date.
- BMI (16.2 to 34.9), bicarbonate, BUN and creatinine (0.4 to 3.0) stay within plausible ranges.
- SOFA scores and `BIRTH` are all integers.
- Binary variables are all coded 0/1.

## 9. Recommendations

1. **Recode impossible values as missing.** The 17 values concerned are the 3 negative PaO₂/FiO₂ ratios and the 14 lactates ≤ 0, in addition to the zero already recoded. Then exclude the affected patients or impute.
2. **Choose between SOFA scores and raw measurements.** The two often contradict each other. Putting both in the same model adds noise and collinearity.
3. **Run a sensitivity analysis on early deaths.** For example, exclude patients who died within 48 hours. A competing-risks model is another option.
4. **Flag the 25 patients outside the inclusion criteria.** These are the patients with pH > 7.20 or PaCO₂ > 45 (one patient meets both). They can also be excluded in a sensitivity analysis.
5. **Keep in mind that the data appear simulated or noisy.** Expected clinical associations are often absent, so the clinical interpretation of the odds ratios should remain cautious.
