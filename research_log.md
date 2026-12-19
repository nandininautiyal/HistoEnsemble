# Research log: patient-wise robustness benchmark on BreaKHis

A dated record of every run, the decision it led to, and every error found and corrected. Newest status first, then the history in order.

**Authors:** Nandini Nautiyal, Anika Jalan, Aindrila Kundu (NSUT, Delhi)
**Last updated:** 2026-12-19

---

## Current status (2026-12-19)

- **Main result (v4):** 3 seeds × 5 patient-grouped folds × 2 architectures × 4 augmentations = 120 trained models.
- **Confirmatory test passed for 6 of 8 pre-specified comparisons** (seeds 43–44, Holm-corrected). HED training protects against HED shift and transfers to the unseen Reinhard shift; combined augmentation beats the best clean model under Reinhard shift. The clean-data cost of robustness was **not** confirmed.
- **Paper:** IEEE conference-format manuscript updated to v4 (kept outside the repository).
- **Known open issue:** the per-patient shift variant in v4 is flawed (see [Errors and corrections](#errors-and-corrections)); its results are excluded from the paper.

---

## Timeline

| Date | Commit | Milestone |
|---|---|---|
| 2026-10-13 | `19d2e61`–`94c41b1` | Run 1: first patient-wise single-split experiment |
| 2026-10-13 | `d754b77`, `a4c463c` | Run 2: stain shift, adversarial, calibration, selective prediction (fold 0 only) |
| 2026-10-25 | `87ef98e`, `387cb3e` | v3 notebook: 5-fold CV, hypotheses H1–H4, Reinhard shift, CRC, abstention |
| 2026-11-16 | `ec1653f`–`9c65007` | v3 results, README, MIT license |
| 2026-12-18 | `de04bf1`, `6a33b58` | External review; repository reorganised; README rewritten |
| 2026-12-18 11:20 +03 | `4c884a6` | **Primary comparisons pre-specified and committed** (before seeds 43–44 were run) |
| 2026-12-18 | `f077ac2` | Step 2: patient-level metrics + Holm/BH correction on v3 (seed 42, exploratory) |
| 2026-12-18 | `557a126` | v4 notebook: 3 seeds, per-patient shift variant, resumable tagged runs |
| 2026-12-19 | — | v4 run completed (~10 h, 120 runs); confirmatory analysis; paper updated |

---

## Run 1 — first patient-wise baseline (2026-10-13)

**Notebook:** `legacy/notebooks/breast-cancer-detection-breakhis-run-1.ipynb` · **Results:** `legacy/results/run1_single_split/`

**Setup**
- Patient-grouped **single** split with `StratifiedGroupKFold`: about 1/6 of patients to test (13 patients), 1/6 of the rest to validation.
- Patient key = raw id from the file name (81 patients; one id shared by two subtypes, so two patients were merged, which cannot leak).
- 4 models (ResNet50, DenseNet121, EfficientNet-B0, MobileNetV2) × 2 augmentations (`basic`, `strong`), 6 epochs, LR 3e-4, soft-vote ensemble.

**Results**
- Accuracy 0.899–0.961, AUC 0.958–0.991; best DenseNet121 + basic (AUC 0.991).
- Recall 0.93–1.00 but specificity only 0.57–0.89.
- Validation loss rose from epoch 1–3: the models overfit and were over-confident.

**What it taught us**
- A single 13-patient test split can look excellent by chance (in v4, fold AUC ranges from 0.83 to 0.98 depending on which patients are tested).
- High recall with low specificity called for calibration and explicit operating points.
- Training needed lower learning rates, label smoothing and early stopping, not more epochs.

## Run 2 — robustness and reliability extensions (2026-10-13)

**Notebook:** `legacy/notebooks/breast-cancer-detection-breakhis-run-2.ipynb` · **Results:** `legacy/results/run2_fold0_only/`

**Setup**
- Patient-grouped 5-fold split, but **only fold 0** was run (16 test patients).
- 3 models (ResNet50, DenseNet121, EfficientNet-B0) × 4 augmentations (`basic`, `geom`, `jitter`, `hed`).
- Backbone LR 5e-5, head LR 5e-4, label smoothing, ≤ 15 epochs, early stopping on validation AUC.
- Added: test-time HED and colour shifts (5 severities), FGSM/PGD, temperature scaling, validation-chosen high-sensitivity thresholds, risk–coverage curves.

**Results**
- AUC 0.952–0.986 (ensemble 0.986); best single model DenseNet121 + jitter.
- Validation-tuned "99 % sensitivity" thresholds gave only 0.74–0.92 recall on the test patients.
- Temperature scaling did not improve calibration.
- PGD reduced accuracy to about 0 for every model.

**What it taught us**
- The best configuration differed from run 1 (DenseNet121 + basic vs + jitter), so single-split rankings are not trustworthy → multi-fold CV with patient-clustered intervals.
- ColorJitter helped clean accuracy, but its robustness looked family-specific; the stain-shift test was circular (the HED test shift reused the HED training augmentation) → an independent shift family.
- Threshold transfer failed → patient-level conformal risk control.
- Adversarial vulnerability is already documented for pathology → keep only as a sanity check.

## v3 — hypothesis-driven 5-fold study (2026-10-25 to 2026-11-16)

**Notebook:** `notebooks/breakhis-v3-run.ipynb` · **Results:** `results/*.csv`, `figures/*.png`

**Setup**
- Patient key = id + subtype (recovers the documented 82 patients).
- Patient-grouped, class-stratified 5-fold CV (seed 42); validation = ~20 % of training patients.
- 2 models (DenseNet121, EfficientNet-B0) × 4 augmentations (`geom`, `jitter`, `hed`, `both`) = 40 runs.
- Images cached as a uint8 tensor; all augmentation and shifts on the GPU.
- Shift families: HED, ColorJitter, and **Reinhard** (held out: never used in training).
- Patient-clustered bootstrap (500 resamples), Kendall τ ranking stability, three threshold methods (validation-tuned, pooled quantile, patient-level CRC), abstention (MSP vs HED-view vs dihedral-view disagreement), FGSM/PGD sanity check.
- Hypotheses written **before** the run: H1 family-specific transfer, H2 threshold under-delivery, H3 HED disagreement as abstention signal, H4 ranking instability.

**Results (seed 42)**
- Accuracy 0.82–0.88, AUC 0.90–0.94; best DenseNet121 + jitter (AUC 0.938); ensemble did not beat it.
- H1 largely supported, H2 supported, H3 partly supported (only under strong shift), H4 supported (Kendall τ = 0.43).

## External review and restructuring (2026-12-18)

**Review verdict:** a sound workshop-level study, not yet main-track. Main gaps: one seed, two CNNs, one dataset, no external site, no pathology foundation models, image-level metrics only, 48 uncorrected comparisons.

**Repository changes (`de04bf1`, `6a33b58`)**
- Superseded runs moved to `legacy/`; v3 results and figures flattened into `results/` and `figures/`; `*.pkl` ignored.
- README rewritten with the new layout and a roadmap.

**Roadmap agreed** (no new datasets; public ones only if needed): patient-level metrics and multiplicity correction → repeated CV → HED σ sweep → test-time Macenko normalisation → leave-one-magnification-out → frozen foundation-model features → optional public external set.

## Step 2 — patient-level metrics and pre-specified comparisons (2026-12-18)

**Script:** `analysis/step2_patient_level_and_multiplicity.py`

**Pre-specification (`4c884a6`, 2026-12-18 11:20 +03, before seeds 43–44 were run).** Four primary comparisons, each for both architectures (8 tests), on image-level AUC with Holm correction:

| # | Scenario | Comparison | Question |
|---|---|---|---|
| P1 | HED 0.3 | hed − geom | Does HED training protect against HED shift? |
| P2 | Reinhard 1.0 | hed − geom | Does that protection transfer to an unseen stain family? |
| P3 | Reinhard 1.0 | both − jitter | Robust model vs best clean model under unseen shift? |
| P4 | Clean | both − jitter | Does robustness cost clean performance? |

All other comparisons are exploratory (Benjamini–Hochberg q-values). Patient-level metrics (mean probability per patient) are secondary.

**Exploratory result on v3 seed 42 (`f077ac2`)**
- 7 of 8 primary tests significant after Holm; EfficientNet "clean: both − jitter" was not (p = 0.19).
- Patient-level effects were smaller and mostly not significant; patient-level clean AUC 0.95–0.98.
- Observation: shifts drawn independently per image partly cancel when a patient's images are averaged → motivated a per-patient shift variant in v4.

## v4 — repeated cross-validation (2026-12-18 to 2026-12-19)

**Notebook:** `notebooks/breakhis-v4.ipynb` · **Results:** `results/v4/`, `figures/v4/`

**Changes from v3**
- Seeds 42, 43, 44 (three different patient-to-fold assignments; 15 test folds, 120 runs). Seed 42 was re-run so all runs share the same code.
- Per-patient shift variants `HED_pt`, `ColorJitter_pt`, `Reinhard_pt` added alongside the unchanged per-image shifts.
- Run pickles tagged `v4_…` and resumable from attached Kaggle datasets; quick-test runs isolated in `runs_quick/`.
- Total GPU time ≈ 10 h on Kaggle.

**Descriptive results (all 3 seeds, per-image shifts)**

| Finding | Value |
|---|---|
| Clean AUC (8 configs) | 0.903–0.936; best DenseNet121 + jitter 0.936 |
| Ensemble AUC | 0.941 (within fold noise of the best single model) |
| Kendall τ across 15 folds | 0.13 (seed 42: 0.47; seeds 43, 44: −0.01, −0.06) |
| Fold AUC range | 0.83–0.98; every config ranks last in at least one fold |
| Reinhard 1.0 AUC drop | geom 0.27–0.28 · jitter 0.24–0.26 · hed 0.16–0.21 · both 0.12–0.16 |
| Validation-tuned miss rate at α = 0.02–0.05 | 1.4–2.7 × target |
| CRC specificity at α = 0.02 | 0.14–0.20 |
| Temperature scaling | improved ECE in 34 % of runs (mean +0.015) |
| HED-view abstention beats MSP | 28 % clean · 92 % Reinhard 1.0 · 89 % HED 0.3 |

**Confirmatory result (seeds 43–44 only; 2,000 bootstrap resamples; Holm over 8 tests)**

| # | DenseNet121 ΔAUC [95 % CI], Holm p | EfficientNet-B0 ΔAUC [95 % CI], Holm p | Verdict |
|---|---|---|---|
| P1 | +0.089 [0.063, 0.118], < 0.001 | +0.066 [0.051, 0.081], < 0.001 | Confirmed |
| P2 | +0.110 [0.078, 0.146], < 0.001 | +0.076 [0.058, 0.094], < 0.001 | Confirmed |
| P3 | +0.101 [0.079, 0.127], < 0.001 | +0.086 [0.065, 0.108], < 0.001 | Confirmed |
| P4 | −0.017 [−0.035, 0.000], 0.110 | −0.014 [−0.031, 0.005], 0.135 | Not confirmed |

At patient level (secondary), P2 and P3 hold for both architectures, P1 for DenseNet121 only.

## Paper (2026-12-19)

The IEEE-format manuscript was updated from the v3 draft to v4:
- 120 models, 15 folds; exploratory–confirmatory design section; confirmatory table; patient-level table.
- Figures regenerated from the v4 CSVs (`figures/v4/`): ranking stability (15 folds), shift curves (per-image shifts only), threshold transfer (ensemble). `abstention_curves.png` taken from the v4 notebook output.
- Transfer-matrix figure dropped (it duplicated the AUC-drop table).
- Four references added: Varma & Simon 2006, Bouthillier et al. 2021, Holm 1979, Benjamini & Hochberg 1995.

---

## Errors and corrections

| Date found | Error | Effect | Correction |
|---|---|---|---|
| 2026-12-19 | **Per-patient shift reused the same random draws in every fold and seed.** The generator was seeded only by shift type and severity, so the first patient of every fold got the same draw. With ~16 patients per fold, one draw set at severity 0.2 happened to separate classes. | `HED_pt` AUC at 0.2 (0.947) exceeded clean AUC (0.919); per-patient curves non-monotonic. Per-image results unaffected (they average over ~1,600 images). | Per-patient results excluded from the paper. Fix planned for v5: seed by (seed, fold, shift type), common random numbers across severities, several repeats. |
| 2026-12-19 | **Run 1 mislabelled as "image-level split"** in the README and folder name (`legacy/results/run1_image_level`) during the 2026-12-18 restructuring. The notebook actually used a patient-grouped single split. | Wrong description of the project history; implied leakage that did not happen. | Folder renamed `run1_single_split`; README corrected; this log records the true setup. Run 1's high accuracy is explained by a small, easy test split, not leakage. |
| 2026-12-19 | Paper draft claimed `jitter` was "no more stain-robust than geom". | With 3 seeds, jitter − geom under HED/Reinhard shift is +0.02 to +0.06 AUC (CIs exclude 0). | Reworded: jitter is *barely* more robust; most of its advantage under shift is its clean-data advantage carried over (its AUC drop is nearly as large as geom's). |
| 2026-12-19 | v3 conclusion "robustness costs 0.027 clean AUC (DenseNet)". | Not confirmed in seeds 43–44 (Holm p = 0.11). | Paper now states no confirmed clean-data cost. |
| 2026-12-18 | `.gitignore` written as UTF-16 by PowerShell `echo >>`, so git ignored it. | A `.pkl` file showed as untracked. | Rewritten with `Set-Content -Encoding ascii`. |

---

## Decisions

| Date | Decision | Reason |
|---|---|---|
| 2026-10-13 | Patient-grouped splits from run 1 onward | Avoid patient leakage common in BreaKHis papers |
| 2026-10-25 | Move from single split to 5-fold CV | Rankings flipped between runs 1 and 2 |
| 2026-10-25 | Add Reinhard as a held-out shift | Run 2's stain test was circular |
| 2026-10-25 | Adversarial attacks reduced to a sanity check | Already documented for pathology |
| 2026-12-18 | No new datasets; only public ones if needed | Scope set by the authors |
| 2026-12-18 | Pre-specify 4 primary comparisons before new seeds | Separate exploratory from confirmatory evidence |
| 2026-12-18 | Image-level AUC with patient-clustered bootstrap as primary metric; patient level secondary | Patient-level AUC has only 82 points and saturates near 0.97 |
| 2026-12-19 | Write up v4 now; v5 and later steps become future work | Paper needed for the supervisor the same day |

---

## Open items and next steps

| # | Step | GPU | Status |
|---|---|---|---|
| 1 | v5: fix per-patient shift; save model weights; test-time Macenko normalisation | ~10–11 h | Not started |
| 2 | HED σ sweep (0.05, 0.2, 0.4), EfficientNet-B0, 3 seeds | ~2–3 h | Not started |
| 3 | Leave-one-magnification-out (real within-dataset shift) | ~4–5 h | Not started |
| 4 | Frozen pathology foundation-model features + linear probe | ~3–4 h | Not started; check model access terms first |
| 5 | Optional public external set (BACH or BreCaHAD) | < 1 h | Optional |
| 6 | Paired bootstrap for the abstention comparison | CPU | Not started |

---

## Where everything is

| Path | Contents |
|---|---|
| `notebooks/breakhis-v4.ipynb` | Main notebook (v4) |
| `notebooks/breakhis-v3-run.ipynb` | v3 notebook, executed (seed 42) |
| `analysis/step2_patient_level_and_multiplicity.py` | Patient-level metrics; pre-specified primary comparisons; Holm/BH |
| `results/v4/`, `figures/v4/` | v4 CSVs and figures |
| `results/*.csv`, `figures/*.png` | v3 CSVs and figures; step-2 outputs on seed 42 |
| `legacy/` | Runs 1 and 2 (superseded) |
| Kaggle datasets `breakhis-v3-runs`, `breakhis-v4-runs` | Per-run prediction pickles (not in git) |