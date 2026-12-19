# Patient-Wise Robustness Benchmark on BreaKHis

Benign vs. malignant classification on **BreaKHis** with ImageNet-pretrained CNNs, evaluated strictly at the **patient level** with repeated cross-validation. The project asks four questions that single-split accuracy tables cannot answer:

1. How stable are model rankings across patient folds?
2. Does augmentation-induced stain robustness transfer across shift families, including one never used in training?
3. Do validation-tuned sensitivity targets hold on new patients?
4. Is disagreement across perturbed views a useful abstention signal?

> **Status.** Main results come from the v4 run: 3 seeds × 5 patient-grouped folds × 2 architectures × 4 augmentations = **120 trained models**. Four primary comparisons were fixed after an exploratory seed and committed (`4c884a6`) before two confirmatory seeds were run. All results are within one single-laboratory dataset; read [Limitations](#limitations) before citing anything. The full history, including errors found and corrected, is in [`RESEARCH_LOG.md`](RESEARCH_LOG.md). The paper is in [`paper/`](paper/).

---

## Key findings

| Question | Finding |
|---|---|
| Ranking stability | **Rankings are close to random across folds:** mean Kendall τ = 0.13 over 105 fold pairs. Every configuration ranks last in at least one fold. |
| Shift transfer | **Robustness is family-specific.** HED training protects against HED shift and transfers to the unseen Reinhard shift; combining HED and ColorJitter gives the most robust models. **Confirmed in 6 of 8 pre-specified tests.** |
| Cost of robustness | **No confirmed clean-data cost** (Holm p = 0.11 and 0.14). |
| Thresholds | Validation-tuned thresholds miss **1.4–2.7×** more malignant cases than targeted at low miss rates; patient-level conformal risk control meets every target at a large specificity cost. |
| Abstention | Stain-perturbation disagreement beats max-softmax **only under strong shift**; a dihedral-TTA control is better on clean data. |

## Why this project

Many published BreaKHis results split at the *image* level, so images from the same patient land in both train and test, which inflates accuracy. Here every patient appears in exactly one test fold per seed. Under that protocol accuracy is 0.82–0.87 and AUC 0.90–0.94, and differences between configurations are small relative to fold-to-fold variation. The project therefore focuses on *measuring that uncertainty properly* and on robustness and reliability questions.

HED jitter, Reinhard colour transfer, conformal risk control, test-time augmentation and FGSM/PGD are all existing techniques. **The contribution is the controlled, patient-level, repeated cross-validated comparison with patient-clustered statistics and a pre-specified confirmatory test, not a new method.**

## Dataset

[BreaKHis](https://web.inf.ufpr.br/vri/databases/breakhis/) (Spanhol et al., 2016): 7,909 H&E images from 82 patients (2,480 benign, 5,429 malignant) at 40×, 100×, 200× and 400×. All magnifications are pooled. On Kaggle, attach `ambarish/breakhis`.

Patient keys are built as `<id>|<subtype>`. Parsing ids alone yields 81 patients because one id (`14-13412`) is shared by two subtypes; adding the subtype recovers the documented 82 and can only split a colliding id, never leak a patient.

## Repository layout

```
.
├── notebooks/
│   ├── breakhis-v4.ipynb          # main notebook (v4), clean, to run
│   ├── breakhis-v4-run.ipynb      # v4, executed: the outputs reported below
│   └── breakhis-v3-run.ipynb      # v3, executed (seed 42 only)
├── analysis/
│   └── step2_patient_level_and_multiplicity.py   # patient-level metrics, pre-specified primary tests, Holm/BH
├── results/
│   ├── v4/                        # v4 CSVs + confirmatory outputs (seeds 43–44)
│   └── v3/                        # v3 CSVs (seed 42)
├── figures/                       # v3 figures (v4 figures are in paper/images/)
├── paper/                         # main.tex (IEEE format) + images/
├── legacy/                        # runs 1 and 2 (superseded)
│   ├── notebooks/
│   └── results/
│       ├── run1_single_split/     # one patient-grouped split, 13 test patients
│       └── run2_fold0_only/       # fold 0 of 5 only, 16 test patients
├── RESEARCH_LOG.md
├── LICENSE
└── README.md
```

The `legacy/` runs used patient-grouped splits but evaluated a single small test split each, so their high numbers (accuracy up to ~0.96) reflect easy test patients, not leakage. They are not comparable with v3/v4.

## Method overview

- **Splits:** patient-grouped, class-stratified 5-fold (`StratifiedGroupKFold`), repeated with seeds 42, 43, 44 (15 test folds). Test folds hold 16–17 patients; inside each training portion, about 20 % of patients (12–13) form a validation set used only for early stopping, temperature scaling and threshold tuning. Patient disjointness is asserted in code.
- **Models:** DenseNet121, EfficientNet-B0; ImageNet weights, new 2-class head, full fine-tuning. (The config also supports ResNet50, ResNeXt50, MobileNetV2, VGG16, AlexNet, ConvNeXt-Tiny and ShuffleNetV2; not run.)
- **Training:** AdamW (backbone 5e-5, head 5e-4, weight decay 1e-2), cosine schedule, label smoothing 0.1, class-weighted loss, mixed precision, ≤ 12 epochs with early stopping (patience 3) on validation AUC. Images resized to 224×224 without preserving aspect ratio and cached as a uint8 tensor; all augmentation and shifts run on the GPU.
- **Augmentation tiers** (all include flips + rotation ±30°): `geom` (control) · `jitter` (+ ColorJitter 0.3/0.3/0.3/0.1) · `hed` (+ HED stain jitter, σ = 0.1) · `both` (+ both).
- **Test-time shifts** (same shifted images for every model in a fold; drawn independently per image):
  - **HED:** per-image scale/offset of stain concentrations, severities 0–0.4 (reference 0.3)
  - **ColorJitter:** brightness/contrast/saturation, severities 0–0.4 (reference 0.3)
  - **Reinhard** (*held out, never used in training*): lαβ statistics interpolated toward a random other training image; 0–1 (reference 1.0)
- **Statistics:** out-of-fold predictions pooled per seed; patient-clustered paired bootstrap (patients resampled, all their images follow; metric averaged over seeds); image-level primary, patient-level (mean probability per patient) secondary; Kendall τ between fold rankings.
- **Pre-specified primary comparisons** (tested on seeds 43–44, image-level AUC, Holm over 8 tests):

  | # | Scenario | Comparison | Question |
  |---|---|---|---|
  | P1 | HED 0.3 | hed − geom | Does HED training protect against HED shift? |
  | P2 | Reinhard 1.0 | hed − geom | Does that protection transfer to an unseen stain family? |
  | P3 | Reinhard 1.0 | both − jitter | Robust model vs best clean model under unseen shift? |
  | P4 | Clean | both − jitter | Does robustness cost clean performance? |

- **Thresholds:** for target miss rate α, validation-tuned vs naive pooled quantile vs **patient-level conformal risk control** (Angelopoulos et al., 2022), scored by mean per-patient miss rate on held-out malignant patients.
- **Abstention:** max-softmax (MSP) vs spread over K = 6 HED-perturbed views (σ = 0.15) vs a dihedral-TTA control; the base prediction is always the clean view.
- **Adversarial (sanity check only):** FGSM and PGD (7 steps), ε ∈ {1, 2}/255, 150 test images of fold 0.
- **Ensemble:** soft vote over the best augmentation per architecture, chosen by validation AUC.

## Running on Kaggle

1. Create a notebook and import `notebooks/breakhis-v4.ipynb`.
2. **Add Input:** attach BreaKHis (`ambarish/breakhis`).
3. Session options: GPU, **Internet On** (needed once for pretrained weights).
4. Set `CFG["QUICK_TEST"] = True` for a ~10-minute smoke test (writes to `runs_quick/`), then set it back to `False`.
5. **Save Version → Save & Run All** for the full experiment (~10 h for 120 runs on one Kaggle GPU).

**Resuming:** every finished run is pickled as `runs/v4_<seed>_<fold>_<model>_<aug>.pkl` and skipped on re-run. To split across sessions, save `runs/` as a Kaggle dataset and attach it: any `v4_*.pkl` under `/kaggle/input` is copied in automatically. Reduce `SEEDS` or `FOLDS_TO_RUN` per session.

**Confirmatory analysis:** in a CPU notebook with the v4 run pickles attached, run `analysis/step2_patient_level_and_multiplicity.py` (`USE_SEEDS = [43, 44]` by default; `[42, 43, 44]` for all seeds).

> **Known issue:** the v4 notebook also computes per-patient shifts (`HED_pt`, `ColorJitter_pt`, `Reinhard_pt`). Their random draws are reused across folds and seeds, so those outputs are unreliable and must be ignored. See `RESEARCH_LOG.md`.

## Results (v4: 3 seeds × 5 folds)

### Clean performance

Mean ± sd over the 15 test folds (the sd is across folds, not a confidence interval).

| Model | Aug | Accuracy | AUC | Recall | Specificity | F1 |
|---|---|---|---|---|---|---|
| DenseNet121 | geom | 0.844 ± 0.056 | 0.920 ± 0.045 | 0.860 | 0.813 ± 0.146 | 0.878 |
| DenseNet121 | jitter | **0.871 ± 0.056** | **0.936 ± 0.042** | **0.882** | 0.837 ± 0.119 | **0.897** |
| DenseNet121 | hed | 0.846 ± 0.057 | 0.915 ± 0.044 | 0.860 | 0.821 ± 0.117 | 0.881 |
| DenseNet121 | both | 0.840 ± 0.046 | 0.923 ± 0.037 | 0.845 | 0.840 ± 0.096 | 0.875 |
| EfficientNet-B0 | geom | 0.838 ± 0.061 | 0.903 ± 0.058 | 0.856 | 0.794 ± 0.129 | 0.873 |
| EfficientNet-B0 | jitter | 0.861 ± 0.063 | 0.927 ± 0.049 | 0.871 | 0.836 ± 0.118 | 0.887 |
| EfficientNet-B0 | hed | 0.842 ± 0.052 | 0.915 ± 0.045 | 0.854 | 0.814 ± 0.127 | 0.876 |
| EfficientNet-B0 | both | 0.821 ± 0.053 | 0.918 ± 0.044 | 0.803 | **0.864 ± 0.099** | 0.855 |
| Soft-vote ensemble | | 0.865 ± 0.050 | 0.941 ± 0.038 | 0.872 | 0.847 ± 0.113 | 0.893 |

At patient level (seeds 43–44), clean AUC is 0.942–0.977, with wide intervals because there are only 82 patients.

### 1. Rankings are unstable across patient folds

Mean Kendall τ = **0.13** (range −0.71 to 0.86, 105 fold pairs); by seed 0.47 (42), −0.01 (43), −0.06 (44). Six of eight configurations rank first in at least one fold, and every configuration ranks last in at least one. Mean fold AUC ranges from 0.83 to 0.98 depending on which patients are tested. Averaged per seed, DenseNet121 + jitter ranks first in two seeds and second in the third.

![AUC rank of each configuration in each of the 15 folds](paper/images/ranking_stability.png)

### 2. Stain robustness is augmentation-family-specific

AUC drop (clean minus shifted; **lower is better**) at the reference severity, mean over 15 folds:

| Model | Training aug | HED 0.3 | ColorJitter 0.3 | Reinhard 1.0 (held out) |
|---|---|---|---|---|
| DenseNet121 | geom | 0.168 | 0.044 | 0.272 |
| DenseNet121 | jitter | 0.151 | **0.010** | 0.237 |
| DenseNet121 | hed | 0.080 | 0.042 | 0.157 |
| DenseNet121 | both | **0.069** | 0.011 | **0.115** |
| EfficientNet-B0 | geom | 0.160 | 0.059 | 0.280 |
| EfficientNet-B0 | jitter | 0.162 | **0.011** | 0.259 |
| EfficientNet-B0 | hed | 0.100 | 0.064 | 0.213 |
| EfficientNet-B0 | both | **0.085** | 0.014 | **0.157** |

**Confirmatory test** (seeds 43–44; paired image-level AUC difference, 95 % patient-clustered bootstrap CI, 2,000 resamples; Holm over 8 tests):

| # | DenseNet121 | Holm p | EfficientNet-B0 | Holm p | Verdict |
|---|---|---|---|---|---|
| P1 | +0.089 [0.063, 0.118] | < 0.001 | +0.066 [0.051, 0.081] | < 0.001 | Confirmed |
| P2 | +0.110 [0.078, 0.146] | < 0.001 | +0.076 [0.058, 0.094] | < 0.001 | Confirmed |
| P3 | +0.101 [0.079, 0.127] | < 0.001 | +0.086 [0.065, 0.108] | < 0.001 | Confirmed |
| P4 | −0.017 [−0.035, 0.000] | 0.110 | −0.014 [−0.031, 0.005] | 0.135 | Not confirmed |

At patient level (secondary), P2 and P3 hold for both architectures and P1 for DenseNet121 only.

In short:
- ColorJitter training protects against ColorJitter shift but only weakly against stain shift; its advantage under HED/Reinhard shift is mostly its clean-data advantage carried over.
- HED training cuts the HED drop by 38–52 % and the Reinhard drop by 0.07–0.12, with no ColorJitter benefit.
- `both` gives the smallest HED and Reinhard drops, with no confirmed clean-data cost.
- Even `both` loses 0.12–0.16 AUC under full Reinhard transfer, so absolute robustness remains limited.
- **Selecting a model by clean AUC alone picks the stain-fragile `jitter`.**

![Test AUC vs shift severity](paper/images/shift_curves.png)

### 3. Validation-tuned thresholds under-deliver; conformal control is conservative

Realised mean per-patient miss rate on held-out malignant patients vs target α (range over 8 configurations, mean over 3 seeds; 58 malignant patients):

| Target α | Validation-tuned | Naive pooled | Patient-level CRC | CRC specificity |
|---|---|---|---|---|
| 0.02 | 0.042–0.054 | 0.025–0.029 | 0.003–0.005 | 0.14–0.20 |
| 0.05 | 0.070–0.089 | 0.057–0.062 | 0.035–0.038 | 0.51–0.64 |
| 0.10 | 0.112–0.129 | 0.106–0.114 | 0.087–0.088 | 0.70–0.80 |
| 0.20 | 0.195–0.226 | 0.200–0.209 | 0.187–0.189 | 0.83–0.89 |

The naive pooled quantile is close to nominal, so most of the validation-tuning failure comes from the small validation set (~12 patients). Temperature scaling lowered ECE in only 34 % of the 120 runs (mean change +0.015).

![Threshold transfer for the ensemble](paper/images/threshold_transfer.png)

### 4. Stain-perturbation disagreement as an abstention signal

AURC (**lower is better**), mean over 120 single-model runs:

| Condition (base accuracy) | MSP | Dihedral-view std | HED-view std | HED-view beats MSP |
|---|---|---|---|---|
| Clean (0.845) | 0.075 | **0.067** | 0.087 | 28 % |
| Reinhard 0.5 (0.781) | 0.130 | **0.118** | 0.132 | 40 % |
| Reinhard 1.0 (0.653) | 0.304 | 0.277 | **0.253** | 92 % |
| HED 0.3 (0.730) | 0.204 | 0.184 | **0.164** | 89 % |

Gains are small in practice: accuracy at 90 % coverage under Reinhard 1.0 is 0.67 for every score, and error-detection AUROC under strong shift is only 0.59–0.69.

### 5. Ensemble and adversarial check

The ensemble's AUC (0.941) is within fold noise of the best single model (0.936), and it is less stain-robust than `both` (HED 0.3 drop 0.134 vs 0.069–0.085). Under PGD, accuracy falls to 0.00–0.03 for every model (seed 42, fold 0, 150 images), as already documented for pathology (Ghaffari Laleh et al., 2022).

## Limitations

- **One dataset, one laboratory; two ImageNet CNNs.** No cross-site claim is supported; pathology foundation models may behave differently.
- **Shifts are drawn per image.** Real stain shifts affect all of a patient's slides together. The per-patient variant in v4 is flawed and excluded.
- **The Reinhard shift is confounded and extreme.** It also changes apparent tissue composition; level 1.0 is harsher than real stain variation.
- **Training HED strength (σ = 0.1) was not tuned** and is low relative to between-patient stain variation.
- **Confirmatory seeds reuse the same 82 patients** with new fold assignments: they test robustness to the split, not to new patients. Only the 8 primary tests are corrected for multiplicity.
- **CRC approximations:** out-of-fold predictions from different fold models; the guarantee is marginal over patients.
- **Abstention** was not tested with a paired bootstrap; the HED-shift result is partly circular.
- **Pooled magnifications, 224×224 resizing, binary task only.**
- This is research code, not a clinical tool.

## Roadmap

- [x] Patient-level metrics; pre-specified primary comparisons with multiple-comparison correction
- [x] Repeated cross-validation (seeds 42, 43, 44)
- [ ] Fix the per-patient shift; save model weights; test-time Macenko normalisation
- [ ] HED σ sweep (0.05, 0.1, 0.2, 0.4)
- [ ] Leave-one-magnification-out evaluation as a real within-dataset shift
- [ ] Frozen pathology foundation-model features with a linear probe
- [ ] *(Optional)* Evaluation on a public external set (e.g. BACH, BreCaHAD)

## References

- F. A. Spanhol, L. S. Oliveira, C. Petitjean, L. Heutte, "A dataset for breast cancer histopathological image classification," IEEE Trans. Biomed. Eng., 2016.
- D. Tellez et al., "Quantifying the effects of data augmentation and stain color normalization in convolutional neural networks for computational pathology," Med. Image Anal., 2019.
- N. Ghaffari Laleh et al., "Adversarial attacks and adversarial robustness in computational pathology," Nat. Commun., 2022.
- A. N. Angelopoulos, S. Bates, A. Fisch, L. Lei, T. Schuster, "Conformal risk control," 2022.
- E. Reinhard, M. Adhikhmin, B. Gooch, P. Shirley, "Color transfer between images," IEEE Comput. Graph. Appl., 2001.
- C. Guo et al., "On calibration of modern neural networks," ICML, 2017.
- S. Holm, "A simple sequentially rejective multiple test procedure," Scand. J. Statist., 1979.

## Authors and acknowledgements

Nandini Nautiyal, Anika Jalan, Aindrila Kundu. Department of Computer Science, Netaji Subhas University of Technology, Delhi. Thanks to the creators of BreaKHis (P&D Laboratory, Paraná, Brazil).

## License

[MIT](LICENSE)