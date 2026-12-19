# =====================================================================================
# STEP 2 - Patient-level metrics + pre-specified primary comparisons with correction
# Needs only the run pickles (no GPU). Works for one seed or several (repeated CV).
# Paste as ONE cell at the end of breakhis-v3-run.ipynb, or into a fresh CPU notebook
# with the runs/ pickles attached as a Kaggle dataset.
# =====================================================================================
import glob, os, pickle, itertools
import numpy as np, pandas as pd
from scipy.stats import rankdata

# ---------------- settings ----------------
RUN_GLOBS = ["/kaggle/working/runs/v4_*.pkl", "/kaggle/input/**/v4_*.pkl", "runs/v4_*.pkl"]   # v4 runs only
USE_SEEDS = [43, 44]          # [43, 44] = CONFIRMATORY (primary comparisons were fixed before these ran); [42, 43, 44] = all
OUT = "/kaggle/working" if os.path.exists("/kaggle/working") else "."
B = 2000                       # bootstrap resamples (2000 gives p-value resolution of 0.001)
BOOT_SEED = 0
SCENARIOS = {"clean": None, "HED@0.3": ("HED", 0.3), "ColorJitter@0.3": ("ColorJitter", 0.3), "Reinhard@1.0": ("Reinhard", 1.0)}
PAIRS = [("jitter", "geom"), ("hed", "geom"), ("both", "geom"), ("hed", "jitter"), ("both", "jitter"), ("both", "hed")]

# PRIMARY comparisons: fixed NOW, before seeds 43/44 are run. Seed 42 is treated as exploratory;
# these are the confirmatory tests. (scenario, a, b) -> tests a - b, for every architecture.
PRIMARY = [
    ("HED@0.3",      "hed",  "geom"),    # H1: HED training protects against HED shift
    ("Reinhard@1.0", "hed",  "geom"),    # H1: ...and transfers to an unseen stain family
    ("Reinhard@1.0", "both", "jitter"),  # robust config vs best clean config under unseen shift
    ("clean",        "both", "jitter"),  # cost of robustness on clean data
]
PRIMARY_LEVEL, PRIMARY_METRIC = "image", "AUC"   # image-level AUC with patient-clustered bootstrap
# -------------------------------------------

# ---------- load runs ----------
REQ = {"seed", "fold", "model", "aug", "y", "p", "patient", "shift_p"}
RUNS = {}
for path in sorted({p for g in RUN_GLOBS for p in glob.glob(g, recursive=True)}):
    try:
        with open(path, "rb") as fh: r = pickle.load(fh)
    except Exception as e:
        print(f"skip {path}: {e}"); continue
    if isinstance(r, dict) and REQ <= r.keys():
        RUNS[(r["seed"], r["fold"], r["model"], r["aug"])] = r
print(f"loaded {len(RUNS)} runs")
assert RUNS, "No run pickles found - attach the runs/ folder (Kaggle dataset) or fix RUN_GLOBS."

RUNS = {k: v for k, v in RUNS.items() if k[0] in USE_SEEDS}
SEEDS = sorted({k[0] for k in RUNS}); MODELS = sorted({k[2] for k in RUNS}); AUGS = sorted({k[3] for k in RUNS})
FOLDS = {s: sorted({k[1] for k in RUNS if k[0] == s}) for s in SEEDS}
# keep only (seed, model, aug) combinations that have every fold of that seed
complete = {(s, m, a) for s in SEEDS for m in MODELS for a in AUGS
            if all((s, f, m, a) in RUNS for f in FOLDS[s])}
missing = {(s, m, a) for s in SEEDS for m in MODELS for a in AUGS} - complete
if missing: print("WARNING incomplete (dropped):", sorted(missing))
SEEDS = [s for s in SEEDS if all((s, m, a) in complete for m in MODELS for a in AUGS)]
assert SEEDS, "No seed has all model/aug combinations for all folds."
print(f"seeds {SEEDS} | folds {FOLDS[SEEDS[0]]} | models {MODELS} | augs {AUGS}")
PAIRS = [pr for pr in PAIRS if pr[0] in AUGS and pr[1] in AUGS]

def scen_p(r, scen):
    s = SCENARIOS[scen]
    return r["p"] if s is None else r["shift_p"][(s[0], float(s[1]))]

# ---------- pool out-of-fold predictions per seed ----------
DATA = {}          # (model, aug, scen) -> {seed: p_images}
Y, PAT = {}, {}    # seed -> labels / patient keys (identical for every model/aug of a seed)
for s in SEEDS:
    for m in MODELS:
        for a in AUGS:
            ks = [(s, f, m, a) for f in FOLDS[s]]
            y = np.concatenate([RUNS[k]["y"] for k in ks]); pat = np.concatenate([RUNS[k]["patient"] for k in ks]).astype(str)
            if s in Y: assert (Y[s] == y).all() and (PAT[s] == pat).all(), "test order differs between configs"
            else: Y[s], PAT[s] = y, pat
            for sc in SCENARIOS:
                DATA.setdefault((m, a, sc), {})[s] = np.concatenate([scen_p(RUNS[k], sc) for k in ks])

UP = np.array(sorted(set(PAT[SEEDS[0]])))                    # all patients
for s in SEEDS: assert set(PAT[s]) == set(UP), "patient sets differ between seeds"
nP = len(UP)
IDX = {s: [np.where(PAT[s] == u)[0] for u in UP] for s in SEEDS}          # image indices of each patient
YP = np.array([Y[SEEDS[0]][IDX[SEEDS[0]][i][0]] for i in range(nP)])      # patient labels
print(f"{nP} patients ({int((YP == 0).sum())} benign / {int(YP.sum())} malignant), "
      f"{len(Y[SEEDS[0]])} images per seed")

def patient_scores(p, s):   # mean image probability per patient
    return np.array([p[ix].mean() for ix in IDX[s]])
PDATA = {k: {s: patient_scores(v[s], s) for s in SEEDS} for k, v in DATA.items()}

# ---------- metrics ----------
def auc(y, p):
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    r = rankdata(p); return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def balacc(y, p, t=0.5):
    pr = p >= t; return 0.5 * (pr[y == 1].mean() + (~pr[y == 0]).mean())
def sens(y, p, t=0.5): return (p[y == 1] >= t).mean()
def spec(y, p, t=0.5): return (p[y == 0] < t).mean()
METRICS = {"AUC": auc, "BalAcc": balacc}

def point(level, metric, key):    # mean over seeds on the full data
    f = METRICS[metric]
    if level == "image":   return np.mean([f(Y[s], DATA[key][s]) for s in SEEDS])
    return np.mean([f(YP, PDATA[key][s]) for s in SEEDS])

# ---------- patient-clustered bootstrap (shared resamples across all configs => paired) ----------
rng = np.random.RandomState(BOOT_SEED); KEYS = list(DATA)
ST = {(lv, mt, k): np.full(B, np.nan) for lv in ("image", "patient") for mt in METRICS for k in KEYS}
for b in range(B):
    sel = rng.randint(0, nP, nP)
    yp = YP[sel]
    if yp.min() == yp.max(): continue
    img_idx = {s: np.concatenate([IDX[s][i] for i in sel]) for s in SEEDS}
    for k in KEYS:
        for mt, f in METRICS.items():
            ST[("image", mt, k)][b] = np.mean([f(Y[s][img_idx[s]], DATA[k][s][img_idx[s]]) for s in SEEDS])
            ST[("patient", mt, k)][b] = np.mean([f(yp, PDATA[k][s][sel]) for s in SEEDS])
    if (b + 1) % 500 == 0: print(f"  bootstrap {b + 1}/{B}")

def boot_p(d):   # two-sided bootstrap p-value for H0: difference = 0
    d = d[~np.isnan(d)]; return min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for i, j in enumerate(o): run = max(run, (len(p) - i) * p[j]); adj[j] = min(1.0, run)
    return adj
def bh(p):
    p = np.asarray(p); n = len(p); o = np.argsort(p)[::-1]; adj = np.empty_like(p); run = 1.0
    for i, j in enumerate(o): run = min(run, p[j] * n / (n - i)); adj[j] = run
    return adj

# ---------- table 1: absolute metrics, image vs patient level ----------
rows = []
for m, a in itertools.product(MODELS, AUGS):
    for sc in SCENARIOS:
        k = (m, a, sc); row = dict(Model=m, Aug=a, Scenario=sc)
        for lv in ("image", "patient"):
            for mt in METRICS:
                lo, hi = np.nanpercentile(ST[(lv, mt, k)], [2.5, 97.5])
                row[f"{lv}_{mt}"] = point(lv, mt, k); row[f"{lv}_{mt}_lo"] = lo; row[f"{lv}_{mt}_hi"] = hi
        row["patient_Sens"] = np.mean([sens(YP, PDATA[k][s]) for s in SEEDS])
        row["patient_Spec"] = np.mean([spec(YP, PDATA[k][s]) for s in SEEDS])
        rows.append(row)
absolute = pd.DataFrame(rows)
TAG = "seeds" + "-".join(map(str, SEEDS))
absolute.to_csv(f"{OUT}/patient_level_metrics_{TAG}.csv", index=False)

# ---------- table 2: all paired differences with p-values and corrections ----------
rows = []
for m in MODELS:
    for sc in SCENARIOS:
        for a, b_ in PAIRS:
            for lv in ("image", "patient"):
                for mt in METRICS:
                    d = ST[(lv, mt, (m, a, sc))] - ST[(lv, mt, (m, b_, sc))]
                    lo, hi = np.nanpercentile(d, [2.5, 97.5])
                    rows.append(dict(Model=m, Scenario=sc, Comparison=f"{a} - {b_}", Level=lv, Metric=mt,
                                     Diff=point(lv, mt, (m, a, sc)) - point(lv, mt, (m, b_, sc)), CI_lo=lo, CI_hi=hi,
                                     p_boot=boot_p(d),
                                     Primary=(lv == PRIMARY_LEVEL and mt == PRIMARY_METRIC and (sc, a, b_) in PRIMARY)))
diffs = pd.DataFrame(rows)
diffs["p_holm_primary"] = np.nan
pm = diffs.Primary.values
diffs.loc[pm, "p_holm_primary"] = holm(diffs.loc[pm, "p_boot"].values)
diffs["q_bh_all"] = np.nan                                   # BH within each (level, metric) family
for (lv, mt), g in diffs.groupby(["Level", "Metric"]): diffs.loc[g.index, "q_bh_all"] = bh(g.p_boot.values)
diffs.to_csv(f"{OUT}/paired_differences_corrected_{TAG}.csv", index=False)

# ---------- print ----------
pd.set_option("display.width", 220, "display.max_rows", 200)
print(f"\n=== PRIMARY comparisons ({PRIMARY_LEVEL} {PRIMARY_METRIC}; Holm over {pm.sum()} tests; seeds {SEEDS}) ===")
print(diffs[pm][["Model", "Scenario", "Comparison", "Diff", "CI_lo", "CI_hi", "p_boot", "p_holm_primary"]].round(4).to_string(index=False))
print("\n=== Same comparisons at PATIENT level (secondary) ===")
sec = diffs[(diffs.Level == "patient") & (diffs.Metric == PRIMARY_METRIC)]
sec = sec[[(r.Scenario, *r.Comparison.split(" - ")) in [(p[0], p[1], p[2]) for p in PRIMARY] for r in sec.itertuples()]]
print(sec[["Model", "Scenario", "Comparison", "Diff", "CI_lo", "CI_hi", "p_boot", "q_bh_all"]].round(4).to_string(index=False))
print("\n=== Clean performance: image vs patient level ===")
print(absolute[absolute.Scenario == "clean"][["Model", "Aug", "image_AUC", "patient_AUC", "patient_AUC_lo", "patient_AUC_hi",
                                              "image_BalAcc", "patient_BalAcc", "patient_Sens", "patient_Spec"]].round(3).to_string(index=False))
print(f"\nSaved: {OUT}/patient_level_metrics_{TAG}.csv, {OUT}/paired_differences_corrected_{TAG}.csv")