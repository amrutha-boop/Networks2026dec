#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==============================================================================
TASK 6B - DRIFT TEST (PortScan = completely unseen attack class)
==============================================================================
Question answered
-----------------
The firewall (a RandomForest) is trained on ALL attack types, including
PortScan.  The attacker clones it (model extraction) using ONLY non-PortScan
data.  PortScan is therefore a class the clones have never seen.  Does the
Entropy clone (active learning: extra labels on the most uncertain samples)
keep a higher precision / recall profile than the Baseline clone on it?

IMPORTANT - WHAT THE METRICS MEAN
---------------------------------
Every metric below measures CLONE-TO-FIREWALL FIDELITY: how closely a clone
copies the FIREWALL's output on PortScan records.  The "ground truth" for
scoring is the firewall's own prediction, NOT the real CIC-IDS2017 label.
They are NOT independent real-world attack-detection accuracy numbers.

Pipeline
--------
 1. Select ONE fixed set of 5,000 non-PortScan source rows and ONE disjoint
    fixed set of 20,000 non-PortScan candidate rows, both from firewall_train.
 2. Perturb and firewall-label the 5,000 query rows ONCE; share them across seeds.
 3. For each seed, stratified 80:20 split -> 4,000 train / 1,000 holdout.
 4. Train Baseline MLP on the 4,000 rows.
 5. Score the fixed 20,000 candidates by Shannon entropy; select top 1,000.
 6. Ask the firewall to label those 1,000; train Entropy MLP on 4,000 + 1,000.
 7. Score BOTH clones on the SAME fixed PortScan test pool from firewall_heldout.

Run:   python task6B_portscan_drift.py
Needs: numpy pandas scikit-learn scipy torch   and   MachineLearningCSV/*.csv
==============================================================================
"""

import glob
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ============================================================================
# 0. CONFIGURATION  (values given in the Task 6B brief; edit only if needed)
# ============================================================================
DATA_GLOB = os.environ.get("TASK6B_DATA_GLOB", "MachineLearningCSV/*.csv")
OUTPUT_DIR = "task6B_drift_outputs"

FEATURES = [
    "Destination Port",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Flow Bytes/s",
    "Flow Packets/s",
]
LABEL_COL = "Label"
BENIGN_NORM = "BENIGN"
UNSEEN_ATTACK_NORM = "PORTSCAN"          # normalised form of "PortScan"

# Fixed firewall (never modified after training)
FIREWALL_PARAMS = dict(n_estimators=100, random_state=42, n_jobs=-1)
FIREWALL_TEST_SIZE = 0.20
FIREWALL_SPLIT_SEED = 42

# Query / clone settings
N_QUERY = 5000                  # firewall-labelled query samples per seed
QUERY_HOLDOUT_FRAC = 0.20       # -> 4,000 train / 1,000 internal holdout
N_CANDIDATES = 20000            # entropy candidate pool size
N_ENTROPY_SELECT = 1000         # highest-entropy samples to label
PORT_NOISE_RANGE = (-2, 2)      # inclusive integer noise on Destination Port
FEATURE_NOISE_STD = 0.05        # 5% Gaussian multiplicative noise

# MLP training (same as Task 6A)
EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 0.001

SEEDS = [42, 123, 456, 789, 1000, 1111, 2222, 3333, 4444, 5555,
         6666, 7777, 8888, 9999, 10101, 12121, 13131, 14141, 15151, 16161]

# ----- ASSUMPTIONS I could not verify (reference scripts were not readable) --
# (A) Where the attacker's non-PortScan SOURCE rows come from:
#       "all_non_portscan" : every cleaned non-PortScan row (default)
#       "firewall_train"   : only non-PortScan rows in the firewall's 80% train part
#       "firewall_heldout" : only non-PortScan rows in the firewall's 20% held-out part
ATTACKER_SOURCE = "firewall_train"
# (B) Entropy candidates get the same small perturbation as query samples.
PERTURB_CANDIDATES = True

ALPHA = 0.05
EPS = 1e-12

# Optional smoke-test switch (does NOT change defaults): TASK6B_QUICK=1
if os.environ.get("TASK6B_QUICK") == "1":
    EPOCHS = 3
    SEEDS = SEEDS[:3]
    print("[QUICK MODE] 3 epochs, 3 seeds - smoke test only, NOT real results.")

DEVICE = torch.device("cpu")


def banner(text):
    print("\n" + "=" * 78 + f"\n{text}\n" + "=" * 78)


def check(condition, message):
    """Validation helper: stop the experiment if a safety check fails."""
    if not condition:
        raise AssertionError(f"VALIDATION FAILED: {message}")
    print(f"  [OK] {message}")


# ============================================================================
# 1. DATA LOADING AND CLEANING
# ============================================================================
def normalise_label(raw):
    """'PortScan' -> 'PORTSCAN'; 'Web Attack \\ufffd Brute Force' ->
    'WEBATTACKBRUTEFORCE' (strips spaces, punctuation, corrupted bytes)."""
    return re.sub(r"[^A-Za-z0-9]", "", str(raw)).upper()


def load_dataset():
    banner("STAGE 1 - Loading and cleaning CIC-IDS2017")
    files = sorted(glob.glob(DATA_GLOB))
    if not files:
        sys.exit(f"ERROR: no files match '{DATA_GLOB}'. Put the CSVs in "
                 f"MachineLearningCSV/ next to this script.")
    frames = []
    for f in files:
        # encoding latin-1 tolerates the corrupted '-' in Web Attack labels
        df = pd.read_csv(f, encoding="latin-1", low_memory=False)
        df.columns = [c.strip() for c in df.columns]      # headers have spaces
        missing = [c for c in FEATURES + [LABEL_COL] if c not in df.columns]
        if missing:
            sys.exit(f"ERROR: {os.path.basename(f)} lacks columns {missing}")
        frames.append(df[FEATURES + [LABEL_COL]])
        print(f"  loaded {os.path.basename(f):<60} {len(df):>8,} rows")
    data = pd.concat(frames, ignore_index=True)
    print(f"  total raw rows: {len(data):,}")

    # numeric coercion, inf -> NaN, drop NaN
    for c in FEATURES:
        data[c] = pd.to_numeric(data[c], errors="coerce")
    data[FEATURES] = data[FEATURES].replace([np.inf, -np.inf], np.nan)
    before = len(data)
    data = data.dropna(subset=FEATURES + [LABEL_COL]).reset_index(drop=True)
    print(f"  dropped {before - len(data):,} rows with NaN/inf -> {len(data):,} kept")

    # Preserve the ORIGINAL label, add a normalised version for matching
    data["Label_original"] = data[LABEL_COL].astype(str).str.strip()
    data["Label_norm"] = data["Label_original"].map(normalise_label)
    data["is_portscan"] = (data["Label_norm"] == UNSEEN_ATTACK_NORM)
    data["firewall_true_label"] = (data["Label_norm"] != BENIGN_NORM).astype(int)

    print("\n  Label distribution (original -> normalised):")
    summary = (data.groupby(["Label_original", "Label_norm"]).size()
               .rename("rows").reset_index())
    for _, r in summary.iterrows():
        print(f"    {r['Label_original']:<32} {r['Label_norm']:<26} {r['rows']:>9,}")

    check(data["is_portscan"].sum() > 0, "PortScan rows exist after cleaning")
    check(all("PORTSCAN" not in n or n == UNSEEN_ATTACK_NORM
              for n in data["Label_norm"].unique()),
          "no other label string accidentally contains 'PORTSCAN'")
    check((data["Label_norm"] == BENIGN_NORM).sum() > 0, "BENIGN rows exist")
    return data


# ============================================================================
# 2. FIXED FIREWALL
# ============================================================================
def train_firewall(data):
    banner("STAGE 2 - Training the fixed firewall (RandomForest, all attacks)")
    X = data[FEATURES].values
    y = data["firewall_true_label"].values           # BENIGN=0, any attack=1
    idx = np.arange(len(data))
    idx_tr, idx_ho = train_test_split(
        idx, test_size=FIREWALL_TEST_SIZE, random_state=FIREWALL_SPLIT_SEED,
        stratify=y)
    fw = RandomForestClassifier(**FIREWALL_PARAMS)
    t0 = time.time()
    fw.fit(X[idx_tr], y[idx_tr])
    print(f"  trained on {len(idx_tr):,} rows in {time.time() - t0:.1f}s; "
          f"held-out partition = {len(idx_ho):,} rows")
    print(f"  firewall accuracy on its own held-out partition: "
          f"{accuracy_score(y[idx_ho], fw.predict(X[idx_ho])):.4f}")

    ps_train = int(data.loc[idx_tr, "is_portscan"].sum())
    print(f"  PortScan rows seen by firewall in training: {ps_train:,} "
          f"(required: firewall DOES know PortScan)")
    check(ps_train > 0, "firewall was trained with PortScan included")
    return fw, idx_tr, idx_ho


def build_portscan_test_pool(data, fw, idx_ho):
    banner("STAGE 3 - Fixed PortScan drift test pool")
    ho = data.loc[idx_ho]
    test = ho[ho["is_portscan"]].copy()
    check(len(test) > 0, "PortScan rows exist in the firewall held-out partition")
    check(set(test.index).issubset(set(idx_ho)),
          "all test rows come from the firewall held-out partition")
    check(test["is_portscan"].all(), "every test row is PortScan")

    test["firewall_pred"] = fw.predict(test[FEATURES].values).astype(int)
    n1 = int(test["firewall_pred"].sum())
    n0 = len(test) - n1
    print(f"  PortScan test records : {len(test):,}")
    print(f"  firewall says MALICIOUS: {n1:,}   BENIGN: {n0:,}")
    print(f"  firewall agreement with true label (all PortScan=attack): "
          f"{n1 / len(test):.4f}")
    if n0 == 0:
        print("  NOTE: firewall predicts ONE class only (all malicious). "
              "Precision will be trivially 1.0 for any clone that flags at "
              "least one record, so recall/fidelity carry the information.")
    return test


# ============================================================================
# 3. QUERY GENERATION (Task-2 style perturbation)
# ============================================================================
def perturb(X, rng):
    """Task-2-style noise; Destination Port clipped to 1..65535 and
    all other features clipped to be non-negative."""
    Xp = X.astype(float).copy()
    Xp[:, 0] += rng.randint(PORT_NOISE_RANGE[0], PORT_NOISE_RANGE[1] + 1,
                            size=len(Xp))
    Xp[:, 0] = np.clip(Xp[:, 0], 1, 65535)  # valid destination-port range
    Xp[:, 1:] *= 1.0 + rng.normal(0.0, FEATURE_NOISE_STD, size=Xp[:, 1:].shape)
    Xp[:, 1:] = np.clip(Xp[:, 1:], 0.0, None)
    return Xp


# ============================================================================
# 4. CLONE MODEL
# ============================================================================
def make_mlp():
    return nn.Sequential(nn.Linear(8, 32), nn.ReLU(),
                         nn.Linear(32, 16), nn.ReLU(),
                         nn.Linear(16, 1))


def train_mlp(X_train, y_train, seed):
    """Train an MLP with the Task 6A settings. Scaler fitted on train only.
    Returns (model, scaler)."""
    torch.manual_seed(seed)
    scaler = StandardScaler().fit(X_train)
    Xt = torch.tensor(scaler.transform(X_train), dtype=torch.float32)
    yt = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    model = make_mlp().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.BCEWithLogitsLoss()
    gen = torch.Generator().manual_seed(seed)
    n = len(Xt)
    model.train()
    for _ in range(EPOCHS):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, BATCH_SIZE):
            b = perm[i:i + BATCH_SIZE]
            opt.zero_grad()
            loss = loss_fn(model(Xt[b]), yt[b])
            loss.backward()
            opt.step()
    model.eval()
    return model, scaler


def predict_proba(model, scaler, X):
    with torch.no_grad():
        logits = model(torch.tensor(scaler.transform(X), dtype=torch.float32))
        return torch.sigmoid(logits).squeeze(1).numpy()


def predict_label(model, scaler, X):
    return (predict_proba(model, scaler, X) >= 0.5).astype(int)


def shannon_entropy(p):
    """Binary Shannon entropy in bits: H = -p log2 p - (1-p) log2 (1-p)."""
    p = np.clip(p, EPS, 1 - EPS)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


# ============================================================================
# 5. METRICS AND STATISTICS
# ============================================================================
def clone_metrics(y_fw, y_clone):
    """Positive class = malicious (1). Ground truth = FIREWALL output."""
    tn, fp, fn, tp = confusion_matrix(y_fw, y_clone, labels=[0, 1]).ravel()
    return dict(
        precision=precision_score(y_fw, y_clone, zero_division=0),
        recall=recall_score(y_fw, y_clone, zero_division=0),
        f1=f1_score(y_fw, y_clone, zero_division=0),
        fidelity=accuracy_score(y_fw, y_clone),
        tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn))


def mean_ci(x):
    x = np.asarray(x, float)
    n = len(x)
    m = x.mean()
    sd = x.std(ddof=1) if n > 1 else 0.0
    h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else 0.0
    return m, sd, m - h, m + h


def paired_stats(base, ent):
    """Paired comparison (same PortScan test set per seed).
    Improvement in percentage points = (Entropy - Baseline) * 100."""
    d = (np.asarray(ent, float) - np.asarray(base, float)) * 100.0
    n = len(d)
    m, sd, lo, hi = mean_ci(d)
    degenerate = sd == 0
    if degenerate:   # all seeds have identical difference -> t undefined
        t_stat = np.inf if m > 0 else (-np.inf if m < 0 else np.nan)
        p_two = 0.0 if m != 0 else 1.0
    else:
        t_stat, p_two = stats.ttest_rel(ent, base)
    if np.isnan(t_stat):
        p_one = 1.0 if degenerate else np.nan
    else:
        p_one = p_two / 2 if t_stat > 0 else 1 - p_two / 2
    significant = bool(m > 0 and lo > 0 and p_two < ALPHA)
    return dict(mean_improvement_pp=m, improvement_ci_low=lo,
                improvement_ci_high=hi, t_statistic=t_stat,
                p_value_two_sided=p_two, p_value_one_sided_entropy_greater=p_one,
                n_pairs=n, degenerate_zero_variance=degenerate,
                significantly_higher=significant)


# ============================================================================
# 6. ONE SEED
# ============================================================================
def run_seed(seed, Xq, yq, Xc, fw, test_pool):
    """Run one paired comparison using the SAME fixed query and candidate rows.

    Only the 80:20 split and MLP initialisation vary by seed. This makes the
    seed comparison cleaner than re-drawing source records for every run.
    """
    # --- 1. Seed-specific 80:20 split of the shared 5,000 labelled queries
    Xb_tr, Xb_ho, yb_tr, yb_ho = train_test_split(
        Xq, yq, test_size=QUERY_HOLDOUT_FRAC, random_state=seed, stratify=yq)
    assert len(Xb_tr) == 4000 and len(Xb_ho) == 1000

    # --- 2. Baseline clone
    base_model, base_sc = train_mlp(Xb_tr, yb_tr, seed)
    base_holdout_fid = accuracy_score(
        yb_ho, predict_label(base_model, base_sc, Xb_ho))

    # --- 3. Entropy selection from the SAME fixed, disjoint candidate pool
    entropy_scores = shannon_entropy(predict_proba(base_model, base_sc, Xc))
    top = np.argsort(-entropy_scores, kind="stable")[:N_ENTROPY_SELECT]
    Xe_new = Xc[top]
    ye_new = fw.predict(Xe_new).astype(int)
    mean_sel_entropy = float(entropy_scores[top].mean())

    # --- 4. Entropy clone: same 4,000 baseline rows + 1,000 new labels
    Xe_tr = np.vstack([Xb_tr, Xe_new])
    ye_tr = np.concatenate([yb_tr, ye_new])
    assert len(Xe_tr) == 5000
    ent_model, ent_sc = train_mlp(Xe_tr, ye_tr, seed)

    # --- 5. Evaluate both clones on the same fixed PortScan drift test pool
    Xt = test_pool[FEATURES].values
    y_fw = test_pool["firewall_pred"].values
    mb = clone_metrics(y_fw, predict_label(base_model, base_sc, Xt))
    me = clone_metrics(y_fw, predict_label(ent_model, ent_sc, Xt))

    row = dict(seed=seed, n_train_baseline=len(Xb_tr), n_train_entropy=len(Xe_tr),
               n_query_rows=len(Xq), n_candidate_rows=len(Xc),
               n_portscan_test=len(Xt), baseline_internal_holdout_fidelity=base_holdout_fid,
               mean_selected_entropy_bits=mean_sel_entropy,
               entropy_batch_malicious_frac=float(ye_new.mean()))
    for k, v in mb.items():
        row[f"baseline_{k}"] = v
    for k, v in me.items():
        row[f"entropy_{k}"] = v
    return row


# ============================================================================
# 7. SUMMARY TABLE AND NARRATIVE
# ============================================================================
METRICS = [("precision", "Malicious precision"),
           ("recall", "Malicious recall-fidelity"),
           ("f1", "Malicious F1"),
           ("fidelity", "Overall fidelity")]


def build_summary(per_seed):
    rows = []
    for key, nice in METRICS:
        b = per_seed[f"baseline_{key}"].values
        e = per_seed[f"entropy_{key}"].values
        bm, bs, blo, bhi = mean_ci(b)
        em, es, elo, ehi = mean_ci(e)
        ps = paired_stats(b, e)
        rows.append(dict(metric=nice,
                         baseline_mean=bm, baseline_std=bs,
                         baseline_ci95_low=blo, baseline_ci95_high=bhi,
                         entropy_mean=em, entropy_std=es,
                         entropy_ci95_low=elo, entropy_ci95_high=ehi, **ps))
    return pd.DataFrame(rows)


def print_final_report(summary, per_seed, test_pool):
    banner("FINAL COMPARISON TABLE - PortScan drift (clone-to-firewall fidelity)")
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    show = pd.DataFrame({
        "Metric": summary["metric"],
        "Baseline mean": summary["baseline_mean"].map("{:.4f}".format),
        "Baseline sd": summary["baseline_std"].map("{:.4f}".format),
        "Entropy mean": summary["entropy_mean"].map("{:.4f}".format),
        "Entropy sd": summary["entropy_std"].map("{:.4f}".format),
        "Paired diff (pp)": summary["mean_improvement_pp"].map("{:+.3f}".format),
        "95% CI diff (pp)": [f"[{l:+.3f}, {h:+.3f}]" for l, h in
                             zip(summary["improvement_ci_low"], summary["improvement_ci_high"])],
        "t": summary["t_statistic"].map("{:.3f}".format),
        "p (2-sided)": summary["p_value_two_sided"].map("{:.4g}".format),
        "Entropy sig. higher?": summary["significantly_higher"].map({True: "YES", False: "no"}),
    })
    print(show.to_string(index=False))
    print("\nReminder: all numbers = agreement with the FIREWALL's own labels on "
          f"{len(test_pool):,} PortScan records, not independent attack-detection accuracy.")

    banner("FINDINGS - explained stage by stage")
    n = len(per_seed)
    nfw1 = int(test_pool["firewall_pred"].sum())
    print(f"1. Setup: the firewall was trained on every attack type including PortScan. "
          f"Both clones were built from non-PortScan data only, so PortScan is unseen "
          f"to them. {n} seeds were run; each seed re-draws its query rows, candidate "
          f"pool, and network initialisation, while the {len(test_pool):,} PortScan "
          f"test records stay fixed.")
    print(f"2. Reference labels: the firewall flags {nfw1:,} of {len(test_pool):,} "
          f"PortScan test records as malicious.")
    if nfw1 == len(test_pool) or nfw1 == 0:
        print("   LIMITATION: the firewall outputs a single class on this set. "
              "With zero_division=0, precision is 1.0 for a clone that flags >=1 record "
              "(no false positives are possible) and 0.0 if it flags none; precision "
              "and F1 are then driven almost entirely by recall. Overall fidelity "
              "equals recall in this case. Treat precision as weakly informative.")
    for _, r in summary.iterrows():
        direction = "higher" if r["mean_improvement_pp"] > 0 else (
            "lower" if r["mean_improvement_pp"] < 0 else "identical")
        verdict = ("statistically significant" if r["significantly_higher"]
                   else "NOT a statistically significant improvement")
        extra = (" (differences were identical across seeds, so t/p are degenerate)"
                 if r["degenerate_zero_variance"] else "")
        print(f"3. {r['metric']}: Entropy {r['entropy_mean']:.4f} vs Baseline "
              f"{r['baseline_mean']:.4f} -> {r['mean_improvement_pp']:+.3f} pp "
              f"({direction}), 95% CI [{r['improvement_ci_low']:+.3f}, "
              f"{r['improvement_ci_high']:+.3f}] pp, p={r['p_value_two_sided']:.4g}: "
              f"{verdict}{extra}.")
    sig = summary["significantly_higher"].sum()
    print(f"\n4. Overall: Entropy is significantly higher on {sig} of {len(summary)} "
          f"metrics at alpha={ALPHA}. " +
          ("This supports the claim that entropy-guided queries help the stolen logic "
           "generalise to an unseen attack class." if sig >= 3 else
           "The evidence that entropy sampling helps on unseen PortScan traffic is "
           "limited or mixed; do not claim a robust advantage." if sig >= 1 else
           "No metric shows a significant entropy advantage on PortScan in this run; "
           "report this honestly rather than assuming one."))
    print(f"5. Caveats: single dataset, single unseen class, 8 features, {n} seeds; "
          "the 20 seeds share one firewall and one PortScan test pool so they are "
          "not fully independent; CI/p-values reflect seed-to-seed variation only.")


def write_readme(summary, per_seed, test_pool, path):
    n = len(per_seed)
    lines = [
        "# Task 6B - PortScan Drift Test: auto-generated results",
        "",
        "> Generated by `task6B_portscan_drift.py` from the numbers computed in this run.",
        "> All metrics are **clone-to-firewall fidelity** (the firewall's own labels are the",
        "> reference), **not** independent real-world attack-detection accuracy.",
        "",
        f"* Seeds: {n}  |  PortScan test records: {len(test_pool):,}  |  "
        f"firewall flags {int(test_pool['firewall_pred'].sum()):,} as malicious",
        f"* Attacker source: `{ATTACKER_SOURCE}`; fixed query/candidate source rows shared across seeds; candidates perturbed: `{PERTURB_CANDIDATES}`",
        f"* Epochs {EPOCHS}, batch {BATCH_SIZE}, lr {LEARNING_RATE}",
        "",
        "## Results (mean over seeds; difference = Entropy - Baseline, paired)",
        "",
        "| Metric | Baseline mean (sd) | Entropy mean (sd) | Paired diff pp | 95% CI pp | t | p (2-sided) | Sig. higher |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, r in summary.iterrows():
        lines.append(
            f"| {r['metric']} | {r['baseline_mean']:.4f} ({r['baseline_std']:.4f}) | "
            f"{r['entropy_mean']:.4f} ({r['entropy_std']:.4f}) | "
            f"{r['mean_improvement_pp']:+.3f} | [{r['improvement_ci_low']:+.3f}, "
            f"{r['improvement_ci_high']:+.3f}] | {r['t_statistic']:.3f} | "
            f"{r['p_value_two_sided']:.4g} | {'YES' if r['significantly_higher'] else 'no'} |")
    sig = int(summary["significantly_higher"].sum())
    lines += [
        "", "## Interpretation", "",
        f"Entropy is significantly higher on **{sig} of {len(summary)}** metrics "
        f"(alpha = {ALPHA}, CI lower bound > 0 and p < alpha).",
        "A non-significant result means the data cannot distinguish the clones; it does "
        "not prove they are equal.",
        "If the firewall labels every PortScan record malicious, precision is trivially "
        "1.0 for any clone that flags at least one record and the comparison rests on "
        "recall. See `STUDY_GUIDE_README.md` for formulas and methodology.", "",
        "## Output files", "",
        "* `task6B_portscan_drift_test_pool.csv` - fixed PortScan records + firewall labels",
        "* `task6B_portscan_per_seed_results.csv` - metrics and confusion counts per seed",
        "* `task6B_portscan_statistical_summary.csv` - means, CIs, paired statistics",
        "* `task6B_source_row_provenance.csv` - source row indices and query/candidate role",
    ]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


# ============================================================================
# 8. MAIN
# ============================================================================
def main():
    t_start = time.time()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    data = load_dataset()
    fw, idx_tr, idx_ho = train_firewall(data)
    test_pool = build_portscan_test_pool(data, fw, idx_ho)

    # fingerprint to prove the firewall is never modified between runs
    fingerprint_before = fw.predict(test_pool[FEATURES].values).copy()

    # Build ONE fixed source query set and ONE fixed candidate pool.
    # Both come only from the firewall's training partition and exclude PortScan.
    nonps_train = np.intersect1d(
        np.where(~data["is_portscan"].values)[0], idx_tr)
    banner("STAGE 4 - Fixed non-PortScan source sets and leakage checks")
    check(not data.loc[nonps_train, "is_portscan"].any(),
          "PortScan excluded from the firewall-training source pool")
    check(len(nonps_train) >= N_QUERY + N_CANDIDATES,
          f"source pool ({len(nonps_train):,}) can supply {N_QUERY:,} query + "
          f"{N_CANDIDATES:,} candidate rows")

    # Deterministic, shared source rows across all 20 seeds.
    source_rng = np.random.RandomState(42)
    selected = source_rng.choice(nonps_train, size=N_QUERY + N_CANDIDATES,
                                 replace=False)
    query_idx = selected[:N_QUERY]
    candidate_idx = selected[N_QUERY:]
    check(len(np.intersect1d(query_idx, candidate_idx)) == 0,
          "fixed query and candidate source rows are disjoint")
    check(not data.loc[query_idx, "is_portscan"].any(),
          "no PortScan in the fixed 5,000 query source rows")
    check(not data.loc[candidate_idx, "is_portscan"].any(),
          "no PortScan in the fixed 20,000 candidate source rows")
    check(len(np.intersect1d(test_pool.index.values, query_idx)) == 0 and
          len(np.intersect1d(test_pool.index.values, candidate_idx)) == 0,
          "PortScan test rows are disjoint from all clone source rows")

    # Apply the Task-2-style perturbation ONCE, so every seed receives the
    # same query examples and candidate examples. Only the split/model varies.
    X_all = data[FEATURES].values
    query_rng = np.random.RandomState(420)
    candidate_rng = np.random.RandomState(421)
    Xq = perturb(X_all[query_idx], query_rng)
    yq = fw.predict(Xq).astype(int)
    Xc_raw = X_all[candidate_idx].astype(float)
    Xc = perturb(Xc_raw, candidate_rng) if PERTURB_CANDIDATES else Xc_raw
    check(len(np.unique(yq)) == 2,
          "fixed 5,000 firewall-labelled query set contains both classes")
    print(f"  fixed query rows: {len(query_idx):,}; fixed candidates: {len(candidate_idx):,}")
    print("  source rows are sampled from firewall_train only; PortScan excluded")

    # Save source-index provenance to make leakage checks auditable.
    provenance = pd.DataFrame({
        "source_row_index": np.concatenate([query_idx, candidate_idx]),
        "source_role": (["query"] * len(query_idx) +
                        ["entropy_candidate"] * len(candidate_idx))
    })
    provenance.to_csv(os.path.join(OUTPUT_DIR,
                      "task6B_source_row_provenance.csv"), index=False)

    # save fixed test pool
    pool_out = test_pool[FEATURES + ["Label_original", "firewall_true_label", "firewall_pred"]].copy()
    pool_out.insert(0, "original_row_index", test_pool.index.values)
    pool_out.to_csv(os.path.join(OUTPUT_DIR, "task6B_portscan_drift_test_pool.csv"), index=False)

    banner(f"STAGE 5 - Running {len(SEEDS)} seeds")
    results = []
    for i, seed in enumerate(SEEDS, 1):
        t0 = time.time()
        print(f"\n--- seed {seed}  ({i}/{len(SEEDS)}) ---")
        row = run_seed(seed, Xq, yq, Xc, fw, test_pool)
        results.append(row)
        print(f"  disjoint query/candidate sources verified, no PortScan, no test leakage")
        print(f"  Baseline : P={row['baseline_precision']:.4f} R={row['baseline_recall']:.4f} "
              f"F1={row['baseline_f1']:.4f} Fid={row['baseline_fidelity']:.4f}")
        print(f"  Entropy  : P={row['entropy_precision']:.4f} R={row['entropy_recall']:.4f} "
              f"F1={row['entropy_f1']:.4f} Fid={row['entropy_fidelity']:.4f}  "
              f"({time.time() - t0:.0f}s)")

    banner("STAGE 6 - Firewall integrity check")
    fingerprint_after = fw.predict(test_pool[FEATURES].values)
    check(np.array_equal(fingerprint_before, fingerprint_after),
          "fixed firewall gives identical outputs after all seeds (not retrained/modified)")

    per_seed = pd.DataFrame(results)
    summary = build_summary(per_seed)
    per_seed.to_csv(os.path.join(OUTPUT_DIR, "task6B_portscan_per_seed_results.csv"), index=False)
    summary.to_csv(os.path.join(OUTPUT_DIR, "task6B_portscan_statistical_summary.csv"), index=False)
    write_readme(summary, per_seed, test_pool,
                 os.path.join(OUTPUT_DIR, "README_task6B_results.md"))
    print_final_report(summary, per_seed, test_pool)
    print(f"\nSaved outputs to ./{OUTPUT_DIR}/   (total {(time.time() - t_start) / 60:.1f} min)")


if __name__ == "__main__":
    main()
