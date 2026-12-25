"""
TASK 8 — Clone architecture comparison, holding the training data fixed.

Unlike the earlier clone_architecture_comparison.py (which let each new
architecture pick its OWN entropy-selected queries, so each model trained
on a different 6,000-row set), this version reconstructs the EXACT SAME
6,000-row dataset used to train the 91.6%-fidelity MLP clone (seed 2222):
  - the same 4,000-row train split of attacker_scouted_data.csv (random_state=2222)
  - plus the same 1,000 entropy-selected, firewall-labelled rows saved at
    task5_20seed_outputs/entropy_queries_seed_2222.csv

All four architectures below are trained on that identical 6,000-row set,
so any difference in Clone-Side Fidelity / Evasion / Transfer ESR is
attributable to architecture alone, not to different training data.

Architectures compared:
  1. MLP            (reloaded from the existing seed-2222 checkpoint)
  2. RandomForest    (tree-based)
  3. GradientBoosting / XGBoost (tree-based)
  4. SVM (RBF)       (kernel-based)

Needs: MachineLearningCSV/*.csv, attacker_scouted_data.csv, and
task5_20seed_outputs/ (with entropy_clone_seed_2222.pt + .scaler.npz +
entropy_queries_seed_2222.csv) all in the working directory.
"""

import os
import glob
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 2222                 # the seed whose MLP hit 91.6% fidelity
OUTPUT_FOLDER = "task5_20seed_outputs"

features = [
    "Destination Port",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Flow Bytes/s",
    "Flow Packets/s"
]


# ================================================================
# 1. LOAD DATA, TRAIN THE VICTIM FIREWALL
# ================================================================

print("[1] Loading CIC-IDS2017 dataset...")

files = sorted(glob.glob("MachineLearningCSV/*.csv"))
columns_needed = features + ["Label"]
dataframes = []

for file in files:
    print("Loading:", file)
    temp = pd.read_csv(file, usecols=lambda c: c.strip() in columns_needed)
    temp.columns = temp.columns.str.strip()
    dataframes.append(temp)

df = pd.concat(dataframes, ignore_index=True)

for col in features:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=features + ["Label"]).copy()
df["Label"] = df["Label"].astype(str).str.strip()
df["BinaryLabel"] = (df["Label"].str.upper() != "BENIGN").astype(int)

X = df[features]
y = df["BinaryLabel"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print("[2] Training victim firewall...")
firewall_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
firewall_model.fit(X_train, y_train)

print("\nVictim firewall feature importances (reference):")
victim_importance = pd.Series(
    firewall_model.feature_importances_, index=features
).sort_values(ascending=False)
print(victim_importance.to_string())


def firewall_api(flow_df):
    return int(firewall_model.predict(flow_df)[0])


# ================================================================
# 2. RECONSTRUCT THE EXACT SAME 6,000-ROW TRAINING SET AS SEED 2222
# ================================================================

print(f"\n[3] Reconstructing seed {SEED}'s exact 6,000-row training set...")

clone_df = pd.read_csv("attacker_scouted_data.csv")
X_clone = clone_df[features].astype(np.float64)
y_clone = clone_df["Firewall_Response"].values.astype(np.float64)

X_train_clone, X_test_clone, y_train_clone, y_test_clone = train_test_split(
    X_clone, y_clone, test_size=0.20, random_state=SEED, stratify=y_clone
)

query_file = os.path.join(OUTPUT_FOLDER, f"entropy_queries_seed_{SEED}.csv")
queried_df = pd.read_csv(query_file)

X_new = queried_df[features].astype(np.float64)
y_new = queried_df["Firewall_Response"].values.astype(np.float64)

X_augmented = pd.concat([X_train_clone, X_new], ignore_index=True)
y_augmented = np.concatenate([y_train_clone, y_new])

print(f"Fixed training set size: {len(X_augmented)} "
      f"({len(X_train_clone)} original + {len(X_new)} entropy-selected)")
print(f"Held-out test set size: {len(X_test_clone)} (unchanged across all models)")


# ================================================================
# 3. EXTRACT THE SAME 1,000 TRUE-POSITIVE, NON-PORTSCAN LOGS
# ================================================================

print("\n[4] Extracting true-positive, non-PortScan logs...")

test_labels_raw = df.loc[X_test.index, "Label"].astype(str).str.strip()
predicted_on_test = firewall_model.predict(X_test)

true_positive_mask = (
    (y_test.values == 1) &
    (predicted_on_test == 1) &
    (test_labels_raw.str.upper() != "PORTSCAN")
)

tp_pool = X_test[true_positive_mask].copy()
extracted = tp_pool.sample(n=min(1000, len(tp_pool)), random_state=42).copy()
print(f"Extracted {len(extracted)} rows.")


# ================================================================
# 4. SAME MUTATION LOGIC AS BEFORE
# ================================================================

MUTATABLE_FEATURES = [
    "Flow Duration",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Flow Bytes/s",
    "Flow Packets/s",
]

STEP_FRACTION = 0.02
GROWTH = 1.08
MAX_STEPS = 400
MAX_MULTIPLIER = 50

feature_scale = X_train[features].std().replace(0, 1)


def try_flip_feature(row, feature, predict_fn):
    value = float(row[feature].iloc[0])
    scale = feature_scale[feature]
    step = STEP_FRACTION * scale
    cur_step = step
    test_row = row.copy()

    for n in range(1, MAX_STEPS + 1):
        value += cur_step
        cur_step *= GROWTH

        if value > row[feature].iloc[0] + MAX_MULTIPLIER * scale:
            return False, value, n

        test_row[feature] = value
        if predict_fn(test_row) == 0:
            return True, value, n

    return False, value, MAX_STEPS


def run_mutation_and_esr(predict_fn, model_name):
    print(f"\n[{model_name}] Mutating {len(extracted)} rows...")

    records = []
    for idx, orig_row in extracted.iterrows():
        row_df = pd.DataFrame([orig_row.values], columns=features)
        best = None

        for feature in MUTATABLE_FEATURES:
            flipped, new_value, steps = try_flip_feature(row_df, feature, predict_fn)
            if flipped:
                delta = abs(new_value - orig_row[feature]) / feature_scale[feature]
                if best is None or delta < best[1]:
                    best = (feature, delta, new_value, steps)

        record = orig_row.to_dict()
        if best is not None:
            feature, delta, new_value, steps = best
            record["Mutated_Feature"] = feature
            record["Mutated_Value"] = new_value
            record["Clone_Flipped"] = True
        else:
            record["Mutated_Feature"] = None
            record["Mutated_Value"] = np.nan
            record["Clone_Flipped"] = False
        records.append(record)

    mutation_df = pd.DataFrame(records)
    n_flipped = int(mutation_df["Clone_Flipped"].sum())
    clone_evasion_pct = n_flipped / len(mutation_df) * 100
    print(f"[{model_name}] Clone-side evasion: {n_flipped}/{len(mutation_df)} "
          f"({clone_evasion_pct:.1f}%)")

    adversarial = mutation_df[mutation_df["Clone_Flipped"]].copy()
    if len(adversarial) == 0:
        return clone_evasion_pct, 0.0

    adv_vectors = adversarial[features].copy()
    for i, row in adversarial.iterrows():
        adv_vectors.loc[i, row["Mutated_Feature"]] = row["Mutated_Value"]

    victim_responses = []
    for _, flow in adv_vectors.iterrows():
        request = pd.DataFrame([flow.values], columns=features)
        victim_responses.append(firewall_api(request))

    total_sent = len(adversarial)
    benign_at_victim = sum(r == 0 for r in victim_responses)
    esr = benign_at_victim / total_sent * 100

    print(f"[{model_name}] ESR against victim: {esr:.2f}% ({benign_at_victim}/{total_sent})")
    return clone_evasion_pct, esr


# ================================================================
# 5. MLP CLONE — RELOADED FROM THE EXISTING SEED-2222 CHECKPOINT
# ================================================================

print(f"\n{'=' * 60}\nMLP (existing seed-{SEED} checkpoint)\n{'=' * 60}")


class CloneMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(8, 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU(),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.network(x)


checkpoint_path = os.path.join(OUTPUT_FOLDER, f"entropy_clone_seed_{SEED}.pt")
scaler_path = checkpoint_path + ".scaler.npz"

mlp_model = CloneMLP()
mlp_model.load_state_dict(torch.load(checkpoint_path))
mlp_model.eval()

scaler_data = np.load(scaler_path)
mlp_scaler = StandardScaler()
mlp_scaler.mean_ = scaler_data["mean_"]
mlp_scaler.scale_ = scaler_data["scale_"]
mlp_scaler.var_ = scaler_data["var_"]
mlp_scaler.n_features_in_ = int(scaler_data["n_features_in_"][0])


def mlp_predict_fn(row_df):
    X_vals = row_df[features].values.astype(np.float32)
    X_scaled = mlp_scaler.transform(X_vals)
    X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
    with torch.no_grad():
        probability = torch.sigmoid(mlp_model(X_tensor)).item()
    return int(probability >= 0.5)


X_test_clone_scaled = mlp_scaler.transform(X_test_clone.values.astype(np.float32))
with torch.no_grad():
    mlp_test_probs = torch.sigmoid(
        mlp_model(torch.tensor(X_test_clone_scaled, dtype=torch.float32))
    ).numpy().flatten()
mlp_fidelity = ((mlp_test_probs >= 0.5).astype(int) == y_test_clone).mean() * 100
print(f"Clone-side fidelity: {mlp_fidelity:.2f}%")

mlp_evasion_pct, mlp_esr = run_mutation_and_esr(mlp_predict_fn, "MLP")

results = [{
    "Model": "MLP",
    "Clone_Fidelity_%": mlp_fidelity,
    "Clone_Side_Evasion_%": mlp_evasion_pct,
    "Transfer_ESR_%": mlp_esr,
}]


# ================================================================
# 6. TRAIN RANDOM FOREST, GRADIENT BOOSTING (XGBOOST), SVM ON THE
# SAME FIXED 6,000-ROW TRAINING SET
# ================================================================

MODEL_CONFIGS = {
    "RandomForest": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
    "GradientBoosting_XGBoost": XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        eval_metric="logloss", random_state=SEED, n_jobs=-1
    ),
    "SVM_RBF": SVC(kernel="rbf", probability=True, random_state=SEED),
}

tree_importances = {}

for model_name, model in MODEL_CONFIGS.items():
    print(f"\n{'=' * 60}\n{model_name}\n{'=' * 60}")

    model.fit(X_augmented, y_augmented)
    clone_fidelity = (model.predict(X_test_clone) == y_test_clone).mean() * 100
    print(f"Clone-side fidelity: {clone_fidelity:.2f}%")

    if hasattr(model, "feature_importances_"):
        importance = pd.Series(
            model.feature_importances_, index=features
        ).sort_values(ascending=False)
        print(f"{model_name} feature importances:")
        print(importance.to_string())
        tree_importances[model_name] = importance

    def predict_fn(row_df, _model=model):
        return int(_model.predict(row_df[features])[0])

    evasion_pct, esr = run_mutation_and_esr(predict_fn, model_name)

    results.append({
        "Model": model_name,
        "Clone_Fidelity_%": clone_fidelity,
        "Clone_Side_Evasion_%": evasion_pct,
        "Transfer_ESR_%": esr,
    })


# ================================================================
# 7. FINAL COMPARISON TABLE
# ================================================================

results_df = pd.DataFrame(results)
results_df.to_csv("task8_architecture_comparison_results.csv", index=False)

print("\n" + "=" * 60)
print("TASK 8 — FINAL COMPARISON")
print("=" * 60)
print(results_df.to_string(index=False))

plt.figure(figsize=(9, 6))
plt.bar(results_df["Model"], results_df["Transfer_ESR_%"], color="#5cb85c")
plt.ylabel("Live Firewall Transfer ESR (%)")
plt.title("Transfer ESR by Clone Architecture")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig("task8_transfer_esr_comparison.png", dpi=300)


# ================================================================
# 8. CHECK: DO TREE CLONES RANK Total Length of Bwd Packets HIGH,
# AND DOES THAT LINE UP WITH A TRANSFER ESR JUMP?
# ================================================================

print("\n" + "=" * 60)
print("FEATURE IMPORTANCE ALIGNMENT CHECK")
print("=" * 60)

target_feature = "Total Length of Bwd Packets"
victim_rank = int(victim_importance.index.get_loc(target_feature)) + 1
print(f"Victim firewall ranks '{target_feature}' #{victim_rank} "
      f"of 8 (importance {victim_importance[target_feature]:.4f}).")

for model_name, importance in tree_importances.items():
    model_rank = int(importance.index.get_loc(target_feature)) + 1
    esr_value = results_df.loc[results_df["Model"] == model_name, "Transfer_ESR_%"].iloc[0]
    print(
        f"{model_name}: ranks '{target_feature}' #{model_rank} of 8 "
        f"(importance {importance[target_feature]:.4f}) -- "
        f"Transfer ESR = {esr_value:.2f}%"
    )

print(
    "\nIf a tree clone's rank for this feature is close to the victim's "
    f"(#{victim_rank}) AND its Transfer ESR is notably higher than the MLP's "
    f"({mlp_esr:.2f}%), that supports the hypothesis that matching the "
    "victim's feature-importance structure drives better transferability. "
    "If ranks diverge or ESR doesn't move accordingly, the alignment alone "
    "isn't sufficient to explain the result -- say so plainly rather than "
    "forcing the conclusion."
)

print("\nSaved: task8_architecture_comparison_results.csv")
print("Saved: task8_transfer_esr_comparison.png")
