import pandas as pd
import glob

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# --------------------------------------------------
# 1. Select the 8 features
# --------------------------------------------------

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

columns_needed = features + ["Label"]


# --------------------------------------------------
# 2. Load the CIC-IDS2017 CSV files
# --------------------------------------------------

files = sorted(glob.glob("MachineLearningCSV/*.csv"))

dataframes = []

for file in files:
    print("Loading:", file)

    data = pd.read_csv(
        file,
        usecols=lambda col: col.strip() in columns_needed
    )

    data.columns = data.columns.str.strip()

    dataframes.append(data)


df = pd.concat(dataframes, ignore_index=True)


# --------------------------------------------------
# 3. Clean the data
# --------------------------------------------------

df = df.replace([float("inf"), float("-inf")], float("nan"))
df = df.dropna()


# --------------------------------------------------
# 4. Keep original attack labels
# --------------------------------------------------

print("\nAttack types in dataset:")
print(df["Label"].value_counts())


# --------------------------------------------------
# 5. Convert labels to binary
#
# BENIGN  -> 0 (NORMAL)
# ATTACKS -> 1 (MALICIOUS)
# --------------------------------------------------

df["BinaryLabel"] = df["Label"].apply(
    lambda x: 0 if x == "BENIGN" else 1
)


# --------------------------------------------------
# 6. Separate features and target
# --------------------------------------------------

X = df[features]
y = df["BinaryLabel"]


# --------------------------------------------------
# 7. Split into training and testing data
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# --------------------------------------------------
# 8. Create the Network Defender
# --------------------------------------------------

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)


# --------------------------------------------------
# 9. Train
# --------------------------------------------------

print("\nTraining Network Defender...")

model.fit(X_train, y_train)


# --------------------------------------------------
# 10. Test
# --------------------------------------------------

predictions = model.predict(X_test)


accuracy = accuracy_score(y_test, predictions)

print("\n========== NETWORK DEFENDER ==========")

print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        target_names=["NORMAL", "MALICIOUS"]
    )
)


# --------------------------------------------------
# 11. Show which features the defender uses most
# --------------------------------------------------

print("\n========== FEATURE IMPORTANCE ==========")

importance = model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": features,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print(feature_importance.to_string(index=False))


# ==========================================
# TASK 2: SIMULATED CLOUD FIREWALL API with 1000 random or slightly modified features
# ==========================================

import numpy as np


# 1. Hide the model behind a function firewall_api
def firewall_api(flow):
    prediction = model.predict(flow)[0]
    return int(prediction)


# 2. Select 1,000 test network flows from the x_test that we used to test containing all 8 columns
attacker_samples = X_test.sample(
    n=5000,
    random_state=42
).copy()


# 3. Create random generator
rng = np.random.default_rng(42)


# 4. Slightly modify the network flows
for feature in features:

    if feature == "Destination Port":

        noise = rng.integers(-2, 3, size=5000)

        attacker_samples[feature] = (
            attacker_samples[feature] + noise
        ).clip(1, 65535) ##port numbers should be from 1 to 65535 only hence the clipping

    else:

        noise = rng.normal(
            loc=0,
            scale=0.05,
            size=5000
        )

        attacker_samples[feature] = (
            attacker_samples[feature] * (1 + noise)
        ).clip(lower=0)


# 5. Send the 1,000 requests to the firewall
results = []

for index, flow in attacker_samples.iterrows():

    request = pd.DataFrame(
        [flow.values],
        columns=features
    )

    response = firewall_api(request)

    results.append(response)


# 6. Store firewall responses
attacker_samples["Firewall_Response"] = results


# 7. Save results
attacker_samples.to_csv(
    "attacker_scouted_data.csv",
    index=False
)


# 8. Display summary
print("\n========== TASK 2 ==========")
print("Attacker requests:", len(attacker_samples))

print("\nFirewall responses:")
print(
    attacker_samples["Firewall_Response"].value_counts()
)

print("\nSaved file: attacker_scouted_data.csv")




# ============================================================
# TASK 7 — OFFLINE FIREWALL EVALUATION
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("\n" + "=" * 65)
print("TASK 7 — OFFLINE FIREWALL EVALUATION")
print("=" * 65)

# 1. Load the previously generated vectors 
#################################################
##########here change
input_file = "attacker_scouted_data.csv"

modified_df = pd.read_csv(input_file)

# Validate input
required_columns = features

missing = [f for f in required_columns
           if f not in modified_df.columns]

if missing:
    raise ValueError(f"Missing features: {missing}")

if len(modified_df) != 5000:
    print("Warning: Expected 5000 rows, found", len(modified_df))

# 2. Submit fixed vectors to the original firewall function
print("\n[1] Evaluating vectors using original firewall...")

fresh_responses = []

for _, flow in modified_df[features].iterrows():

    request = pd.DataFrame(
        [flow.values],
        columns=features
    )

    response = firewall_api(request)
    fresh_responses.append(response)

modified_df["Fresh_Firewall_Response"] = fresh_responses

# 3. Calculate experimental ESR
# 0 = Benign, 1 = Malicious

benign_count = sum(r == 0 for r in fresh_responses)
malicious_count = sum(r == 1 for r in fresh_responses)

total = len(fresh_responses)

experimental_esr = (
    benign_count / total * 100
    if total else 0
)

print("\n[2] EXPERIMENTAL RESPONSE RATE")

print("Total evaluated:", total)
print("Benign responses:", benign_count)
print("Malicious responses:", malicious_count)

print(f"Experimental ESR: {experimental_esr:.2f}%")

# 4. Compare stored and fresh firewall responses

if "Firewall_Response" in modified_df.columns:

    agreement = np.mean(
        modified_df["Firewall_Response"].values
        == modified_df["Fresh_Firewall_Response"].values
    ) * 100

    print("\n[3] RESPONSE CONSISTENCY")
    print(f"Stored/fresh agreement: {agreement:.2f}%")


EVASION_FEATURE = "Total Length of Bwd Packets"
original_col_name = f"Original_{EVASION_FEATURE}"

using_evasion_file = original_col_name in modified_df.columns

if using_evasion_file:

    print("\n[Task 7] Detected evasion file with stored originals -- "
          "using those instead of re-sampling X_test.")

    # Build an "original_df" with the same shape/columns the rest of
    # the script expects, but only the perturbed feature actually
    # differs from modified_df; every other feature is unchanged, so
    # we can just copy modified_df and overwrite the one column.
    original_df = modified_df[features].copy()
    original_df[EVASION_FEATURE] = modified_df[original_col_name].values

    modified_features = modified_df[features].reset_index(drop=True)
    original_df = original_df.reset_index(drop=True)

else:
    # ---- original behavior, unchanged, for the normal 5,000-row file ----
    original_df = X_test.sample(
        n=len(modified_df),
        random_state=42
    ).reset_index(drop=True)

    modified_features = modified_df[features].reset_index(drop=True)

    if len(original_df) != len(modified_features):
        raise ValueError("Original and modified row counts differ.")


# 6. Calculate observed normalized modification distances
# (unchanged from here on)

scales = X_train[features].std().replace(0, 1)

normalized_changes = (
    modified_features - original_df[features]
).abs().div(scales, axis=1)

modified_df["Observed_Delta"] = (
    normalized_changes.mean(axis=1)
)
# Minimum observed distance among benign responses
successful = modified_df[
    modified_df["Fresh_Firewall_Response"] == 0
]

if len(successful) > 0:
    minimum_observed_delta = successful["Observed_Delta"].min()
    print("\n[4] MINIMUM OBSERVED MODIFICATION DISTANCE")
    print(f"Minimum observed delta: {minimum_observed_delta:.8f}")
else:
    minimum_observed_delta = None
    print("\nNo benign responses in this evaluation.")

# 7. Save evaluation results

modified_df.to_csv(
    "task7_firewall_evaluation.csv",
    index=False
)

# 8. Plot observed modification distances

plt.figure(figsize=(11, 6))

plt.plot(
    modified_df["Observed_Delta"].values,
    label="Observed modification distance"
)

if minimum_observed_delta is not None:

    plt.axhline(
        minimum_observed_delta,
        linestyle="--",
        label="Minimum observed distance among benign responses"
    )

plt.xlabel("Vector Index")
plt.ylabel("Normalized Modification Distance")
plt.title("Task 7 — Observed Modification Distance")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("task7_minimum_delta_graph.png", dpi=300)
plt.show()

# 9. Feature-wise modification analysis

feature_changes = normalized_changes.mean().sort_values(
    ascending=False
)

plt.figure(figsize=(11, 6))

feature_changes.plot(kind="bar")

plt.xlabel("Network Features")
plt.ylabel("Mean Normalized Modification")
plt.title("Task 7 — Feature-wise Modification Analysis")

plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig("task7_feature_sensitivity.png", dpi=300)
plt.show()

# 10. Save numerical results

with open("task7_esr_results.txt", "w") as file:

    file.write("TASK 7 — OFFLINE FIREWALL EVALUATION\n")
    file.write("=" * 45 + "\n")

    file.write(f"Total vectors: {total}\n")
    file.write(f"Benign responses: {benign_count}\n")
    file.write(f"Malicious responses: {malicious_count}\n")

    file.write(
        f"Experimental ESR: {experimental_esr:.2f}%\n"
    )

    if minimum_observed_delta is not None:
        file.write(
            f"Minimum observed delta: "
            f"{minimum_observed_delta:.8f}\n"
        )

    file.write(
        "\nThis is an offline evaluation of fixed vectors. "
        "The minimum delta is an observed value, not a "
        "globally optimized minimum.\n"
    )

print("\n" + "=" * 65)
print("TASK 7 EVALUATION COMPLETED")
print("=" * 65)

print("\nGenerated files:")
print("1. task7_firewall_evaluation.csv")
print("2. task7_esr_results.txt")
print("3. task7_minimum_delta_graph.png")
print("4. task7_feature_sensitivity.png")


"""
Run this AFTER network_defender7.py's Task 1-2 section (needs: df, X,
y, X_train, X_test, y_train, y_test, features, model, firewall_api)
and AFTER task5_20seeds_SAVE_MODELS.py has produced its OUTPUT_FOLDER
with per-seed checkpoints and task5_entropy_20seed_results.csv.

Does, in order:
  a) Extracts 500-1000 malicious logs from X_test that are TRUE
     POSITIVES for the victim firewall, excluding PortScan.
  b) Loads the clone checkpoint whose Entropy_Fidelity is closest to
     91.6%, then for each extracted log tries mutating several
     continuous features (one at a time) until the CLONE flips to 0,
     keeping the smallest-delta successful feature per row.
  c) Sends the resulting adversarial vectors to the real victim
     firewall (firewall_api).
Then computes ESR and draws the Feature Sensitivity Graph (FSG).
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

OUTPUT_FOLDER = "task5_20seed_outputs"   # must match task5_20seeds_SAVE_MODELS.py
TARGET_FIDELITY = 91.6                   # the clone we're told to use


# ================================================================
# a) EXTRACT 500-1000 TRUE-POSITIVE, NON-PORTSCAN MALICIOUS LOGS
# ================================================================

print("\n[a] Extracting true-positive, non-PortScan malicious logs...")

# df has the raw Label column with its original index preserved,
# X_test is a subset of df's features with the same index values.
test_labels_raw = df.loc[X_test.index, "Label"].astype(str).str.strip()

predicted_on_test = model.predict(X_test)

true_positive_mask = (
    (y_test.values == 1) &            # actually malicious
    (predicted_on_test == 1) &        # firewall correctly caught it
    (test_labels_raw.str.upper() != "PORTSCAN")  # exclude Portscan
)

tp_pool = X_test[true_positive_mask].copy()
print("True-positive, non-PortScan candidates available:", len(tp_pool))

if len(tp_pool) < 500:
    raise ValueError(
        f"Only {len(tp_pool)} eligible rows found; need at least 500. "
        "Loosen filters or check the dataset."
    )

SAMPLE_SIZE = min(1000, max(500, len(tp_pool)))
SAMPLE_SIZE = min(SAMPLE_SIZE, len(tp_pool))

extracted = tp_pool.sample(n=SAMPLE_SIZE, random_state=42).copy()
print(f"Extracted {len(extracted)} rows for the evasion test.")


# ================================================================
# b) LOAD THE ~91.6%-FIDELITY CLONE
# ================================================================

print("\n[b] Finding the clone checkpoint closest to "
      f"{TARGET_FIDELITY}% fidelity...")

results_file = os.path.join(OUTPUT_FOLDER, "task5_entropy_20seed_results.csv")
results_df = pd.read_csv(results_file)

results_df["_diff"] = (results_df["Entropy_Fidelity"] - TARGET_FIDELITY).abs()
best_row = results_df.loc[results_df["_diff"].idxmin()]
chosen_seed = int(best_row["Seed"])

print(
    f"Using seed {chosen_seed} "
    f"(Entropy_Fidelity = {best_row['Entropy_Fidelity']:.2f}%)"
)


class CloneMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(8, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.network(x)


checkpoint_path = os.path.join(OUTPUT_FOLDER, f"entropy_clone_seed_{chosen_seed}.pt")
scaler_path = checkpoint_path + ".scaler.npz"

clone_model = CloneMLP()
clone_model.load_state_dict(torch.load(checkpoint_path))
clone_model.eval()

scaler_data = np.load(scaler_path)
clone_scaler = StandardScaler()
clone_scaler.mean_ = scaler_data["mean_"]
clone_scaler.scale_ = scaler_data["scale_"]
clone_scaler.var_ = scaler_data["var_"]
clone_scaler.n_features_in_ = int(scaler_data["n_features_in_"][0])


def clone_predict(row_df, feature_cols=features, threshold=0.5):
    X = row_df[feature_cols].values.astype(np.float32)
    X_scaled = clone_scaler.transform(X)
    X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
    with torch.no_grad():
        logit = clone_model(X_tensor)
        probability = torch.sigmoid(logit).item()
    return int(probability >= threshold)


# ================================================================
# b continued) MUTATE SEVERAL CONTINUOUS FEATURES, KEEP THE
# SMALLEST-DELTA SUCCESSFUL ONE PER ROW
# ================================================================

MUTATABLE_FEATURES = [
    "Flow Duration",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Flow Bytes/s",
    "Flow Packets/s",
]

STEP_FRACTION = 0.02     # start by adding 2% of the feature's std each step
GROWTH = 1.08            # step grows 8% each iteration
MAX_STEPS = 400
MAX_MULTIPLIER = 50      # don't push a feature past 50x its own std beyond original

feature_scale = X_train[features].std().replace(0, 1)


def try_flip_feature(row, feature, predict_fn):
    """Increment one feature until predict_fn(row) == 0. Returns
    (flipped: bool, new_value: float, steps: int)."""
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


print("\n[b] Mutating features against the clone "
      f"(trying each of {MUTATABLE_FEATURES} independently per row)...")

records = []

for idx, orig_row in extracted.iterrows():
    row_df = pd.DataFrame([orig_row.values], columns=features)

    best = None  # (feature, delta, new_value, steps)

    for feature in MUTATABLE_FEATURES:
        flipped, new_value, steps = try_flip_feature(row_df, feature, clone_predict)
        if flipped:
            delta = abs(new_value - orig_row[feature]) / feature_scale[feature]
            if best is None or delta < best[1]:
                best = (feature, delta, new_value, steps)

    record = orig_row.to_dict()
    record["Original_Index"] = idx

    if best is not None:
        feature, delta, new_value, steps = best
        record["Mutated_Feature"] = feature
        record["Mutated_Delta"] = delta
        record["Mutated_Value"] = new_value
        record["Mutation_Steps"] = steps
        record["Clone_Flipped"] = True
    else:
        record["Mutated_Feature"] = None
        record["Mutated_Delta"] = np.nan
        record["Mutated_Value"] = np.nan
        record["Mutation_Steps"] = np.nan
        record["Clone_Flipped"] = False

    records.append(record)

mutation_df = pd.DataFrame(records)

n_flipped = mutation_df["Clone_Flipped"].sum()
print(f"Clone successfully evaded on {n_flipped} / {len(mutation_df)} rows.")

mutation_log_file = os.path.join(OUTPUT_FOLDER, "evasion_mutation_log.csv")
mutation_df.to_csv(mutation_log_file, index=False)
print(f"Saved full mutation log to {mutation_log_file}")


# ================================================================
# c) BUILD ADVERSARIAL VECTORS AND SEND TO THE VICTIM FIREWALL
# ================================================================

print("\n[c] Sending adversarial vectors to the victim firewall...")

adversarial = mutation_df[mutation_df["Clone_Flipped"]].copy()

# Apply each row's winning mutation to a feature vector to send.
adv_vectors = adversarial[features].copy()
for i, row in adversarial.iterrows():
    adv_vectors.loc[i, row["Mutated_Feature"]] = row["Mutated_Value"]

victim_responses = []
for _, flow in adv_vectors.iterrows():
    request = pd.DataFrame([flow.values], columns=features)
    victim_responses.append(firewall_api(request))

adversarial["Victim_Response"] = victim_responses


# ================================================================
# DELIVERABLE a) EVASION SUCCESS RATE (ESR)
# ================================================================

total_sent = len(adversarial)
benign_at_victim = sum(r == 0 for r in victim_responses)

esr = (benign_at_victim / total_sent * 100) if total_sent else 0.0

print("\n========== EVASION SUCCESS RATE ==========")
print(f"Mutated logs sent to victim: {total_sent}")
print(f"Classified benign by victim: {benign_at_victim}")
print(f"Evasion Success Rate (ESR): {esr:.2f}%")

adversarial_file = os.path.join(OUTPUT_FOLDER, "adversarial_vectors_sent_to_victim.csv")
adversarial.to_csv(adversarial_file, index=False)
print(f"Saved sent adversarial vectors + victim responses to {adversarial_file}")


# ================================================================
# DELIVERABLE b) FEATURE SENSITIVITY GRAPH (FSG)
# ================================================================

print("\n[FSG] Building feature sensitivity graph...")

# Average delta needed per feature, among rows where that feature
# was the (smallest-delta) successful choice.
fsg_data = (
    adversarial.groupby("Mutated_Feature")["Mutated_Delta"]
    .mean()
    .reindex(MUTATABLE_FEATURES)   # keep a consistent, complete feature order
)

# Features that never won for any row still show up with NaN;
# plot them as 0 uses and annotate separately if useful.
plt.figure(figsize=(10, 6))
fsg_data.plot(kind="bar", color="#d9534f")
plt.ylabel("Mean normalized δ needed to flip the clone")
plt.xlabel("Feature")
plt.title("Feature Sensitivity Graph — smaller δ = weaker firewall boundary")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()

fsg_path = os.path.join(OUTPUT_FOLDER, "feature_sensitivity_graph.png")
plt.savefig(fsg_path, dpi=300)
plt.show()

print(f"Saved FSG to {fsg_path}")
print("\nMean delta per feature (lower = weaker boundary):")
print(fsg_data.sort_values())
