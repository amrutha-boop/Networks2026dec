import os
import glob
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from scipy.stats import t, ttest_rel


# ================================================================
# TASK 6A — IMBALANCE TEST (98% BENIGN / 2% MALICIOUS)
# Compare the Task 5 Baseline clone with the Entropy clone.
# ================================================================


# ----------------------------- SETTINGS -------------------------

DATA_FOLDER = "MachineLearningCSV"
BASE_DATA_FILE = "attacker_scouted_data.csv"

# First run only the requested 98:2 distribution.
BENIGN_RATIO = 0.98
MALICIOUS_RATIO = 0.02

# 20,000 evaluation flows = 19,600 Benign + 400 Malicious.
TEST_POOL_SIZE = 20000

# Draw a larger candidate set, then select the exact 98:2 mix
# using the fixed firewall's responses.
TEST_CANDIDATE_SIZE = 100000

# Keep the same Task 5 entropy-learning settings.
POOL_SIZE = 20000
QUERY_SIZE = 1000

SEEDS = [
    42, 123, 456, 789, 1000,
    1111, 2222, 3333, 4444, 5555,
    6666, 7777, 8888, 9999, 10101,
    12121, 13131, 14141, 15151, 16161
]

BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 0.001
FIREWALL_SEED = 42

OUTPUT_FOLDER = "task6A_imbalance_outputs"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

FEATURES = [
    "Destination Port",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Flow Bytes/s",
    "Flow Packets/s"
]


# ----------------------------- REPRODUCIBILITY ------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ----------------------------- LOAD CIC DATA --------------------

print("\n" + "=" * 70)
print("TASK 6A — 98:2 IMBALANCE TEST")
print("=" * 70)

csv_files = glob.glob(os.path.join(DATA_FOLDER, "*.csv"))

if not csv_files:
    raise FileNotFoundError(
        f"No CSV files found in '{DATA_FOLDER}'. "
        "Place this script beside the MachineLearningCSV folder."
    )

required_columns = FEATURES + ["Label"]
frames = []

print("\n[1] Loading CIC-IDS2017 files...")

for file_path in csv_files:
    print("Loading:", file_path)

    part = pd.read_csv(
        file_path,
        usecols=lambda col: col.strip() in required_columns
    )
    part.columns = part.columns.str.strip()
    frames.append(part)

df = pd.concat(frames, ignore_index=True)

print("Rows loaded:", len(df))


# ----------------------------- CLEAN DATA -----------------------

print("\n[2] Cleaning the selected columns...")

for col in FEATURES:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=FEATURES + ["Label"]).copy()
df["Label"] = df["Label"].astype(str).str.strip()

# The firewall's binary training target:
# BENIGN = 0; every attack category = 1.
df["BinaryLabel"] = (
    df["Label"].str.upper() != "BENIGN"
).astype(int)

print("Rows after cleaning:", len(df))
print("Original CIC label counts:")
print(df["Label"].value_counts().head(20))


# ----------------------------- TRAIN FIXED FIREWALL -------------

print("\n[3] Recreating the fixed Task 5 firewall...")

X_firewall = df[FEATURES]
y_firewall = df["BinaryLabel"]

X_fw_train, X_fw_test, y_fw_train, y_fw_test = train_test_split(
    X_firewall,
    y_firewall,
    test_size=0.20,
    random_state=FIREWALL_SEED,
    stratify=y_firewall
)

firewall_model = RandomForestClassifier(
    n_estimators=100,
    random_state=FIREWALL_SEED,
    n_jobs=-1
)

firewall_model.fit(X_fw_train, y_fw_train)

print("Fixed firewall trained.")
print("Firewall training rows:", len(X_fw_train))
print("Firewall held-out rows:", len(X_fw_test))


# ----------------------------- LOAD 5,000 QUERY DATA ------------

print("\n[4] Loading the original 5,000-query dataset...")

if not os.path.exists(BASE_DATA_FILE):
    raise FileNotFoundError(
        f"Could not find '{BASE_DATA_FILE}'. "
        "Place it in the same folder as this script."
    )

clone_df = pd.read_csv(BASE_DATA_FILE)
clone_required = FEATURES + ["Firewall_Response"]

missing = [c for c in clone_required if c not in clone_df.columns]
if missing:
    raise ValueError(f"Missing columns in query file: {missing}")

if len(clone_df) != 5000:
    raise ValueError(
        f"Expected exactly 5,000 rows, found {len(clone_df)}."
    )

for col in FEATURES + ["Firewall_Response"]:
    clone_df[col] = pd.to_numeric(clone_df[col], errors="coerce")

clone_df = clone_df.replace(
    [np.inf, -np.inf], np.nan
).dropna(subset=clone_required).copy()

if len(clone_df) != 5000:
    raise ValueError(
        "The query file has invalid or missing values. "
        "It must contain 5,000 clean rows."
    )

clone_df["Firewall_Response"] = clone_df["Firewall_Response"].astype(int)

if not set(clone_df["Firewall_Response"].unique()).issubset({0, 1}):
    raise ValueError("Firewall_Response must contain only 0 and 1.")

X_clone = clone_df[FEATURES].values.astype(np.float32)
y_clone = clone_df["Firewall_Response"].values.astype(np.float32)

print("Loaded query rows:", len(X_clone))
print("Query response counts:")
print(clone_df["Firewall_Response"].value_counts().sort_index())


# ----------------------------- AVOID SOURCE-ROW OVERLAP ---------

print("\n[5] Separating the new test pool from the original query rows...")

# Task 2 selected 5,000 rows from X_test using sample(random_state=42),
# then slightly perturbed their feature values before saving them.
# The source indices were not saved. We reconstruct those indices from
# the same deterministic split and sampling procedure, then exclude them.
#
# This assumes the CSV order and preprocessing match the original
# Task 2 / Task 5 pipeline.

if len(X_fw_test) < 5000:
    raise ValueError("Firewall test partition has fewer than 5,000 rows.")

original_query_source_indices = X_fw_test.sample(
    n=5000,
    random_state=42
).index

available_test_rows = X_fw_test.drop(
    index=original_query_source_indices
).copy()

if len(available_test_rows) < TEST_CANDIDATE_SIZE:
    raise ValueError(
        "Not enough rows remain for the new imbalance-test candidate pool."
    )

print("Original query source rows excluded:", len(original_query_source_indices))
print("Rows remaining for new test candidates:", len(available_test_rows))


# ----------------------------- PERTURB NEW TEST CANDIDATES -------

def perturb_flows(input_df, seed):
    """Apply the same small feature perturbation used in Task 2."""
    output = input_df.copy()
    rng = np.random.default_rng(seed)

    for feature in FEATURES:
        if feature == "Destination Port":
            noise = rng.integers(-2, 3, size=len(output))
            output[feature] = (
                output[feature].to_numpy() + noise
            ).clip(1, 65535)
        else:
            noise = rng.normal(
                loc=0,
                scale=0.05,
                size=len(output)
            )
            output[feature] = np.clip(
                output[feature].to_numpy() * (1 + noise),
                0,
                None
            )

    return output


print("\n[6] Building a fresh candidate pool...")

candidate_indices = np.random.default_rng(20261209).choice(
    len(available_test_rows),
    size=TEST_CANDIDATE_SIZE,
    replace=False
)

test_candidates = available_test_rows.iloc[
    candidate_indices
][FEATURES].copy()

test_candidates = perturb_flows(
    test_candidates,
    seed=20261209
).reset_index(drop=True)

# The fixed firewall decides the reference label for every candidate.
candidate_firewall_labels = firewall_model.predict(
    test_candidates
).astype(int)

candidate_counts = pd.Series(candidate_firewall_labels).value_counts()

print("Firewall responses in candidate pool:")
print(candidate_counts.sort_index())


# ----------------------------- BUILD EXACT 98:2 TEST SET ---------

print("\n[7] Selecting the exact 98:2 evaluation set...")

n_benign = int(TEST_POOL_SIZE * BENIGN_RATIO)
n_malicious = TEST_POOL_SIZE - n_benign

if n_benign + n_malicious != TEST_POOL_SIZE:
    raise ValueError("Requested class counts do not sum to test pool size.")

benign_positions = np.flatnonzero(candidate_firewall_labels == 0)
malicious_positions = np.flatnonzero(candidate_firewall_labels == 1)

if len(benign_positions) < n_benign:
    raise ValueError(
        f"Not enough firewall-Benign candidates: need {n_benign}, "
        f"found {len(benign_positions)}. Increase TEST_CANDIDATE_SIZE."
    )

if len(malicious_positions) < n_malicious:
    raise ValueError(
        f"Not enough firewall-Malicious candidates: need {n_malicious}, "
        f"found {len(malicious_positions)}. Increase TEST_CANDIDATE_SIZE."
    )

rng_test = np.random.default_rng(20261210)

chosen_benign = rng_test.choice(
    benign_positions,
    size=n_benign,
    replace=False
)
chosen_malicious = rng_test.choice(
    malicious_positions,
    size=n_malicious,
    replace=False
)

chosen_positions = np.concatenate([
    chosen_benign,
    chosen_malicious
])
rng_test.shuffle(chosen_positions)

X_imbalance_test_df = test_candidates.iloc[
    chosen_positions
][FEATURES].reset_index(drop=True)

# These are the fixed firewall's outputs and are the reference labels
# for measuring clone-to-firewall agreement.
y_imbalance_reference = candidate_firewall_labels[
    chosen_positions
].astype(int)

actual_test_counts = pd.Series(
    y_imbalance_reference
).value_counts().sort_index()

print("Final test pool size:", len(X_imbalance_test_df))
print("Firewall reference counts (0=Benign, 1=Malicious):")
print(actual_test_counts)

final_benign_count = int(np.sum(y_imbalance_reference == 0))
final_malicious_count = int(np.sum(y_imbalance_reference == 1))

if final_benign_count != n_benign:
    raise RuntimeError("Final Benign count is not the requested count.")
if final_malicious_count != n_malicious:
    raise RuntimeError("Final Malicious count is not the requested count.")

test_pool_to_save = X_imbalance_test_df.copy()
test_pool_to_save["Firewall_Response"] = y_imbalance_reference

test_pool_file = os.path.join(
    OUTPUT_FOLDER,
    "task6A_98_2_test_pool.csv"
)
test_pool_to_save.to_csv(test_pool_file, index=False)

print("Saved fixed 98:2 test pool:", test_pool_file)


# ----------------------------- TASK 5 CLONE ARCHITECTURE ---------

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


def train_clone(X_data, y_data, seed):
    set_seed(seed)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_data)

    X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
    y_tensor = torch.tensor(
        y_data,
        dtype=torch.float32
    ).view(-1, 1)

    dataset = TensorDataset(X_tensor, y_tensor)

    generator = torch.Generator()
    generator.manual_seed(seed)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator
    )

    model = CloneMLP()
    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    for _ in range(EPOCHS):
        model.train()

        for batch_X, batch_y in loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

    return model, scaler


def clone_predict(model, scaler, X_values):
    model.eval()

    X_scaled = scaler.transform(X_values)
    X_tensor = torch.tensor(X_scaled, dtype=torch.float32)

    with torch.no_grad():
        logits = model(X_tensor)
        probabilities = torch.sigmoid(logits).numpy().flatten()

    return (probabilities >= 0.5).astype(int), probabilities


def calculate_entropy(probabilities):
    epsilon = 1e-12
    p = np.clip(probabilities, epsilon, 1 - epsilon)

    return (
        -p * np.log2(p)
        -(1 - p) * np.log2(1 - p)
    )


# ----------------------------- STATISTICS ------------------------

def confidence_interval(values):
    values = np.asarray(values, dtype=float)
    n = len(values)
    mean_value = float(np.mean(values))

    if n < 2:
        return mean_value, np.nan, np.nan, np.nan

    sd_value = float(np.std(values, ddof=1))
    margin = t.ppf(0.975, df=n - 1) * sd_value / np.sqrt(n)

    return (
        mean_value,
        sd_value,
        mean_value - margin,
        mean_value + margin
    )


def metric_summary(metric_name, baseline_values, entropy_values):
    baseline_values = np.asarray(baseline_values, dtype=float)
    entropy_values = np.asarray(entropy_values, dtype=float)

    differences = entropy_values - baseline_values

    b_mean, b_sd, b_low, b_high = confidence_interval(baseline_values)
    e_mean, e_sd, e_low, e_high = confidence_interval(entropy_values)
    d_mean, d_sd, d_low, d_high = confidence_interval(differences)

    if len(differences) >= 2:
        t_stat, p_value = ttest_rel(
            entropy_values,
            baseline_values
        )
    else:
        t_stat, p_value = np.nan, np.nan

    return {
        "Metric": metric_name,
        "Baseline_Mean": b_mean,
        "Baseline_SD": b_sd,
        "Baseline_CI_Lower": b_low,
        "Baseline_CI_Upper": b_high,
        "Entropy_Mean": e_mean,
        "Entropy_SD": e_sd,
        "Entropy_CI_Lower": e_low,
        "Entropy_CI_Upper": e_high,
        "Mean_Improvement_pp": d_mean,
        "Improvement_SD": d_sd,
        "Improvement_CI_Lower_pp": d_low,
        "Improvement_CI_Upper_pp": d_high,
        "Paired_t_statistic": t_stat,
        "Paired_p_value": p_value
    }


# ----------------------------- RUN 20 SEEDS -----------------------

print("\n[8] Starting the 20-seed Baseline vs Entropy comparison...")

candidate_pool = X_fw_train[FEATURES].copy()

if len(candidate_pool) < POOL_SIZE:
    raise ValueError("Firewall training data is too small for the entropy pool.")

per_seed_results = []

for run_number, seed in enumerate(SEEDS, start=1):
    print("\n" + "-" * 70)
    print(f"RUN {run_number}/{len(SEEDS)} — SEED {seed}")
    print("-" * 70)

    set_seed(seed)

    # Same 80:20 split used by Task 5.
    X_train, X_internal_test, y_train, y_internal_test = train_test_split(
        X_clone,
        y_clone,
        test_size=0.20,
        random_state=seed,
        stratify=y_clone
    )

    # Baseline clone: original 4,000 training query rows.
    print("Training Baseline clone...")
    baseline_model, baseline_scaler = train_clone(
        X_train,
        y_train,
        seed
    )

    baseline_predictions, _ = clone_predict(
        baseline_model,
        baseline_scaler,
        X_imbalance_test_df.values
    )

    baseline_precision = precision_score(
        y_imbalance_reference,
        baseline_predictions,
        pos_label=1,
        zero_division=0
    )
    baseline_recall = recall_score(
        y_imbalance_reference,
        baseline_predictions,
        pos_label=1,
        zero_division=0
    )
    baseline_f1 = f1_score(
        y_imbalance_reference,
        baseline_predictions,
        pos_label=1,
        zero_division=0
    )
    baseline_accuracy = accuracy_score(
        y_imbalance_reference,
        baseline_predictions
    )

    # Entropy clone: select 1,000 uncertain rows from 20,000 candidates.
    pool_indices = np.random.default_rng(seed).choice(
        len(candidate_pool),
        size=POOL_SIZE,
        replace=False
    )

    X_pool = candidate_pool.iloc[
        pool_indices
    ].copy().reset_index(drop=True)

    _, probabilities = clone_predict(
        baseline_model,
        baseline_scaler,
        X_pool.values
    )

    entropy_values = calculate_entropy(probabilities)

    pool_with_entropy = X_pool.copy()
    pool_with_entropy["Entropy"] = entropy_values

    selected = pool_with_entropy.nlargest(
        QUERY_SIZE,
        "Entropy"
    ).copy()

    X_new = selected[FEATURES].values.astype(np.float32)

    # Obtain labels from the same fixed firewall.
    y_new = firewall_model.predict(
        selected[FEATURES]
    ).astype(np.float32)

    X_augmented = np.vstack([
        X_train,
        X_new
    ])
    y_augmented = np.concatenate([
        y_train,
        y_new
    ])

    print("Baseline clone training rows:", len(X_train))
    print("New entropy-labelled rows:", len(X_new))
    print("Entropy clone training rows:", len(X_augmented))

    improved_model, improved_scaler = train_clone(
        X_augmented,
        y_augmented,
        seed
    )

    entropy_predictions, _ = clone_predict(
        improved_model,
        improved_scaler,
        X_imbalance_test_df.values
    )

    entropy_precision = precision_score(
        y_imbalance_reference,
        entropy_predictions,
        pos_label=1,
        zero_division=0
    )
    entropy_recall = recall_score(
        y_imbalance_reference,
        entropy_predictions,
        pos_label=1,
        zero_division=0
    )
    entropy_f1 = f1_score(
        y_imbalance_reference,
        entropy_predictions,
        pos_label=1,
        zero_division=0
    )
    entropy_accuracy = accuracy_score(
        y_imbalance_reference,
        entropy_predictions
    )

    per_seed_results.append({
        "Seed": seed,
        "Baseline_Malicious_Precision": baseline_precision * 100,
        "Baseline_Malicious_Recall": baseline_recall * 100,
        "Baseline_Malicious_F1": baseline_f1 * 100,
        "Baseline_Overall_Fidelity": baseline_accuracy * 100,
        "Entropy_Malicious_Precision": entropy_precision * 100,
        "Entropy_Malicious_Recall": entropy_recall * 100,
        "Entropy_Malicious_F1": entropy_f1 * 100,
        "Entropy_Overall_Fidelity": entropy_accuracy * 100,
        "Precision_Improvement_pp": (entropy_precision - baseline_precision) * 100,
        "Recall_Improvement_pp": (entropy_recall - baseline_recall) * 100,
        "F1_Improvement_pp": (entropy_f1 - baseline_f1) * 100,
        "Overall_Fidelity_Improvement_pp": (entropy_accuracy - baseline_accuracy) * 100
    })

    print(
        f"Baseline malicious precision / recall / F1: "
        f"{baseline_precision * 100:.2f}% / "
        f"{baseline_recall * 100:.2f}% / "
        f"{baseline_f1 * 100:.2f}%"
    )
    print(
        f"Entropy malicious precision / recall / F1: "
        f"{entropy_precision * 100:.2f}% / "
        f"{entropy_recall * 100:.2f}% / "
        f"{entropy_f1 * 100:.2f}%"
    )


# ----------------------------- SAVE RESULTS -----------------------

results_df = pd.DataFrame(per_seed_results)

per_seed_file = os.path.join(
    OUTPUT_FOLDER,
    "task6A_98_2_per_seed_results.csv"
)
results_df.to_csv(per_seed_file, index=False)

summary_rows = []

metric_pairs = [
    (
        "Malicious Precision (%)",
        "Baseline_Malicious_Precision",
        "Entropy_Malicious_Precision"
    ),
    (
        "Malicious Recall-Fidelity (%)",
        "Baseline_Malicious_Recall",
        "Entropy_Malicious_Recall"
    ),
    (
        "Malicious F1 (%)",
        "Baseline_Malicious_F1",
        "Entropy_Malicious_F1"
    ),
    (
        "Overall Fidelity (%)",
        "Baseline_Overall_Fidelity",
        "Entropy_Overall_Fidelity"
    )
]

for metric_name, baseline_col, entropy_col in metric_pairs:
    summary_rows.append(
        metric_summary(
            metric_name,
            results_df[baseline_col].values,
            results_df[entropy_col].values
        )
    )

summary_df = pd.DataFrame(summary_rows)

summary_file = os.path.join(
    OUTPUT_FOLDER,
    "task6A_98_2_statistical_summary.csv"
)
summary_df.to_csv(summary_file, index=False)


# ----------------------------- FINAL REPORT -----------------------

print("\n" + "=" * 70)
print("TASK 6A — FINAL SUMMARY")
print("=" * 70)

print("\nFixed evaluation distribution:")
print(f"Benign:    {n_benign} ({BENIGN_RATIO * 100:.1f}%)")
print(f"Malicious: {n_malicious} ({MALICIOUS_RATIO * 100:.1f}%)")

print("\nMean results across 20 seeds:")
for _, row in summary_df.iterrows():
    print(f"\n{row['Metric']}")
    print(f"  Baseline mean: {row['Baseline_Mean']:.3f}%")
    print(f"  Entropy mean:  {row['Entropy_Mean']:.3f}%")
    print(f"  Improvement:   {row['Mean_Improvement_pp']:+.3f} percentage points")
    print(
        "  95% CI for improvement: "
        f"[{row['Improvement_CI_Lower_pp']:+.3f}, "
        f"{row['Improvement_CI_Upper_pp']:+.3f}]"
    )
    print(f"  Paired t-test p-value: {row['Paired_p_value']:.6f}")

    if row["Paired_p_value"] < 0.05:
        print("  Interpretation: statistically significant at alpha = 0.05.")
    else:
        print("  Interpretation: not statistically significant at alpha = 0.05.")

print("\n" + "-" * 70)
print("IMPORTANT INTERPRETATION")
print("-" * 70)
print("""
The 98:2 distribution is defined using the FIXED FIREWALL'S outputs:
0 = firewall says Benign
1 = firewall says Malicious

Therefore, malicious precision, recall, and F1 measure how closely
each clone reproduces the firewall's malicious-class decisions under
an imbalanced test distribution. They are fidelity metrics, not
independent measurements of real-world malware-detection accuracy.

The test pool is separate from the 5,000 original query source rows.
The original 5,000 source indices are reconstructed using the same
random split and sample procedure because Task 2 did not save them.
This reconstruction assumes the CIC file order and preprocessing
match the original Task 2 / Task 5 pipeline.

A positive mean improvement is not automatically significant.
Use the paired 95% confidence interval and paired t-test p-value
when interpreting the results.
""")

print("\nFiles saved in:", OUTPUT_FOLDER)
print("1. task6A_98_2_test_pool.csv")
print("2. task6A_98_2_per_seed_results.csv")
print("3. task6A_98_2_statistical_summary.csv")

print("\nTASK 6A COMPLETE.")
print("Do not begin Task 6B until these results have been checked.")
