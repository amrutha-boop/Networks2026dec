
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
from scipy.stats import t, ttest_rel


# ================================================================
# 1. SETTINGS
# ================================================================

BASE_DATA_FILE = "attacker_scouted_data.csv"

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

OUTPUT_FOLDER = "task5_20seed_outputs"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# ================================================================
# 2. FEATURES
# ================================================================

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
# 3. REPRODUCIBILITY
# ================================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ================================================================
# 4. LOAD CIC-IDS2017
# ================================================================

print("\n============================================================")
print("       TASK 5: ENTROPY-BASED ACTIVE LEARNING")
print("                 20-SEED EVALUATION")
print("============================================================")

print("\n[1] Loading CIC-IDS2017 dataset...")

files = sorted(glob.glob("MachineLearningCSV/*.csv"))

if not files:
    raise FileNotFoundError(
        "No CSV files found in MachineLearningCSV/"
    )

columns_needed = features + ["Label"]

dataframes = []

for file in files:
    print("Loading:", file)

    temp = pd.read_csv(
        file,
        usecols=lambda col: col.strip() in columns_needed
    )

    temp.columns = temp.columns.str.strip()
    dataframes.append(temp)

df = pd.concat(dataframes, ignore_index=True)

print("Total rows loaded:", len(df))


# ================================================================
# 5. CLEAN DATA
# ================================================================

print("\n[2] Cleaning CIC data...")

for column in features:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

df = df.dropna(
    subset=features + ["Label"]
).copy()

df["Label"] = df["Label"].astype(str).str.strip()

# BENIGN = 0
# Every non-BENIGN traffic label = 1
df["BinaryLabel"] = (
    df["Label"].str.upper() != "BENIGN"
).astype(int)

print("Rows after cleaning:", len(df))
print("Firewall label distribution:")
print(df["BinaryLabel"].value_counts())


# ================================================================
# 6. TRAIN ONE FIXED BLACK-BOX FIREWALL
# ================================================================

print("\n[3] Training the fixed Network Defender firewall...")

X_firewall = df[features]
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

firewall_model.fit(
    X_fw_train,
    y_fw_train
)

print("Fixed firewall trained successfully.")


# ================================================================
# 7. LOAD PREVIOUS 5,000-QUERY DATASET
# ================================================================

print("\n[4] Loading previous 5,000-query dataset...")

if not os.path.exists(BASE_DATA_FILE):
    raise FileNotFoundError(
        f"Could not find {BASE_DATA_FILE}. "
        "Place it in the same folder as this script."
    )

clone_df = pd.read_csv(BASE_DATA_FILE)

required_columns = features + ["Firewall_Response"]

for column in required_columns:
    if column not in clone_df.columns:
        raise ValueError(
            f"Missing required column: {column}"
        )

if len(clone_df) != 5000:
    raise ValueError(
        f"Expected 5,000 rows in {BASE_DATA_FILE}, "
        f"but found {len(clone_df)}."
    )

for column in features:
    clone_df[column] = pd.to_numeric(
        clone_df[column],
        errors="coerce"
    )

clone_df["Firewall_Response"] = pd.to_numeric(
    clone_df["Firewall_Response"],
    errors="coerce"
)

clone_df = clone_df.replace(
    [np.inf, -np.inf],
    np.nan
).dropna(
    subset=required_columns
).copy()

if len(clone_df) != 5000:
    raise ValueError(
        "The 5,000-query file contains missing or invalid values. "
        "Clean and verify it before running this experiment."
    )

X_clone = clone_df[features].values.astype(np.float32)
y_clone = clone_df["Firewall_Response"].values.astype(np.float32)

if not set(np.unique(y_clone)).issubset({0.0, 1.0}):
    raise ValueError(
        "Firewall_Response must contain only 0 and 1."
    )

print("Previous query samples:", len(X_clone))


# ================================================================
# 8. CREATE THE UNLABELED CANDIDATE POOL
# ================================================================

print("\n[5] Preparing the 20,000-row candidate pool...")

# Only features are retained.
# True CIC labels are not passed to the clone.

candidate_pool = X_fw_train[features].copy()

if len(candidate_pool) < POOL_SIZE:
    raise ValueError(
        "Not enough rows to create the 20,000-row pool."
    )

print("Candidate pool source rows:", len(candidate_pool))


# ================================================================
# 9. CLONE MODEL
# Architecture: 8 -> 32 -> 16 -> 1
# ================================================================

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


# ================================================================
# 10. TRAINING FUNCTION
# ================================================================

def train_clone(X_data, y_data, seed):

    set_seed(seed)

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X_data)

    X_tensor = torch.tensor(
        X_scaled,
        dtype=torch.float32
    )

    y_tensor = torch.tensor(
        y_data,
        dtype=torch.float32
    ).view(-1, 1)

    dataset = TensorDataset(
        X_tensor,
        y_tensor
    )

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

    for epoch in range(EPOCHS):

        model.train()

        for batch_X, batch_y in loader:

            optimizer.zero_grad()

            outputs = model(batch_X)

            loss = criterion(
                outputs,
                batch_y
            )

            loss.backward()
            optimizer.step()

    return model, scaler


# ================================================================
# 11. FIDELITY EVALUATION
# ================================================================

def calculate_fidelity(
    model,
    scaler,
    X_test,
    y_test
):

    model.eval()

    X_scaled = scaler.transform(X_test)

    X_tensor = torch.tensor(
        X_scaled,
        dtype=torch.float32
    )

    with torch.no_grad():

        logits = model(X_tensor)

        probabilities = torch.sigmoid(logits)

    predictions = (
        probabilities.numpy().flatten() >= 0.5
    ).astype(int)

    return np.mean(predictions == y_test)


# ================================================================
# 12. ENTROPY CALCULATION
# ================================================================

def calculate_entropy(probabilities):

    epsilon = 1e-12

    p = np.clip(
        probabilities,
        epsilon,
        1 - epsilon
    )

    entropy = (
        -p * np.log2(p)
        -(1 - p) * np.log2(1 - p)
    )

    return entropy


# ================================================================
# 13. RUN THE EXPERIMENT FOR ALL 20 SEEDS
# ================================================================

results = []
all_queried_samples = []

print("\n============================================================")
print("              STARTING 20-SEED EXPERIMENT")
print("============================================================")

for run_number, seed in enumerate(SEEDS, start=1):

    print("\n")
    print("------------------------------------------------------------")
    print(f"RUN {run_number}/{len(SEEDS)} | SEED = {seed}")
    print("------------------------------------------------------------")

    set_seed(seed)

    # ------------------------------------------------------------
    # A. Split the original 5,000-query dataset
    # ------------------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X_clone,
        y_clone,
        test_size=0.20,
        random_state=seed,
        stratify=y_clone
    )

    print("Baseline training rows:", len(X_train))
    print("Untouched test rows:", len(X_test))

    # ------------------------------------------------------------
    # B. Train baseline clone using 5,000-query data
    # ------------------------------------------------------------

    print("\nTraining baseline clone...")

    baseline_model, baseline_scaler = train_clone(
        X_train,
        y_train,
        seed
    )

    baseline_fidelity = calculate_fidelity(
        baseline_model,
        baseline_scaler,
        X_test,
        y_test
    )

    print(
        f"Baseline fidelity: "
        f"{baseline_fidelity * 100:.2f}%"
    )

    # ------------------------------------------------------------
    # C. Select 20,000 unlabeled samples
    # ------------------------------------------------------------

    pool_indices = np.random.default_rng(seed).choice(
        len(candidate_pool),
        size=POOL_SIZE,
        replace=False
    )

    X_pool = candidate_pool.iloc[
        pool_indices
    ].copy().reset_index(drop=True)

    # ------------------------------------------------------------
    # D. Clone predicts probabilities
    # ------------------------------------------------------------

    baseline_model.eval()

    X_pool_scaled = baseline_scaler.transform(X_pool)

    X_pool_tensor = torch.tensor(
        X_pool_scaled,
        dtype=torch.float32
    )

    with torch.no_grad():

        logits = baseline_model(X_pool_tensor)

        probabilities = torch.sigmoid(
            logits
        ).numpy().flatten()

    # ------------------------------------------------------------
    # E. Calculate Shannon entropy
    # ------------------------------------------------------------

    entropy = calculate_entropy(probabilities)

    pool_df = X_pool.copy()

    pool_df["Clone_Probability"] = probabilities
    pool_df["Entropy"] = entropy

    # ------------------------------------------------------------
    # F. Select the 1,000 highest-entropy samples
    # ------------------------------------------------------------

    high_entropy_df = pool_df.nlargest(
        QUERY_SIZE,
        "Entropy"
    ).copy()

    print("\nEntropy selection completed.")

    print(
        "Average selected entropy:",
        round(high_entropy_df["Entropy"].mean(), 6)
    )

    print(
        "Lowest entropy among selected:",
        round(high_entropy_df["Entropy"].min(), 6)
    )

    # ------------------------------------------------------------
    # G. Query the fixed firewall for labels
    # ------------------------------------------------------------

    print("\nQuerying the fixed firewall...")

    X_new_df = high_entropy_df[features]

    firewall_labels = firewall_model.predict(
        X_new_df
    ).astype(int)

    high_entropy_df["Firewall_Response"] = firewall_labels

    print("Firewall queries completed:", len(firewall_labels))

    # Save this seed's selected and labelled samples
    query_file = os.path.join(
        OUTPUT_FOLDER,
        f"entropy_queries_seed_{seed}.csv"
    )

    high_entropy_df.to_csv(
        query_file,
        index=False
    )

    saved_queries = high_entropy_df.copy()
    saved_queries["Seed"] = seed

    all_queried_samples.append(saved_queries)

    # ------------------------------------------------------------
    # H. Add 1,000 new samples to original training data
    # ------------------------------------------------------------

    X_new = high_entropy_df[
        features
    ].values.astype(np.float32)

    y_new = high_entropy_df[
        "Firewall_Response"
    ].values.astype(np.float32)

    X_augmented = np.vstack([
        X_train,
        X_new
    ])

    y_augmented = np.concatenate([
        y_train,
        y_new
    ])

    print("\nOriginal training rows:", len(X_train))
    print("New entropy-selected rows:", len(X_new))
    print("Augmented training rows:", len(X_augmented))

    # ------------------------------------------------------------
    # I. Retrain clone using the augmented dataset
    # ------------------------------------------------------------

    print("\nRetraining clone with entropy-selected data...")

    improved_model, improved_scaler = train_clone(
        X_augmented,
        y_augmented,
        seed
    )


    # ------------------------------------------------------------
    # I2. SAVE THE EXACT ENTROPY-IMPROVED MODEL AND ITS SCALER
    # These are the artifacts loaded by Task 7. The scaler is
    # essential: the MLP was trained on StandardScaler-transformed data.
    # ------------------------------------------------------------

    checkpoint_path = os.path.join(
        OUTPUT_FOLDER,
        f"entropy_clone_seed_{seed}.pt"
    )
    scaler_path = checkpoint_path + ".scaler.npz"

    torch.save(improved_model.state_dict(), checkpoint_path)
    np.savez(
        scaler_path,
        mean_=improved_scaler.mean_,
        scale_=improved_scaler.scale_,
        var_=improved_scaler.var_,
        n_features_in_=np.array([improved_scaler.n_features_in_])
    )

    print("Saved entropy-improved model:", checkpoint_path)
    print("Saved matching StandardScaler:", scaler_path)

    # ------------------------------------------------------------
    # J. Evaluate improved clone on SAME test split
    # ------------------------------------------------------------


    improved_fidelity = calculate_fidelity(
        improved_model,
        improved_scaler,
        X_test,
        y_test
    )

    # ------------------------------------------------------------
    # K. Calculate improvement
    # ------------------------------------------------------------

    improvement = (
        improved_fidelity - baseline_fidelity
    ) * 100

    print("\nRESULT FOR THIS SEED")

    print(
        f"Baseline fidelity: "
        f"{baseline_fidelity * 100:.2f}%"
    )

    print(
        f"Entropy fidelity: "
        f"{improved_fidelity * 100:.2f}%"
    )

    print(
        f"Improvement: {improvement:+.2f} percentage points"
    )

    results.append({
        "Seed": seed,
        "Baseline_Fidelity": baseline_fidelity * 100,
        "Entropy_Fidelity": improved_fidelity * 100,
        "Improvement_pp": improvement,
        "Test_Samples": len(X_test),
        "Initial_Training_Samples": len(X_train),
        "Added_Entropy_Samples": len(X_new),
        "Checkpoint_File": f"entropy_clone_seed_{seed}.pt",
        "Scaler_File": f"entropy_clone_seed_{seed}.pt.scaler.npz"
    })


# ================================================================
# 14. CREATE RESULTS DATAFRAME
# ================================================================

results_df = pd.DataFrame(results)

results_file = os.path.join(
    OUTPUT_FOLDER,
    "task5_entropy_20seed_results.csv"
)

results_df.to_csv(
    results_file,
    index=False
)

queried_df = pd.concat(
    all_queried_samples,
    ignore_index=True
)

queried_file = os.path.join(
    OUTPUT_FOLDER,
    "task5_all_entropy_queried_samples.csv"
)

queried_df.to_csv(
    queried_file,
    index=False
)


# ================================================================
# 15. CONFIDENCE INTERVAL FUNCTION
# ================================================================

def calculate_statistics(values):

    values = np.asarray(values, dtype=float)

    n = len(values)

    mean_value = np.mean(values)
    std_value = np.std(values, ddof=1)

    standard_error = std_value / np.sqrt(n)

    critical_value = t.ppf(
        0.975,
        df=n - 1
    )

    margin = critical_value * standard_error

    lower = mean_value - margin
    upper = mean_value + margin

    return {
        "Mean": mean_value,
        "SD": std_value,
        "CI_Lower": lower,
        "CI_Upper": upper
    }


# ================================================================
# 16. CALCULATE BASELINE AND ENTROPY STATISTICS
# ================================================================

baseline_stats = calculate_statistics(
    results_df["Baseline_Fidelity"]
)

entropy_stats = calculate_statistics(
    results_df["Entropy_Fidelity"]
)

improvement_stats = calculate_statistics(
    results_df["Improvement_pp"]
)


# ================================================================
# 17. PAIRED T-TEST
# ================================================================

t_statistic, p_value = ttest_rel(
    results_df["Entropy_Fidelity"],
    results_df["Baseline_Fidelity"]
)

# Two-sided paired t-test.
# The test compares the two fidelity measurements
# from the SAME seed.


# ================================================================
# 18. PRINT FINAL STATISTICAL RESULTS
# ================================================================

print("\n")
print("============================================================")
print("             FINAL 20-SEED TASK 5 RESULTS")
print("============================================================")

print("\nINDIVIDUAL SEED RESULTS")

print(
    results_df.to_string(index=False)
)


print("\n\nBASELINE CLONE — 5,000 QUERIES")

print(
    f"Mean fidelity: "
    f"{baseline_stats['Mean']:.3f}%"
)

print(
    f"Standard deviation: "
    f"{baseline_stats['SD']:.3f}"
)

print(
    f"95% confidence interval: "
    f"[{baseline_stats['CI_Lower']:.3f}%, "
    f"{baseline_stats['CI_Upper']:.3f}%]"
)


print("\n\nENTROPY-IMPROVED CLONE — 6,000 QUERIES")

print(
    f"Mean fidelity: "
    f"{entropy_stats['Mean']:.3f}%"
)

print(
    f"Standard deviation: "
    f"{entropy_stats['SD']:.3f}"
)

print(
    f"95% confidence interval: "
    f"[{entropy_stats['CI_Lower']:.3f}%, "
    f"{entropy_stats['CI_Upper']:.3f}%]"
)


print("\n\nPAIRED IMPROVEMENT")

print(
    f"Mean improvement: "
    f"{improvement_stats['Mean']:+.3f} percentage points"
)

print(
    f"Standard deviation: "
    f"{improvement_stats['SD']:.3f}"
)

print(
    f"95% confidence interval: "
    f"[{improvement_stats['CI_Lower']:+.3f}, "
    f"{improvement_stats['CI_Upper']:+.3f}] percentage points"
)


print("\n\nPAIRED T-TEST")

print(f"T-statistic: {t_statistic:.6f}")
print(f"P-value: {p_value:.6f}")

if p_value < 0.05:
    print(
        "Result: Statistically significant difference "
        "at the 0.05 level."
    )
else:
    print(
        "Result: No statistically significant difference "
        "at the 0.05 level."
    )


# ================================================================
# 19. SAVE STATISTICAL SUMMARY
# ================================================================

summary_rows = [
    {
        "Measure": "Baseline fidelity",
        **baseline_stats
    },
    {
        "Measure": "Entropy fidelity",
        **entropy_stats
    },
    {
        "Measure": "Paired improvement (percentage points)",
        **improvement_stats
    }
]

summary_df = pd.DataFrame(summary_rows)

summary_file = os.path.join(
    OUTPUT_FOLDER,
    "task5_entropy_statistical_summary.csv"
)

summary_df.to_csv(
    summary_file,
    index=False
)


# ================================================================
# 20. COMPLETE NARRATIVE
# ================================================================

print("\n")
print("============================================================")
print("                  TASK 5 EXPERIMENT NARRATIVE")
print("============================================================")

print("""
OBJECTIVE
---------

This experiment evaluates whether uncertainty-based active
learning can improve the fidelity of a clone network defender.

The experiment uses Shannon entropy as the ONLY criterion
for selecting new samples.

No Jacobian magnitude, boundary distance, KL divergence,
or weighted importance score is used.


STEP 1 — INITIAL DATA

The experiment starts with the existing 5,000-query dataset.

For each seed, 80% is used to train the baseline clone.
The remaining 20% is held out for evaluation.


STEP 2 — BASELINE CLONE

A PyTorch MLP clone is trained using the original training data.

Its fidelity is measured by comparing its predictions with
the firewall responses in the held-out test set.


STEP 3 — UNLABELED POOL

A pool of 20,000 network-flow samples is created from the
CIC-IDS2017 firewall training data.

Only the eight network-flow features are provided to the clone.
The labels are not provided during sample selection.


STEP 4 — SHANNON ENTROPY

The baseline clone predicts a malicious probability p
for each sample.

Shannon entropy is calculated as:

H(p) = -p log2(p) - (1-p) log2(1-p)

Entropy measures prediction uncertainty.

A prediction near 0.5 has high entropy.
A prediction near 0 or 1 has low entropy.

The maximum binary entropy is 1.


STEP 5 — SELECT UNCERTAIN SAMPLES

The 20,000 samples are ranked by entropy.

The 1,000 samples with the highest entropy are selected.

These are the samples about which the clone is least certain.


STEP 6 — FIREWALL QUERIES

The selected 1,000 samples are sent to the fixed black-box
firewall to obtain their binary responses.

The firewall response is:

0 = BENIGN
1 = MALICIOUS


STEP 7 — AUGMENT TRAINING DATA

The 1,000 newly labelled samples are added to the original
clone training data.

The clone is retrained using the enlarged dataset.


STEP 8 — EVALUATION

The baseline and entropy-improved clones are evaluated on
the SAME held-out test split for each seed.

This creates a paired comparison.


STEP 9 — MULTI-SEED EVALUATION

The entire experiment is repeated for 20 different seeds.

This helps measure how consistent the results are across
different random splits, pool selections, and clone training
initializations.


STEP 10 — STATISTICAL ANALYSIS

The experiment reports:

- Mean baseline fidelity
- Baseline standard deviation
- Baseline 95% confidence interval
- Mean entropy-improved fidelity
- Entropy standard deviation
- Entropy 95% confidence interval
- Mean paired improvement
- Improvement standard deviation
- Improvement 95% confidence interval
- Paired t-test p-value


FINAL PURPOSE

The purpose is to determine whether selecting samples using
the clone's own prediction uncertainty improves its agreement
with the black-box firewall.

The statistical test evaluates whether the observed average
improvement is distinguishable from random variation.

A positive improvement alone does not establish statistical
significance. The confidence interval and p-value must also
be considered.
""")

print("\n============================================================")
print("                 EXPERIMENT COMPLETE")
print("============================================================")

print("\nFiles saved inside:", OUTPUT_FOLDER)

print("1. task5_entropy_20seed_results.csv")
print("2. task5_entropy_statistical_summary.csv")
print("3. task5_all_entropy_queried_samples.csv")
print("4. entropy_queries_seed_<seed>.csv for each seed")
