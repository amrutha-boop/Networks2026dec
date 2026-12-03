
# ================================================================
# TASK 5: ENTROPY-BASED ACTIVE LEARNING
# MULTI-SEED EXPERIMENT WITH 95% CONFIDENCE INTERVAL
#
# Seeds:
#   42, 123, 456, 789, 1000
#
# For each seed:
#   1. Train the Network Defender
#   2. Load previous 5,000-query dataset
#   3. Split into 80% training / 20% untouched test
#   4. Train baseline clone
#   5. Evaluate baseline fidelity
#   6. Create 20,000 unlabeled pool
#   7. Calculate clone probabilities
#   8. Calculate Shannon entropy
#   9. Select top 1,000 highest-entropy samples
#  10. Query firewall for labels
#  11. Add 1,000 samples to training data
#  12. Retrain clone
#  13. Evaluate improved fidelity on SAME untouched test set
#  14. Calculate improvement
#
# Final:
#   - Per-seed results
#   - Mean
#   - Standard deviation
#   - 95% confidence interval
# ================================================================

import pandas as pd
import numpy as np
import glob
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler


# ================================================================
# 1. SETTINGS
# ================================================================

SEEDS = [42, 123, 456, 789, 1000]

POOL_SIZE = 20000
QUERY_SIZE = 1000

BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 0.001

BASE_DATA_FILE = "attacker_scouted_data.csv"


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
# 3. LOAD CIC-IDS2017 DATASET ONCE
# ================================================================

print("\n")
print("============================================================")
print("       TASK 5: MULTI-SEED ENTROPY ACTIVE LEARNING")
print("============================================================")

print("\nLoading CIC-IDS2017 dataset...")

columns_needed = features + ["Label"]

files = glob.glob("MachineLearningCSV/*.csv")

if len(files) == 0:
    raise FileNotFoundError(
        "No CSV files found in MachineLearningCSV/"
    )

dataframes = []

for file in files:

    print("Loading:", file)

    data = pd.read_csv(
        file,
        usecols=lambda col:
            col.strip() in columns_needed
    )

    data.columns = data.columns.str.strip()

    dataframes.append(data)


df = pd.concat(
    dataframes,
    ignore_index=True
)

print("\nTotal rows loaded:", len(df))


# ================================================================
# 4. CLEAN DATA
# ================================================================

print("\nCleaning data...")

df = df.replace(
    [float("inf"), float("-inf")],
    float("nan")
)

df = df.dropna()

print("Rows after cleaning:", len(df))


# ================================================================
# 5. CREATE BINARY FIREWALL LABEL
#
# BENIGN = 0
# ATTACK = 1
# ================================================================

df["BinaryLabel"] = df["Label"].apply(
    lambda x: 0 if x == "BENIGN" else 1
)


# ================================================================
# 6. LOAD PREVIOUS 5,000-QUERY DATASET
# ================================================================

print("\nLoading previous 5,000-query dataset...")

try:

    clone_df = pd.read_csv(
        BASE_DATA_FILE
    )

except FileNotFoundError:

    raise FileNotFoundError(
        f"\nCould not find '{BASE_DATA_FILE}'.\n"
        "Make sure your previous 5,000-query CSV is named "
        "'attacker_scouted_data.csv' or change BASE_DATA_FILE."
    )


print(
    "Rows in previous dataset:",
    len(clone_df)
)


# ================================================================
# 7. CHECK DATASET
# ================================================================

required_columns = features + [
    "Firewall_Response"
]

for column in required_columns:

    if column not in clone_df.columns:

        raise ValueError(
            f"Missing required column: {column}"
        )


X_clone = clone_df[
    features
].values.astype(
    np.float32
)

y_clone = clone_df[
    "Firewall_Response"
].values.astype(
    np.float32
)


# ================================================================
# 8. CLONE MODEL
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
# 9. TRAINING FUNCTION
# ================================================================

def train_clone(
    X_data,
    y_data
):

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(
        X_data
    )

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

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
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

            outputs = model(
                batch_X
            )

            loss = criterion(
                outputs,
                batch_y
            )

            loss.backward()

            optimizer.step()

    return model, scaler


# ================================================================
# 10. FIDELITY FUNCTION
# ================================================================

def calculate_fidelity(
    model,
    scaler,
    X_test,
    y_test
):

    model.eval()

    X_scaled = scaler.transform(
        X_test
    )

    X_tensor = torch.tensor(
        X_scaled,
        dtype=torch.float32
    )

    with torch.no_grad():

        logits = model(
            X_tensor
        )

        probabilities = torch.sigmoid(
            logits
        )

    predictions = (
        probabilities
        .numpy()
        .flatten()
        >= 0.5
    ).astype(int)

    fidelity = np.mean(
        predictions == y_test
    )

    return fidelity


# ================================================================
# 11. RUN ONE COMPLETE EXPERIMENT
# ================================================================

def run_experiment(seed):

    print("\n")
    print("############################################################")
    print(f"                  RUNNING SEED {seed}")
    print("############################################################")

    # ------------------------------------------------------------
    # Set all random seeds
    # ------------------------------------------------------------

    np.random.seed(seed)
    torch.manual_seed(seed)

    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------
    # Train Network Defender
    # ------------------------------------------------------------

    print("\n[1] Training Network Defender...")

    X_firewall = df[features]

    y_firewall = df["BinaryLabel"]

    X_fw_train, X_fw_test, y_fw_train, y_fw_test = train_test_split(
        X_firewall,
        y_firewall,
        test_size=0.20,
        random_state=seed,
        stratify=y_firewall
    )

    firewall_model = RandomForestClassifier(
        n_estimators=100,
        random_state=seed,
        n_jobs=-1
    )

    firewall_model.fit(
        X_fw_train,
        y_fw_train
    )

    print("Network Defender trained.")

    # ------------------------------------------------------------
    # Firewall API
    # ------------------------------------------------------------

    def firewall_api(flow):

        prediction = firewall_model.predict(flow)[0]

        return int(prediction)

    # ------------------------------------------------------------
    # Split 5,000-query dataset
    # ------------------------------------------------------------

    print("\n[2] Splitting 5,000-query dataset...")

    X_train, X_test, y_train, y_test = train_test_split(

        X_clone,
        y_clone,

        test_size=0.20,

        random_state=seed,

        stratify=y_clone
    )

    print(
        "Training samples:",
        len(X_train)
    )

    print(
        "Untouched test samples:",
        len(X_test)
    )

    # ------------------------------------------------------------
    # Train baseline clone
    # ------------------------------------------------------------

    print("\n[3] Training baseline clone...")

    baseline_model, baseline_scaler = train_clone(
        X_train,
        y_train
    )

    # ------------------------------------------------------------
    # Baseline fidelity
    # ------------------------------------------------------------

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
    # Create 20,000 unlabeled pool
    # ------------------------------------------------------------

    print("\n[4] Creating 20,000-row unlabeled pool...")

    candidate_pool = X_fw_train.copy()

    if len(candidate_pool) < POOL_SIZE:

        raise ValueError(
            "Not enough rows to create 20,000-row pool."
        )

    pool_indices = rng.choice(

        len(candidate_pool),

        size=POOL_SIZE,

        replace=False
    )

    X_pool = candidate_pool.iloc[
        pool_indices
    ].copy()

    X_pool = X_pool.reset_index(
        drop=True
    )

    print(
        "Pool size:",
        len(X_pool)
    )

    # ------------------------------------------------------------
    # Clone predicts on pool
    # ------------------------------------------------------------

    print("\n[5] Clone predicting on pool...")

    baseline_model.eval()

    X_pool_scaled = baseline_scaler.transform(
        X_pool
    )

    X_pool_tensor = torch.tensor(
        X_pool_scaled,
        dtype=torch.float32
    )

    with torch.no_grad():

        logits = baseline_model(
            X_pool_tensor
        )

        probabilities = torch.sigmoid(
            logits
        ).numpy().flatten()

    # ------------------------------------------------------------
    # Shannon entropy
    # ------------------------------------------------------------

    print("\n[6] Calculating Shannon entropy...")

    epsilon = 1e-12

    p = np.clip(
        probabilities,
        epsilon,
        1 - epsilon
    )

    entropy = (
        -p * np.log2(p)
        -
        (1 - p) * np.log2(1 - p)
    )

    # ------------------------------------------------------------
    # Create pool dataframe
    # ------------------------------------------------------------

    pool_df = X_pool.copy()

    pool_df[
        "Clone_Probability"
    ] = probabilities

    pool_df[
        "Entropy"
    ] = entropy

    # ------------------------------------------------------------
    # Select highest entropy
    # ------------------------------------------------------------

    pool_df = pool_df.sort_values(
        by="Entropy",
        ascending=False
    )

    high_entropy_df = pool_df.head(
        QUERY_SIZE
    ).copy()

    print(
        "\nHighest entropy:",
        f"{high_entropy_df['Entropy'].max():.6f}"
    )

    print(
        "Lowest selected entropy:",
        f"{high_entropy_df['Entropy'].min():.6f}"
    )

    print(
        "Average selected entropy:",
        f"{high_entropy_df['Entropy'].mean():.6f}"
    )

    # ------------------------------------------------------------
    # Query firewall
    # ------------------------------------------------------------

    print("\n[7] Querying firewall for 1,000 samples...")

    firewall_labels = []

    for i, (_, row) in enumerate(
        high_entropy_df.iterrows()
    ):

        flow = pd.DataFrame(
            [
                [
                    row[feature]
                    for feature in features
                ]
            ],
            columns=features
        )

        response = firewall_api(
            flow
        )

        firewall_labels.append(
            response
        )

        if (i + 1) % 100 == 0:

            print(
                f"Queries completed: "
                f"{i + 1}/{QUERY_SIZE}"
            )

    high_entropy_df[
        "Firewall_Response"
    ] = firewall_labels

    # ------------------------------------------------------------
    # Save selected data for this seed
    # ------------------------------------------------------------

    high_entropy_df.to_csv(
        f"task5_entropy_seed_{seed}_1000.csv",
        index=False
    )

    # ------------------------------------------------------------
    # Add new samples
    # ------------------------------------------------------------

    print("\n[8] Adding entropy-selected samples...")

    X_new = high_entropy_df[
        features
    ].values.astype(
        np.float32
    )

    y_new = high_entropy_df[
        "Firewall_Response"
    ].values.astype(
        np.float32
    )

    X_augmented = np.vstack(
        [
            X_train,
            X_new
        ]
    )

    y_augmented = np.concatenate(
        [
            y_train,
            y_new
        ]
    )

    print(
        "Original training samples:",
        len(X_train)
    )

    print(
        "New samples:",
        len(X_new)
    )

    print(
        "New total:",
        len(X_augmented)
    )

    # ------------------------------------------------------------
    # Retrain clone
    # ------------------------------------------------------------

    print("\n[9] Retraining clone...")

    improved_model, improved_scaler = train_clone(

        X_augmented,
        y_augmented
    )

    # ------------------------------------------------------------
    # Improved fidelity
    # ------------------------------------------------------------

    improved_fidelity = calculate_fidelity(

        improved_model,
        improved_scaler,

        X_test,
        y_test
    )

    # ------------------------------------------------------------
    # Improvement
    # ------------------------------------------------------------

    fidelity_jump = (
        improved_fidelity
        -
        baseline_fidelity
    )

    # ------------------------------------------------------------
    # Print seed result
    # ------------------------------------------------------------

    print("\n")
    print("------------------------------------------------------------")
    print(f"RESULT FOR SEED {seed}")
    print("------------------------------------------------------------")

    print(
        f"Baseline fidelity: "
        f"{baseline_fidelity * 100:.2f}%"
    )

    print(
        f"After entropy queries: "
        f"{improved_fidelity * 100:.2f}%"
    )

    print(
        f"Improvement: "
        f"{fidelity_jump * 100:+.2f} percentage points"
    )

    print("------------------------------------------------------------")

    return {
        "Seed": seed,
        "Baseline_Fidelity": baseline_fidelity,
        "Entropy_Fidelity": improved_fidelity,
        "Improvement": fidelity_jump
    }


# ================================================================
# 12. RUN ALL FIVE SEEDS
# ================================================================

results = []

for seed in SEEDS:

    result = run_experiment(seed)

    results.append(result)


# ================================================================
# 13. RESULTS DATAFRAME
# ================================================================

results_df = pd.DataFrame(
    results
)


# Convert to percentage

results_df[
    "Baseline_Fidelity"
] *= 100

results_df[
    "Entropy_Fidelity"
] *= 100

results_df[
    "Improvement"
] *= 100


# ================================================================
# 14. CALCULATE MEANS
# ================================================================

baseline_mean = results_df[
    "Baseline_Fidelity"
].mean()

entropy_mean = results_df[
    "Entropy_Fidelity"
].mean()

improvement_mean = results_df[
    "Improvement"
].mean()


# ================================================================
# 15. STANDARD DEVIATION
# ================================================================

baseline_std = results_df[
    "Baseline_Fidelity"
].std(ddof=1)

entropy_std = results_df[
    "Entropy_Fidelity"
].std(ddof=1)

improvement_std = results_df[
    "Improvement"
].std(ddof=1)


# ================================================================
# 16. 95% CONFIDENCE INTERVAL
#
# Five seeds -> df = 4
#
# t(0.975, 4) = 2.776445
# ================================================================

T_CRITICAL = 2.776445

N = len(SEEDS)

baseline_margin = (
    T_CRITICAL
    *
    baseline_std
    /
    np.sqrt(N)
)

entropy_margin = (
    T_CRITICAL
    *
    entropy_std
    /
    np.sqrt(N)
)

improvement_margin = (
    T_CRITICAL
    *
    improvement_std
    /
    np.sqrt(N)
)


# Confidence interval boundaries

baseline_ci_low = (
    baseline_mean
    -
    baseline_margin
)

baseline_ci_high = (
    baseline_mean
    +
    baseline_margin
)

entropy_ci_low = (
    entropy_mean
    -
    entropy_margin
)

entropy_ci_high = (
    entropy_mean
    +
    entropy_margin
)

improvement_ci_low = (
    improvement_mean
    -
    improvement_margin
)

improvement_ci_high = (
    improvement_mean
    +
    improvement_margin
)


# ================================================================
# 17. SAVE RESULTS
# ================================================================

results_df.to_csv(
    "task5_entropy_multiseed_results.csv",
    index=False
)


# ================================================================
# 18. FINAL RESULTS
# ================================================================

print("\n\n")
print("============================================================")
print("             TASK 5 MULTI-SEED RESULTS")
print("============================================================")

print("\nPer-seed results:\n")

print(
    results_df.to_string(
        index=False,
        formatters={
            "Baseline_Fidelity": "{:.2f}%".format,
            "Entropy_Fidelity": "{:.2f}%".format,
            "Improvement": "{:+.2f} pp".format
        }
    )
)


print("\n")
print("============================================================")
print("                 SUMMARY STATISTICS")
print("============================================================")

print("\nBASELINE FIDELITY")

print(
    f"Mean: "
    f"{baseline_mean:.2f}%"
)

print(
    f"Standard deviation: "
    f"{baseline_std:.2f}"
)

print(
    f"95% CI: "
    f"[{baseline_ci_low:.2f}%, "
    f"{baseline_ci_high:.2f}%]"
)


print("\nENTROPY-BASED FIDELITY")

print(
    f"Mean: "
    f"{entropy_mean:.2f}%"
)

print(
    f"Standard deviation: "
    f"{entropy_std:.2f}"
)

print(
    f"95% CI: "
    f"[{entropy_ci_low:.2f}%, "
    f"{entropy_ci_high:.2f}%]"
)


print("\nFIDELITY IMPROVEMENT")

print(
    f"Mean improvement: "
    f"{improvement_mean:+.2f} percentage points"
)

print(
    f"Standard deviation: "
    f"{improvement_std:.2f}"
)

print(
    f"95% CI: "
    f"[{improvement_ci_low:+.2f}, "
    f"{improvement_ci_high:+.2f}] percentage points"
)


print("\n")
print("============================================================")
print("                    INTERPRETATION")
print("============================================================")

if improvement_mean > 0:

    print(
        f"\nAcross the five seeds, entropy-based active learning "
        f"improved fidelity by an average of "
        f"{improvement_mean:+.2f} percentage points."
    )

else:

    print(
        f"\nAcross the five seeds, entropy-based active learning "
        f"changed fidelity by an average of "
        f"{improvement_mean:+.2f} percentage points."
    )


print(
    "\nThe 95% confidence interval for the improvement is:"
)

print(
    f"{improvement_ci_low:+.2f} to "
    f"{improvement_ci_high:+.2f} percentage points."
)


if improvement_ci_low > 0:

    print(
        "\nThe entire 95% confidence interval is above zero, "
        "which indicates a consistent positive improvement "
        "across the five-seed experiment."
    )

elif improvement_ci_high < 0:

    print(
        "\nThe entire 95% confidence interval is below zero, "
        "which indicates a consistent decrease in fidelity."
    )

else:

    print(
        "\nThe 95% confidence interval crosses zero, "
        "so the five-seed experiment does not establish "
        "a statistically clear improvement."
    )


print("\n")
print("============================================================")
print("FILES CREATED")
print("============================================================")

print(
    "\nPer-seed selected samples:"
)

for seed in SEEDS:

    print(
        f"  task5_entropy_seed_{seed}_1000.csv"
    )

print(
    "\nFinal multi-seed results:"
)

print(
    "  task5_entropy_multiseed_results.csv"
)

print("\nExperiment complete.")
