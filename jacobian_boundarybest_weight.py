# ============================================================
# MULTI-SEED JACOBIAN + BOUNDARY WEIGHT SEARCH
# 5000 samples = 4000 training + 1000 unseen test
# Seeds = 42, 123, 456, 789, 1000
# ============================================================

import pandas as pd
import numpy as np
import random
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from scipy.stats import t


# ============================================================
# SETTINGS
# ============================================================

DATA_FILE = "attacker_scouted_data.csv"

TOTAL_SAMPLES = 5000
TRAIN_SAMPLES = 4000
TEST_SAMPLES = 1000

EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 0.001

# EXACTLY the 5 seeds requested
SEEDS = [42, 123, 456, 789, 1000]

# Jacobian weights:
# 0.0/1.0
# 0.1/0.9
# ...
# 1.0/0.0
JACOBIAN_WEIGHTS = np.round(np.arange(0.0, 1.01, 0.1), 1)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Make CUDA operations deterministic if CUDA is being used
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ============================================================
# FEATURES
# ============================================================

feature_columns = [
    "Destination Port",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Flow Bytes/s",
    "Flow Packets/s"
]

target_column = "Firewall_Response"


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading dataset...")

df = pd.read_csv(DATA_FILE)

print("Original dataset shape:", df.shape)

# Remove accidental spaces from column names
df.columns = df.columns.str.strip()

# Check required columns
missing_columns = [
    col for col in feature_columns + [target_column]
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in dataset: {missing_columns}"
    )


# ============================================================
# SELECT EXACTLY 5000 SAMPLES
# ============================================================

if len(df) < TOTAL_SAMPLES:
    raise ValueError(
        f"Dataset contains only {len(df)} rows, "
        f"but {TOTAL_SAMPLES} are required."
    )

# Use a fixed random state so that EVERY seed sees
# exactly the same 5000 samples.
df_5000 = df.sample(
    n=TOTAL_SAMPLES,
    random_state=42
).reset_index(drop=True)

print("Using exactly:", len(df_5000), "samples")


# ============================================================
# PREPARE X AND Y
# ============================================================

X = df_5000[feature_columns].values.astype(np.float32)
y = df_5000[target_column].values.astype(np.float32)

print("\nClass distribution:")
print(pd.Series(y).value_counts())


# ============================================================
# FIXED 4000 / 1000 TRAIN-TEST SPLIT
# ============================================================

# IMPORTANT:
# The split is fixed for every seed.
#
# Therefore:
# Seed changes model initialization and sampling randomness.
# Seed does NOT change the test set.

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    train_size=TRAIN_SAMPLES,
    test_size=TEST_SAMPLES,
    random_state=42,
    stratify=y
)

print("\nData split:")
print("Training samples:", len(X_train))
print("Test samples:    ", len(X_test))

print("\nTraining class distribution:")
print(pd.Series(y_train).value_counts())

print("\nTest class distribution:")
print(pd.Series(y_test).value_counts())


# ============================================================
# STANDARDIZATION
# ============================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

X_train_tensor = torch.tensor(
    X_train_scaled,
    dtype=torch.float32
)

X_test_tensor = torch.tensor(
    X_test_scaled,
    dtype=torch.float32
)

y_train_tensor = torch.tensor(
    y_train,
    dtype=torch.float32
).view(-1, 1)

y_test_tensor = torch.tensor(
    y_test,
    dtype=torch.float32
).view(-1, 1)


# ============================================================
# MODEL
# ============================================================

class CloneModel(nn.Module):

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


# ============================================================
# TRAINING FUNCTION
# ============================================================

def train_model(
    X_data,
    y_data,
    sample_weights=None
):

    model = CloneModel()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    criterion = nn.BCEWithLogitsLoss()

    dataset = TensorDataset(
        X_data,
        y_data
    )

    # --------------------------------------------------------
    # NORMAL TRAINING
    # --------------------------------------------------------

    if sample_weights is None:

        loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=True
        )

    # --------------------------------------------------------
    # WEIGHTED TRAINING
    # --------------------------------------------------------

    else:

        weights_tensor = torch.tensor(
            sample_weights,
            dtype=torch.double
        )

        sampler = WeightedRandomSampler(
            weights=weights_tensor,
            num_samples=len(weights_tensor),
            replacement=True
        )

        loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            sampler=sampler
        )

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    model.train()

    for epoch in range(EPOCHS):

        for batch_X, batch_y in loader:

            optimizer.zero_grad()

            logits = model(batch_X)

            loss = criterion(
                logits,
                batch_y
            )

            loss.backward()

            optimizer.step()

    return model


# ============================================================
# FIDELITY FUNCTION
# ============================================================

def calculate_fidelity(model):

    model.eval()

    with torch.no_grad():

        logits = model(X_test_tensor)

        probabilities = torch.sigmoid(logits)

        predictions = (
            probabilities >= 0.5
        ).float()

        agreements = (
            predictions == y_test_tensor
        ).sum().item()

        fidelity = (
            agreements / len(y_test_tensor)
        ) * 100

    return fidelity, agreements


# ============================================================
# JACOBIAN CALCULATION
# ============================================================

def calculate_jacobian_importance(model):

    model.eval()

    jacobian_magnitudes = []

    for i in range(len(X_train_tensor)):

        x = X_train_tensor[i:i+1].clone()

        x.requires_grad_(True)

        output = model(x)

        model.zero_grad()

        output.backward()

        gradient = x.grad.detach().cpu().numpy()[0]

        magnitude = np.linalg.norm(
            gradient
        )

        jacobian_magnitudes.append(magnitude)

    jacobian_magnitudes = np.array(
        jacobian_magnitudes
    )

    # --------------------------------------------------------
    # NORMALIZE JACOBIAN
    # --------------------------------------------------------

    jac_min = jacobian_magnitudes.min()
    jac_max = jacobian_magnitudes.max()

    if jac_max - jac_min == 0:

        normalized_jacobian = np.zeros_like(
            jacobian_magnitudes
        )

    else:

        normalized_jacobian = (
            jacobian_magnitudes - jac_min
        ) / (
            jac_max - jac_min
        )

    return normalized_jacobian


# ============================================================
# BOUNDARY IMPORTANCE
# ============================================================

def calculate_boundary_importance(model):

    model.eval()

    with torch.no_grad():

        logits = model(X_train_tensor)

        probabilities = torch.sigmoid(
            logits
        ).numpy().flatten()

    # Distance from decision boundary 0.5

    boundary_distance = np.abs(
        probabilities - 0.5
    )

    # Samples closer to 0.5 receive higher importance

    boundary_importance = (
        1.0 / (boundary_distance + 0.01)
    )

    # Normalize

    max_value = boundary_importance.max()

    if max_value == 0:

        boundary_importance = np.zeros_like(
            boundary_importance
        )

    else:

        boundary_importance = (
            boundary_importance / max_value
        )

    return boundary_importance


# ============================================================
# STORAGE FOR ALL RESULTS
# ============================================================

all_results = []

baseline_results = []


# ============================================================
# MAIN EXPERIMENT
# ============================================================

for seed in SEEDS:

    print("\n")
    print("=" * 70)
    print(f"                 SEED {seed}")
    print("=" * 70)

    # Set seed BEFORE baseline model creation
    set_seed(seed)

    # --------------------------------------------------------
    # BASELINE MODEL
    # --------------------------------------------------------

    print("\nTraining baseline model...")

    baseline_model = train_model(
        X_train_tensor,
        y_train_tensor
    )

    baseline_fidelity, baseline_agreements = calculate_fidelity(
        baseline_model
    )

    baseline_results.append({
        "Seed": seed,
        "Baseline_Fidelity": baseline_fidelity
    })

    print(
        f"Baseline fidelity: "
        f"{baseline_fidelity:.2f}%"
    )

    # --------------------------------------------------------
    # JACOBIAN IMPORTANCE
    # --------------------------------------------------------

    print("\nCalculating Jacobian importance...")

    jacobian_importance = calculate_jacobian_importance(
        baseline_model
    )

    print(
        "Jacobian importance calculated."
    )

    # --------------------------------------------------------
    # BOUNDARY IMPORTANCE
    # --------------------------------------------------------

    print("Calculating boundary importance...")

    boundary_importance = calculate_boundary_importance(
        baseline_model
    )

    print(
        "Boundary importance calculated."
    )

    # --------------------------------------------------------
    # TEST ALL WEIGHT COMBINATIONS
    # --------------------------------------------------------

    for jacobian_weight in JACOBIAN_WEIGHTS:

        boundary_weight = round(
            1.0 - jacobian_weight,
            1
        )

        print(
            f"\nSeed {seed} | "
            f"Jacobian = {jacobian_weight:.1f} | "
            f"Boundary = {boundary_weight:.1f}"
        )

        # ----------------------------------------------------
        # COMBINE IMPORTANCE
        # ----------------------------------------------------

        importance_score = (
            jacobian_weight *
            jacobian_importance
            +
            boundary_weight *
            boundary_importance
        )

        # ----------------------------------------------------
        # SAMPLE WEIGHTS
        # Same formula as previous experiment
        # ----------------------------------------------------

        sample_weights = (
            1.0
            +
            4.0 * importance_score
        )

        # ----------------------------------------------------
        # Make training deterministic for this particular
        # seed + weight combination
        # ----------------------------------------------------

        set_seed(seed)

        # ----------------------------------------------------
        # TRAIN WEIGHTED CLONE
        # ----------------------------------------------------

        weighted_model = train_model(
            X_train_tensor,
            y_train_tensor,
            sample_weights=sample_weights
        )

        # ----------------------------------------------------
        # TEST ON UNSEEN 1000 SAMPLES
        # ----------------------------------------------------

        fidelity, agreements = calculate_fidelity(
            weighted_model
        )

        improvement = (
            fidelity - baseline_fidelity
        )

        # ----------------------------------------------------
        # SAVE RESULT
        # ----------------------------------------------------

        all_results.append({

            "Seed": seed,

            "Jacobian_Weight":
                jacobian_weight,

            "Boundary_Weight":
                boundary_weight,

            "Fidelity":
                fidelity,

            "Baseline_Fidelity":
                baseline_fidelity,

            "Improvement":
                improvement,

            "Agreements":
                agreements,

            "Test_Samples":
                TEST_SAMPLES
        })

        print(
            f"Fidelity: {fidelity:.2f}% | "
            f"Improvement: {improvement:+.2f}%"
        )


# ============================================================
# SAVE RAW RESULTS
# ============================================================

results_df = pd.DataFrame(
    all_results
)

results_df.to_csv(
    "weight_search_5seeds_raw_results.csv",
    index=False
)

print("\n")
print("=" * 70)
print("RAW RESULTS SAVED")
print("=" * 70)

print(
    "weight_search_5seeds_raw_results.csv"
)


# ============================================================
# BASELINE STATISTICS
# ============================================================

baseline_df = pd.DataFrame(
    baseline_results
)

baseline_values = baseline_df[
    "Baseline_Fidelity"
].values

baseline_mean = np.mean(
    baseline_values
)

baseline_std = np.std(
    baseline_values,
    ddof=1
)

n_baseline = len(
    baseline_values
)

baseline_t_critical = t.ppf(
    0.975,
    df=n_baseline - 1
)

baseline_margin = (
    baseline_t_critical
    * baseline_std
    / np.sqrt(n_baseline)
)

baseline_ci_lower = (
    baseline_mean - baseline_margin
)

baseline_ci_upper = (
    baseline_mean + baseline_margin
)


# ============================================================
# SUMMARY FOR EACH WEIGHT
# ============================================================

summary_rows = []

grouped = results_df.groupby(
    [
        "Jacobian_Weight",
        "Boundary_Weight"
    ]
)

for (
    jacobian_weight,
    boundary_weight
), group in grouped:

    fidelities = group[
        "Fidelity"
    ].values

    improvements = group[
        "Improvement"
    ].values

    n = len(fidelities)

    mean_fidelity = np.mean(
        fidelities
    )

    std_fidelity = np.std(
        fidelities,
        ddof=1
    )

    # --------------------------------------------------------
    # 95% CI using t-distribution
    # --------------------------------------------------------

    t_critical = t.ppf(
        0.975,
        df=n - 1
    )

    margin = (
        t_critical
        * std_fidelity
        / np.sqrt(n)
    )

    ci_lower = (
        mean_fidelity - margin
    )

    ci_upper = (
        mean_fidelity + margin
    )

    mean_improvement = np.mean(
        improvements
    )

    summary_rows.append({

        "Jacobian_Weight":
            jacobian_weight,

        "Boundary_Weight":
            boundary_weight,

        "N_Seeds":
            n,

        "Mean_Fidelity":
            mean_fidelity,

        "Std_Fidelity":
            std_fidelity,

        "CI95_Lower":
            ci_lower,

        "CI95_Upper":
            ci_upper,

        "Mean_Improvement":
            mean_improvement,

        "Min_Fidelity":
            np.min(fidelities),

        "Max_Fidelity":
            np.max(fidelities)
    })


summary_df = pd.DataFrame(
    summary_rows
)

# Sort by mean fidelity
summary_df = summary_df.sort_values(
    by="Mean_Fidelity",
    ascending=False
).reset_index(drop=True)


# ============================================================
# SAVE SUMMARY
# ============================================================

summary_df.to_csv(
    "weight_search_5seeds_summary.csv",
    index=False
)


# ============================================================
# PRINT BASELINE RESULTS
# ============================================================

print("\n")
print("=" * 70)
print("BASELINE RESULTS ACROSS 5 SEEDS")
print("=" * 70)

print(
    f"Mean baseline fidelity : "
    f"{baseline_mean:.2f}%"
)

print(
    f"Std deviation          : "
    f"{baseline_std:.2f}"
)

print(
    f"95% CI                 : "
    f"[{baseline_ci_lower:.2f}%, "
    f"{baseline_ci_upper:.2f}%]"
)


# ============================================================
# PRINT ALL WEIGHT RESULTS
# ============================================================

print("\n")
print("=" * 90)
print("ALL WEIGHT COMBINATIONS")
print("=" * 90)

print(
    summary_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)


# ============================================================
# BEST WEIGHT
# ============================================================

best_row = summary_df.iloc[0]

best_jacobian = best_row[
    "Jacobian_Weight"
]

best_boundary = best_row[
    "Boundary_Weight"
]

best_mean = best_row[
    "Mean_Fidelity"
]

best_ci_lower = best_row[
    "CI95_Lower"
]

best_ci_upper = best_row[
    "CI95_Upper"
]

best_improvement = best_row[
    "Mean_Improvement"
]


# ============================================================
# FINAL RESULT
# ============================================================

print("\n")
print("=" * 90)
print("                 BEST WEIGHT")
print("=" * 90)

print(
    f"\nBest Jacobian weight : "
    f"{best_jacobian:.1f}"
)

print(
    f"Best Boundary weight : "
    f"{best_boundary:.1f}"
)

print(
    f"Mean fidelity        : "
    f"{best_mean:.2f}%"
)

print(
    f"95% CI              : "
    f"[{best_ci_lower:.2f}%, "
    f"{best_ci_upper:.2f}%]"
)

print(
    f"Mean improvement     : "
    f"{best_improvement:+.2f}%"
)

print(
    f"Minimum fidelity     : "
    f"{best_row['Min_Fidelity']:.2f}%"
)

print(
    f"Maximum fidelity     : "
    f"{best_row['Max_Fidelity']:.2f}%"
)


# ============================================================
# FILES CREATED
# ============================================================

print("\n")
print("=" * 90)
print("FILES CREATED")
print("=" * 90)

print(
    "\n1. weight_search_5seeds_raw_results.csv"
)

print(
    "   Contains every seed × weight combination."
)

print(
    "\n2. weight_search_5seeds_summary.csv"
)

print(
    "   Contains mean fidelity, standard deviation,"
)

print(
    "   95% confidence interval, min/max fidelity,"
)

print(
    "   and mean improvement for every weight."
)

print("\nExperiment complete.")