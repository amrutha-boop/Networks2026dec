import pandas as pd
import numpy as np
import random
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ============================================================
# CONFIGURATION
# ============================================================

DATA_FILE = "attacker_scouted_data_with_probabilities.csv"

# Same seeds for every weight combination.
SEEDS = [42, 123, 456, 789, 1000]

EPOCHS = 100
BATCH_SIZE = 32

# Search in 0.1 increments.
WEIGHT_STEP = 0.1

# Keep the final 20% completely untouched.
TEST_SIZE = 0.20

# Of the original 80% training data, use 80% for fitting and
# 20% for validation during weight selection.
VALIDATION_SIZE = 0.20

SAMPLING_STRENGTH = 4.0


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(DATA_FILE)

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

required_columns = (
    feature_columns
    + [
        target_column,
        "Teacher_Benign_Prob",
        "Teacher_Malicious_Prob"
    ]
)

missing = [c for c in required_columns if c not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

X = df[feature_columns].values.astype(np.float32)
y = df[target_column].values.astype(np.float32)

teacher_malicious = df[
    "Teacher_Malicious_Prob"
].values.astype(np.float32)


# ============================================================
# FIXED OUTER 80/20 SPLIT
# ============================================================
#
# This is the same conceptual split used by the original script.
# The final 20% is NEVER used to select weights.
#
# ============================================================

(
    X_development,
    X_test,
    y_development,
    y_test,
    teacher_development,
    teacher_test
) = train_test_split(
    X,
    y,
    teacher_malicious,
    test_size=TEST_SIZE,
    random_state=42,
    stratify=y
)

print("Development samples:", len(X_development))
print("Untouched final-test samples:", len(X_test))


# ============================================================
# MLP
# ============================================================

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


# ============================================================
# TRAINING
# ============================================================

def train_model(X_data, y_data, sample_weights=None, seed=42):

    set_seed(seed)

    model = CloneMLP()

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    X_tensor = torch.tensor(
        X_data,
        dtype=torch.float32
    )

    y_tensor = torch.tensor(
        y_data,
        dtype=torch.float32
    ).reshape(-1, 1)

    dataset = TensorDataset(
        X_tensor,
        y_tensor
    )

    if sample_weights is not None:

        weights_tensor = torch.tensor(
            sample_weights,
            dtype=torch.double
        )

        sampler_generator = torch.Generator()
        sampler_generator.manual_seed(seed)

        sampler = WeightedRandomSampler(
            weights=weights_tensor,
            num_samples=len(weights_tensor),
            replacement=True,
            generator=sampler_generator
        )

        loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            sampler=sampler
        )

    else:

        generator = torch.Generator()
        generator.manual_seed(seed)

        loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            generator=generator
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

    return model


# ============================================================
# FIDELITY
# ============================================================

def fidelity(model, X_data, y_data):

    model.eval()

    with torch.no_grad():

        logits = model(
            torch.tensor(
                X_data,
                dtype=torch.float32
            )
        )

        probabilities = torch.sigmoid(logits)

        predictions = (
            probabilities >= 0.5
        ).numpy().flatten().astype(int)

    return (
        (predictions == y_data.astype(int)).mean()
        * 100.0
    )


# ============================================================
# NORMALIZATION
# ============================================================

def minmax(values):

    vmin = values.min()
    vmax = values.max()

    if vmax > vmin:

        return (
            (values - vmin)
            / (vmax - vmin)
        )

    return np.zeros_like(values)


# ============================================================
# CALCULATE THE THREE QUERY-SYNTHESIS SIGNALS
# ============================================================

def calculate_signals(
    model,
    X_fit,
    teacher_prob_fit
):

    # ----------------------------
    # Jacobian
    # ----------------------------

    X_gradient = torch.tensor(
        X_fit,
        dtype=torch.float32,
        requires_grad=True
    )

    model.eval()

    logits = model(X_gradient)

    gradient = torch.autograd.grad(
        outputs=logits.sum(),
        inputs=X_gradient
    )[0]

    gradient = (
        gradient.detach().numpy()
    )

    gradient_magnitude = np.linalg.norm(
        gradient,
        axis=1
    )

    normalized_gradient = minmax(
        gradient_magnitude
    )

    # ----------------------------
    # Clone probabilities
    # ----------------------------

    with torch.no_grad():

        train_logits = model(
            torch.tensor(
                X_fit,
                dtype=torch.float32
            )
        )

        clone_probability = (
            torch.sigmoid(train_logits)
            .numpy()
            .flatten()
        )

    # ----------------------------
    # Boundary
    # ----------------------------

    boundary_distance = np.abs(
        clone_probability - 0.5
    )

    boundary_importance = (
        1.0
        / (boundary_distance + 0.01)
    )

    boundary_importance = (
        boundary_importance
        / boundary_importance.max()
    )

    # ----------------------------
    # KL divergence
    # ----------------------------

    epsilon = 1e-7

    teacher_malicious = np.clip(
        teacher_prob_fit,
        epsilon,
        1.0 - epsilon
    )

    teacher_benign = (
        1.0 - teacher_malicious
    )

    clone_malicious = np.clip(
        clone_probability,
        epsilon,
        1.0 - epsilon
    )

    clone_benign = (
        1.0 - clone_malicious
    )

    kl = (
        teacher_benign
        * np.log(
            teacher_benign / clone_benign
        )
        +
        teacher_malicious
        * np.log(
            teacher_malicious / clone_malicious
        )
    )

    kl = np.maximum(kl, 0.0)

    normalized_kl = minmax(kl)

    return (
        normalized_gradient,
        boundary_importance,
        normalized_kl
    )


# ============================================================
# GENERATE VALID WEIGHT COMBINATIONS
# ============================================================

def generate_weight_combinations():

    combinations = []

    # Integer tenths: i+j+k = 10
    for i in range(11):
        for j in range(11 - i):

            k = 10 - i - j

            combinations.append(
                (
                    i / 10.0,
                    j / 10.0,
                    k / 10.0
                )
            )

    return combinations


weight_combinations = generate_weight_combinations()

print(
    "\nNumber of weight combinations:",
    len(weight_combinations)
)

print(
    "Seeds:",
    SEEDS
)


# ============================================================
# SEARCH
# ============================================================

all_results = []

for seed in SEEDS:

    print(
        f"\n\n=============================="
        f"\nSEED {seed}"
        f"\n=============================="
    )

    set_seed(seed)

    # --------------------------------------------------------
    # Same development data for every weight combination.
    # Validation subset is selected using this seed.
    # --------------------------------------------------------

    (
        X_fit_original,
        X_validation_original,
        y_fit,
        y_validation,
        teacher_fit,
        teacher_validation
    ) = train_test_split(
        X_development,
        y_development,
        teacher_development,
        test_size=VALIDATION_SIZE,
        random_state=seed,
        stratify=y_development
    )

    scaler = StandardScaler()

    X_fit = scaler.fit_transform(
        X_fit_original
    )

    X_validation = scaler.transform(
        X_validation_original
    )

    # --------------------------------------------------------
    # Train ONE baseline model for this seed.
    # --------------------------------------------------------

    baseline_model = train_model(
        X_fit,
        y_fit,
        sample_weights=None,
        seed=seed
    )

    baseline_validation_fidelity = fidelity(
        baseline_model,
        X_validation,
        y_validation
    )

    # --------------------------------------------------------
    # Calculate Jacobian, boundary and KL once.
    # They don't depend on the candidate weights.
    # --------------------------------------------------------

    (
        normalized_gradient,
        boundary_importance,
        normalized_kl
    ) = calculate_signals(
        baseline_model,
        X_fit,
        teacher_fit
    )

    # --------------------------------------------------------
    # Try every weight combination.
    # --------------------------------------------------------

    for weight_index, (
        jacobian_weight,
        boundary_weight,
        kl_weight
    ) in enumerate(weight_combinations, start=1):

        importance_score = (
            jacobian_weight * normalized_gradient
            +
            boundary_weight * boundary_importance
            +
            kl_weight * normalized_kl
        )

        sample_weights = (
            1.0
            +
            SAMPLING_STRENGTH
            * importance_score
        )

        improved_model = train_model(
            X_fit,
            y_fit,
            sample_weights=sample_weights,
            seed=seed
        )

        validation_fidelity = fidelity(
            improved_model,
            X_validation,
            y_validation
        )

        improvement = (
            validation_fidelity
            - baseline_validation_fidelity
        )

        all_results.append({
            "Seed": seed,
            "Jacobian_Weight": jacobian_weight,
            "Boundary_Weight": boundary_weight,
            "KL_Weight": kl_weight,
            "Baseline_Validation_Fidelity":
                baseline_validation_fidelity,
            "Weighted_Validation_Fidelity":
                validation_fidelity,
            "Improvement":
                improvement
        })

        if weight_index % 10 == 0:
            print(
                f"Seed {seed}: "
                f"{weight_index}/"
                f"{len(weight_combinations)} combinations tested"
            )


# ============================================================
# RESULTS
# ============================================================

results_df = pd.DataFrame(all_results)

results_df.to_csv(
    "weight_search_all_results.csv",
    index=False
)


# ============================================================
# AGGREGATE ACROSS SEEDS
# ============================================================

summary = (
    results_df
    .groupby(
        [
            "Jacobian_Weight",
            "Boundary_Weight",
            "KL_Weight"
        ]
    )
    .agg(
        Mean_Improvement=("Improvement", "mean"),
        Std_Improvement=("Improvement", "std"),
        Mean_Weighted_Fidelity=(
            "Weighted_Validation_Fidelity",
            "mean"
        ),
        Mean_Baseline_Fidelity=(
            "Baseline_Validation_Fidelity",
            "mean"
        ),
        Number_of_Seeds=("Seed", "count")
    )
    .reset_index()
)


# ============================================================
# 95% CONFIDENCE INTERVAL
# ============================================================
#
# Normal-approximation CI for the mean across the five seeds.
#
# CI = mean +/- t_(0.975, n-1) * std/sqrt(n)
#
# For n=5, t ~= 2.776.
#
# ============================================================

t_critical = 2.7764451051977987

summary["Standard_Error"] = (
    summary["Std_Improvement"]
    / np.sqrt(summary["Number_of_Seeds"])
)

summary["CI95_Lower"] = (
    summary["Mean_Improvement"]
    -
    t_critical
    * summary["Standard_Error"]
)

summary["CI95_Upper"] = (
    summary["Mean_Improvement"]
    +
    t_critical
    * summary["Standard_Error"]
)


summary = summary.sort_values(
    "Mean_Improvement",
    ascending=False
)

summary.to_csv(
    "weight_search_summary.csv",
    index=False
)


# ============================================================
# PRINT TOP RESULTS
# ============================================================

print(
    "\n\n=============================================="
)

print(
    "TOP 15 WEIGHT COMBINATIONS"
)

print(
    "=============================================="
)

print(
    summary[
        [
            "Jacobian_Weight",
            "Boundary_Weight",
            "KL_Weight",
            "Mean_Improvement",
            "Std_Improvement",
            "CI95_Lower",
            "CI95_Upper",
            "Mean_Weighted_Fidelity"
        ]
    ]
    .head(15)
    .to_string(index=False)
)


best = summary.iloc[0]

print(
    "\n\n=============================================="
)

print(
    "BEST WEIGHT COMBINATION"
)

print(
    "=============================================="
)

print(
    f"Jacobian : {best['Jacobian_Weight']:.1f}"
)

print(
    f"Boundary : {best['Boundary_Weight']:.1f}"
)

print(
    f"KL       : {best['KL_Weight']:.1f}"
)

print(
    f"\nMean validation improvement: "
    f"{best['Mean_Improvement']:+.3f} percentage points"
)

print(
    f"95% CI: "
    f"[{best['CI95_Lower']:+.3f}, "
    f"{best['CI95_Upper']:+.3f}]"
)

print(
    f"\nMean weighted validation fidelity: "
    f"{best['Mean_Weighted_Fidelity']:.3f}%"
)

print(
    "\nSaved:"
)

print(
    "  weight_search_all_results.csv"
)

print(
    "  weight_search_summary.csv"
)

print(
    "\nIMPORTANT:"
)

print(
    "The final 20% test set was not used to choose weights."
)

print(
    "After selecting the weights, run your original clone"
)

print(
    "script once on the untouched 20% test set for the"
)

print(
    "final reported fidelity."
)
