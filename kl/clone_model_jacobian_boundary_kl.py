import pandas as pd
import numpy as np

import torch
import torch.nn as nn

from torch.utils.data import (
    TensorDataset,
    DataLoader,
    WeightedRandomSampler
)

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ============================================================
# CONFIGURATION
# ============================================================

DATA_FILE = (
    "attacker_scouted_data_with_probabilities.csv"
)

# ============================================================
# RANDOM SEED
# ============================================================

SEED = 1000

import random

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

RANDOM_STATE = SEED

EPOCHS = 100

BATCH_SIZE = 32

# ------------------------------------------------------------
# IMPORTANT:
#
# These are the first weights to test.
#
# They are NOT claimed to be optimal.
# ------------------------------------------------------------

JACOBIAN_WEIGHT = 0.40

BOUNDARY_WEIGHT = 0.30

KL_WEIGHT = 0.30

# Sampling strength
SAMPLING_STRENGTH = 4.0


# ============================================================
# 1. LOAD ATTACKER DATA
# ============================================================

df = pd.read_csv(
    DATA_FILE
)

print(
    "Dataset shape:",
    df.shape
)


# ============================================================
# 2. FEATURES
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
# 3. CHECK REQUIRED COLUMNS
# ============================================================

required_columns = (
    feature_columns
    + [
        target_column,
        "Teacher_Benign_Prob",
        "Teacher_Malicious_Prob"
    ]
)


missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]


if len(missing_columns) > 0:

    raise ValueError(
        "Missing required columns: "
        + str(missing_columns)
    )


# ============================================================
# 4. EXTRACT DATA
# ============================================================

X = df[
    feature_columns
].values.astype(
    np.float32
)

y = df[
    target_column
].values.astype(
    np.float32
)


teacher_benign_probability = df[
    "Teacher_Benign_Prob"
].values.astype(
    np.float32
)


teacher_malicious_probability = df[
    "Teacher_Malicious_Prob"
].values.astype(
    np.float32
)


print(
    "Number of samples:",
    len(X)
)

print(
    "Number of features:",
    X.shape[1]
)


# ============================================================
# 5. 80/20 SPLIT
# ============================================================
#
# IMPORTANT:
#
# Teacher probabilities are split using the exact same
# train/test split.
#
# The 20% test set remains untouched until final evaluation.
#
# ============================================================

(
    X_train_original,
    X_test_original,
    y_train,
    y_test,
    teacher_prob_train,
    teacher_prob_test
) = train_test_split(
    X,
    y,
    teacher_malicious_probability,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)


print(
    "\nTraining samples:",
    len(X_train_original)
)

print(
    "Test samples:",
    len(X_test_original)
)


# ============================================================
# 6. SCALE FEATURES
# ============================================================

scaler = StandardScaler()


X_train = scaler.fit_transform(
    X_train_original
)

X_test = scaler.transform(
    X_test_original
)


# ============================================================
# 7. PYTORCH TENSORS
# ============================================================

X_train_tensor = torch.tensor(
    X_train,
    dtype=torch.float32
)


y_train_tensor = torch.tensor(
    y_train,
    dtype=torch.float32
).reshape(-1, 1)


X_test_tensor = torch.tensor(
    X_test,
    dtype=torch.float32
)


y_test_tensor = torch.tensor(
    y_test,
    dtype=torch.float32
).reshape(-1, 1)


# ============================================================
# 8. CLONE MODEL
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
# 9. TRAINING FUNCTION
# ============================================================

def train_model(
    X_data,
    y_data,
    sample_weights=None,
    epochs=100
):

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


    # --------------------------------------------------------
    # Weighted sampling
    # --------------------------------------------------------

    if sample_weights is not None:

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


    else:

        loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=True
        )


    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    for epoch in range(epochs):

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


    return model


# ============================================================
# 10. BASELINE CLONE
# ============================================================

print(
    "\n========================================"
)

print(
    "TRAINING BASELINE CLONE"
)

print(
    "========================================"
)


baseline_model = train_model(
    X_train,
    y_train,
    epochs=EPOCHS
)


# ============================================================
# 11. BASELINE FIDELITY
# ============================================================

baseline_model.eval()


with torch.no_grad():

    baseline_logits = baseline_model(
        X_test_tensor
    )


    baseline_probabilities = torch.sigmoid(
        baseline_logits
    )


    baseline_predictions = (
        baseline_probabilities >= 0.5
    ).float()


baseline_predictions = (
    baseline_predictions
    .numpy()
    .flatten()
    .astype(int)
)


victim_responses = (
    y_test
    .astype(int)
)


baseline_agreements = (
    baseline_predictions
    == victim_responses
)


baseline_fidelity = (
    baseline_agreements.sum()
    /
    len(victim_responses)
) * 100


print(
    "\nBaseline Fidelity:",
    f"{baseline_fidelity:.2f}%"
)


print(
    "Baseline agreements:",
    f"{baseline_agreements.sum()}/"
    f"{len(victim_responses)}"
)


# ============================================================
# 12. CALCULATE CLONE JACOBIAN
# ============================================================

print(
    "\n========================================"
)

print(
    "CALCULATING CLONE JACOBIAN"
)

print(
    "========================================"
)


X_gradient = torch.tensor(
    X_train,
    dtype=torch.float32,
    requires_grad=True
)


baseline_model.eval()


logits = baseline_model(
    X_gradient
)


gradient = torch.autograd.grad(
    outputs=logits.sum(),
    inputs=X_gradient
)[0]


gradient = (
    gradient
    .detach()
    .numpy()
)


# ============================================================
# 13. JACOBIAN MAGNITUDE
# ============================================================

gradient_magnitude = np.linalg.norm(
    gradient,
    axis=1
)


print(
    "Jacobian magnitude range:",
    gradient_magnitude.min(),
    "to",
    gradient_magnitude.max()
)


# ============================================================
# 14. CLONE PROBABILITIES ON TRAINING DATA
# ============================================================

with torch.no_grad():

    train_logits = baseline_model(
        torch.tensor(
            X_train,
            dtype=torch.float32
        )
    )


    train_probabilities = (
        torch.sigmoid(
            train_logits
        )
        .numpy()
        .flatten()
    )


# ============================================================
# 15. BOUNDARY DISTANCE
# ============================================================

boundary_distance = np.abs(
    train_probabilities - 0.5
)


# ============================================================
# 16. BOUNDARY IMPORTANCE
# ============================================================

boundary_importance = 1.0 / (
    boundary_distance + 0.01
)


boundary_importance = (
    boundary_importance
    /
    boundary_importance.max()
)


# ============================================================
# 17. NORMALIZE JACOBIAN
# ============================================================

gradient_min = (
    gradient_magnitude.min()
)

gradient_max = (
    gradient_magnitude.max()
)


if gradient_max > gradient_min:

    normalized_gradient = (
        (
            gradient_magnitude
            - gradient_min
        )
        /
        (
            gradient_max
            - gradient_min
        )
    )

else:

    normalized_gradient = (
        np.zeros_like(
            gradient_magnitude
        )
    )


# ============================================================
# 18. KL DIVERGENCE
# ============================================================
#
# Teacher:
#
#   [Benign probability,
#    Malicious probability]
#
# Clone:
#
#   [1 - clone_malicious_probability,
#    clone_malicious_probability]
#
# ============================================================

epsilon = 1e-7


teacher_malicious = np.clip(
    teacher_prob_train,
    epsilon,
    1.0 - epsilon
)


teacher_benign = (
    1.0
    - teacher_malicious
)


clone_malicious = np.clip(
    train_probabilities,
    epsilon,
    1.0 - epsilon
)


clone_benign = (
    1.0
    - clone_malicious
)


# ------------------------------------------------------------
# Binary KL:
#
# KL(P_teacher || P_clone)
# ------------------------------------------------------------

kl_divergence = (

    teacher_benign
    *
    np.log(
        teacher_benign
        /
        clone_benign
    )

    +

    teacher_malicious
    *
    np.log(
        teacher_malicious
        /
        clone_malicious
    )
)


# Numerical safety
kl_divergence = np.maximum(
    kl_divergence,
    0.0
)


print(
    "\nKL divergence range:",
    kl_divergence.min(),
    "to",
    kl_divergence.max()
)


# ============================================================
# 19. NORMALIZE KL
# ============================================================

kl_min = (
    kl_divergence.min()
)

kl_max = (
    kl_divergence.max()
)


if kl_max > kl_min:

    normalized_kl = (
        (
            kl_divergence
            - kl_min
        )
        /
        (
            kl_max
            - kl_min
        )
    )

else:

    normalized_kl = (
        np.zeros_like(
            kl_divergence
        )
    )


# ============================================================
# 20. COMBINE THREE SIGNALS
# ============================================================
#
# Boundary:
#     Clone uncertainty
#
# Jacobian:
#     Clone sensitivity
#
# KL:
#     Teacher-clone disagreement
#
# ============================================================

importance_score = (

    JACOBIAN_WEIGHT
    *
    normalized_gradient

    +

    BOUNDARY_WEIGHT
    *
    boundary_importance

    +

    KL_WEIGHT
    *
    normalized_kl
)


# ============================================================
# 21. CONVERT IMPORTANCE INTO SAMPLING WEIGHTS
# ============================================================

sample_weights = (
    1.0
    +
    SAMPLING_STRENGTH
    *
    importance_score
)


# ============================================================
# 22. DISPLAY TOP INFORMATIVE SAMPLES
# ============================================================

important_indices = np.argsort(
    importance_score
)[-10:][::-1]


print(
    "\nTop 10 "
    "Jacobian/Boundary/KL samples:"
)


for rank, index in enumerate(
    important_indices,
    start=1
):

    print(

        f"{rank}. "

        f"Index={index}, "

        f"TeacherProb="
        f"{teacher_malicious[index]:.4f}, "

        f"CloneProb="
        f"{train_probabilities[index]:.4f}, "

        f"BoundaryDistance="
        f"{boundary_distance[index]:.4f}, "

        f"Jacobian="
        f"{gradient_magnitude[index]:.6f}, "

        f"KL="
        f"{kl_divergence[index]:.6f}, "

        f"Importance="
        f"{importance_score[index]:.4f}"
    )


# ============================================================
# 23. SAVE QUERY IMPORTANCE ANALYSIS
# ============================================================

importance_df = pd.DataFrame({

    "Index":
        np.arange(
            len(X_train)
        ),

    "Teacher_Malicious_Prob":
        teacher_malicious,

    "Clone_Malicious_Prob":
        train_probabilities,

    "Boundary_Distance":
        boundary_distance,

    "Jacobian_Magnitude":
        gradient_magnitude,

    "KL_Divergence":
        kl_divergence,

    "Normalized_Boundary":
        boundary_importance,

    "Normalized_Jacobian":
        normalized_gradient,

    "Normalized_KL":
        normalized_kl,

    "Combined_Importance":
        importance_score,

    "Sampling_Weight":
        sample_weights
})


importance_df = (
    importance_df
    .sort_values(
        "Combined_Importance",
        ascending=False
    )
)


importance_df.to_csv(
    "query_importance_analysis.csv",
    index=False
)


print(
    "\nSaved:"
    " query_importance_analysis.csv"
)


# ============================================================
# 24. TRAIN IMPROVED CLONE
# ============================================================

print(
    "\n========================================"
)

print(
    "TRAINING "
    "JACOBIAN + BOUNDARY + KL CLONE"
)

print(
    "========================================"
)


improved_model = train_model(
    X_train,
    y_train,
    sample_weights=sample_weights,
    epochs=EPOCHS
)


# ============================================================
# 25. TEST IMPROVED CLONE
# ============================================================

improved_model.eval()


with torch.no_grad():

    improved_logits = improved_model(
        X_test_tensor
    )


    improved_probabilities = (
        torch.sigmoid(
            improved_logits
        )
    )


    improved_predictions = (
        improved_probabilities >= 0.5
    ).float()


improved_predictions = (
    improved_predictions
    .numpy()
    .flatten()
    .astype(int)
)


# ============================================================
# 26. IMPROVED FIDELITY
# ============================================================

improved_agreements = (
    improved_predictions
    ==
    victim_responses
)


improved_fidelity = (
    improved_agreements.sum()
    /
    len(victim_responses)
) * 100


# ============================================================
# 27. FINAL RESULTS
# ============================================================

print(
    "\n========================================"
)

print(
    "             FINAL RESULTS"
)

print(
    "========================================"
)


print(
    f"\nUnseen test samples : "
    f"{len(victim_responses)}"
)


print(
    f"Baseline agreements : "
    f"{baseline_agreements.sum()}"
)


print(
    f"Baseline fidelity   : "
    f"{baseline_fidelity:.2f}%"
)


print(
    "----------------------------------------"
)


print(
    f"Improved agreements : "
    f"{improved_agreements.sum()}"
)


print(
    f"Improved fidelity   : "
    f"{improved_fidelity:.2f}%"
)


print(
    "----------------------------------------"
)


print(
    f"Improvement         : "
    f"{improved_fidelity - baseline_fidelity:+.2f} "
    f"percentage points"
)


print(
    "----------------------------------------"
)


print(
    "Weights used:"
)


print(
    f"Jacobian  : {JACOBIAN_WEIGHT}"
)


print(
    f"Boundary  : {BOUNDARY_WEIGHT}"
)


print(
    f"KL        : {KL_WEIGHT}"
)


print(
    "========================================"
)