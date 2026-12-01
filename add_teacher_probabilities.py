import pandas as pd
import joblib


# ============================================================
# 1. LOAD TRAINED TEACHER
# ============================================================

model = joblib.load(
    "network_firewall.pkl"
)

print("Teacher model loaded.")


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


# ============================================================
# 3. LOAD ATTACKER-SCOUTED DATA
# ============================================================

df = pd.read_csv(
    "attacker_scouted_data.csv"
)

print(
    "\nAttacker dataset shape:",
    df.shape
)


# ============================================================
# 4. EXTRACT FEATURES
# ============================================================

X = df[feature_columns]


# ============================================================
# 5. GET TEACHER PROBABILITIES
# ============================================================

teacher_probabilities = model.predict_proba(X)


# IMPORTANT:
#
# Random Forest class order is normally:
#
# class 0 = BENIGN
# class 1 = MALICIOUS
#
# Therefore:
#
# [:, 0] = Benign probability
# [:, 1] = Malicious probability


teacher_benign_probability = (
    teacher_probabilities[:, 0]
)

teacher_malicious_probability = (
    teacher_probabilities[:, 1]
)


# ============================================================
# 6. ADD PROBABILITIES TO DATASET
# ============================================================

df["Teacher_Benign_Prob"] = (
    teacher_benign_probability
)

df["Teacher_Malicious_Prob"] = (
    teacher_malicious_probability
)


# ============================================================
# 7. CHECK HARD LABEL AGREEMENT
# ============================================================

teacher_predictions = (
    teacher_malicious_probability >= 0.5
).astype(int)


if "Firewall_Response" in df.columns:

    agreement = (
        teacher_predictions
        == df["Firewall_Response"].values
    ).mean() * 100

    print(
        f"\nTeacher probability/label agreement: "
        f"{agreement:.2f}%"
    )


# ============================================================
# 8. SAVE NEW DATASET
# ============================================================

output_file = (
    "attacker_scouted_data_with_probabilities.csv"
)

df.to_csv(
    output_file,
    index=False
)


# ============================================================
# 9. DISPLAY EXAMPLE
# ============================================================

print(
    "\nSaved:",
    output_file
)

print(
    "\nFirst 5 teacher probabilities:"
)

print(
    df[
        [
            "Firewall_Response",
            "Teacher_Benign_Prob",
            "Teacher_Malicious_Prob"
        ]
    ].head()
)