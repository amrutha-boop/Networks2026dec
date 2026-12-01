import pandas as pd
import glob
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# ============================================================
# 1. FEATURES
# ============================================================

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


# ============================================================
# 2. LOAD CIC-IDS2017 DATA
# ============================================================

files = glob.glob("MachineLearningCSV/*.csv")

dataframes = []

for file in files:

    print("Loading:", file)

    data = pd.read_csv(
        file,
        usecols=lambda col: col.strip() in columns_needed
    )

    data.columns = data.columns.str.strip()

    dataframes.append(data)


if len(dataframes) == 0:
    raise FileNotFoundError(
        "No CSV files found in MachineLearningCSV/"
    )


df = pd.concat(
    dataframes,
    ignore_index=True
)

print("\nTotal rows:", len(df))
print("Total columns loaded:", len(df.columns))


# ============================================================
# 3. CLEAN DATA
# ============================================================

df = df.replace(
    [float("inf"), float("-inf")],
    float("nan")
)

df = df.dropna()


# ============================================================
# 4. CONVERT LABELS
# ============================================================

df["Label"] = df["Label"].apply(
    lambda x: 0 if x == "BENIGN" else 1
)

print("\nLabels:")
print("Normal:", (df["Label"] == 0).sum())
print("Malicious:", (df["Label"] == 1).sum())


# ============================================================
# 5. FEATURES AND TARGET
# ============================================================

X = df[features]
y = df["Label"]


# ============================================================
# 6. TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining data:", len(X_train))
print("Testing data:", len(X_test))


# ============================================================
# 7. TRAIN RANDOM FOREST TEACHER
# ============================================================

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

print("\nTraining Network Firewall...")

model.fit(
    X_train,
    y_train
)


# ============================================================
# 8. TEST TEACHER
# ============================================================

predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions
)


print("\n==============================")
print(" NETWORK DEFENDER RESULTS")
print("==============================")

print(
    f"\nAccuracy: {accuracy * 100:.2f}%"
)

print(
    f"\nOur network defender model is "
    f"{accuracy * 100:.2f}% accurate at distinguishing "
    f"normal and malicious network traffic."
)


print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        target_names=[
            "NORMAL",
            "MALICIOUS"
        ]
    )
)


# ============================================================
# 9. SAVE TEACHER MODEL
# ============================================================

joblib.dump(
    model,
    "network_firewall.pkl"
)

print(
    "\nTeacher model saved as: "
    "network_firewall.pkl"
)