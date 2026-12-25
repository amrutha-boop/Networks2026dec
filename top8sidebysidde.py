
import pandas as pd
import numpy as np
import glob
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score


# ============================================================
# 1. LOAD DATASET
# ============================================================

files = sorted(glob.glob("MachineLearningCSV/*.csv"))

if not files:
    print("No CSV files found!")
    exit()

print("Loading dataset...")

dataframes = []

for file in files:
    print("Loading:", os.path.basename(file))

    df = pd.read_csv(file, low_memory=False)
    df.columns = df.columns.str.strip()

    dataframes.append(df)

df = pd.concat(dataframes, ignore_index=True)

print("\nDataset shape:", df.shape)


# ============================================================
# 2. CLEAN DATA
# ============================================================

label_column = "Label"

feature_columns = [
    col for col in df.columns
    if col != label_column
]

# Convert features to numeric
df[feature_columns] = df[feature_columns].apply(
    pd.to_numeric,
    errors="coerce"
)

# Replace infinity
df[feature_columns] = df[feature_columns].replace(
    [np.inf, -np.inf],
    np.nan
)

# Drop invalid rows
df = df.dropna(
    subset=feature_columns + [label_column]
)

# BENIGN = 0
# Everything else = 1
y = (
    df[label_column].str.strip() != "BENIGN"
).astype(int)

X = df[feature_columns]

print("Clean dataset shape:", X.shape)
print("Number of features:", len(feature_columns))


# ============================================================
# 3. SAME TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ============================================================
# 4. FUNCTION TO GET TOP 8 FEATURES
# ============================================================

def get_top_8(ranking_file):

    ranking_df = pd.read_csv(ranking_file)

    # First column contains feature names
    feature_column = ranking_df.columns[0]

    top_8 = ranking_df[feature_column].head(8).tolist()

    # Keep only features present in dataset
    top_8 = [
        feature for feature in top_8
        if feature in X.columns
    ]

    return top_8


# ============================================================
# 5. RANDOM FOREST
#    RF ranking -> Top 8 -> RF
# ============================================================

print("\n" + "=" * 70)
print("RANDOM FOREST")
print("=" * 70)

rf_features = get_top_8(
    "rf_feature_ranking.csv"
)

print("\nTop 8 RF-ranked features:")

for i, feature in enumerate(rf_features, 1):
    print(i, ".", feature)

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf.fit(
    X_train[rf_features],
    y_train
)

rf_pred = rf.predict(
    X_test[rf_features]
)

rf_accuracy = accuracy_score(
    y_test,
    rf_pred
)

print(f"\nRF Top-8 Accuracy: {rf_accuracy * 100:.2f}%")


# ============================================================
# 6. DECISION TREE
#    DT ranking -> Top 8 -> DT
# ============================================================

print("\n" + "=" * 70)
print("DECISION TREE")
print("=" * 70)

dt_features = get_top_8(
    "dt_feature_ranking.csv"
)

print("\nTop 8 DT-ranked features:")

for i, feature in enumerate(dt_features, 1):
    print(i, ".", feature)

dt = DecisionTreeClassifier(
    random_state=42
)

dt.fit(
    X_train[dt_features],
    y_train
)

dt_pred = dt.predict(
    X_test[dt_features]
)

dt_accuracy = accuracy_score(
    y_test,
    dt_pred
)

print(f"\nDT Top-8 Accuracy: {dt_accuracy * 100:.2f}%")


# ============================================================
# 7. LOGISTIC REGRESSION
#    Logistic ranking -> Top 8 -> Logistic Regression
# ============================================================

print("\n" + "=" * 70)
print("LOGISTIC REGRESSION")
print("=" * 70)

lr_features = get_top_8(
    "logistic_feature_ranking.csv"
)

print("\nTop 8 Logistic-ranked features:")

for i, feature in enumerate(lr_features, 1):
    print(i, ".", feature)

# Scale only the selected 8 features
scaler = StandardScaler()

X_train_lr = scaler.fit_transform(
    X_train[lr_features]
)

X_test_lr = scaler.transform(
    X_test[lr_features]
)

lr = LogisticRegression(
    max_iter=1000,
    random_state=42
)

lr.fit(
    X_train_lr,
    y_train
)

lr_pred = lr.predict(
    X_test_lr
)

lr_accuracy = accuracy_score(
    y_test,
    lr_pred
)

print(
    f"\nLogistic Regression Top-8 Accuracy: "
    f"{lr_accuracy * 100:.2f}%"
)


# ============================================================
# 8. SVM
#    SVM ranking -> Top 8 -> SVM
# ============================================================

print("\n" + "=" * 70)
print("LINEAR SVM")
print("=" * 70)

svm_features = get_top_8(
    "svm_feature_ranking.csv"
)

print("\nTop 8 SVM-ranked features:")

for i, feature in enumerate(svm_features, 1):
    print(i, ".", feature)

# Scale selected 8 features
scaler_svm = StandardScaler()

X_train_svm = scaler_svm.fit_transform(
    X_train[svm_features]
)

X_test_svm = scaler_svm.transform(
    X_test[svm_features]
)

svm = LinearSVC(
    C=1.0,
    max_iter=5000,
    random_state=42
)

svm.fit(
    X_train_svm,
    y_train
)

svm_pred = svm.predict(
    X_test_svm
)

svm_accuracy = accuracy_score(
    y_test,
    svm_pred
)

print(
    f"\nSVM Top-8 Accuracy: "
    f"{svm_accuracy * 100:.2f}%"
)


# ============================================================
# 9. FINAL SUMMARY
# ============================================================

print("\n\n")
print("=" * 70)
print("FINAL TOP-8 RESULTS")
print("=" * 70)

print(
    f"Random Forest       : {rf_accuracy * 100:.2f}%"
)

print(
    f"Decision Tree       : {dt_accuracy * 100:.2f}%"
)

print(
    f"Logistic Regression : {lr_accuracy * 100:.2f}%"
)

print(
    f"Linear SVM          : {svm_accuracy * 100:.2f}%"
)


# ============================================================
# 10. SAVE RESULTS
# ============================================================

results = pd.DataFrame({
    "Model": [
        "Random Forest",
        "Decision Tree",
        "Logistic Regression",
        "Linear SVM"
    ],

    "Ranking Used": [
        "RF ranking",
        "DT ranking",
        "Logistic ranking",
        "SVM ranking"
    ],

    "Number of Features": [
        8, 8, 8, 8
    ],

    "Accuracy": [
        rf_accuracy * 100,
        dt_accuracy * 100,
        lr_accuracy * 100,
        svm_accuracy * 100
    ]
})

results.to_csv(
    "top8_model_specific_results.csv",
    index=False
)

print("\nResults saved to:")
print("top8_model_specific_results.csv")
