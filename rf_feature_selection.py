import pandas as pd
import glob
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# ============================================================
# SETTINGS
# ============================================================

DATA_FOLDER = "MachineLearningCSV"

TOP_K_VALUES = [10, 20, 30, 50, 78]

RANDOM_STATE = 42


# ============================================================
# LOAD ALL CSV FILES
# ============================================================

files = sorted(glob.glob(
    os.path.join(DATA_FOLDER, "*.csv")
))

print("Files found:", len(files))

for file in files:
    print("-", os.path.basename(file))


# ============================================================
# GET AVAILABLE FEATURES
# ============================================================

header = pd.read_csv(
    files[0],
    nrows=0
)

header.columns = header.columns.str.strip()

all_features = [
    col for col in header.columns
    if col != "Label"
]

print("\nTotal candidate features:", len(all_features))


# ============================================================
# LOAD FULL DATASET
# ============================================================

columns_to_load = all_features + ["Label"]

dataframes = []

for file in files:

    print("\nLoading:", os.path.basename(file))

    temp = pd.read_csv(
        file,
        usecols=lambda col:
            col.strip() in columns_to_load
    )

    temp.columns = temp.columns.str.strip()

    dataframes.append(temp)

    print("Rows:", len(temp))


df = pd.concat(
    dataframes,
    ignore_index=True
)

print("\nCombined shape:", df.shape)


# ============================================================
# CLEAN
# ============================================================

df.replace(
    [float("inf"), float("-inf")],
    pd.NA,
    inplace=True
)

for feature in all_features:

    df[feature] = pd.to_numeric(
        df[feature],
        errors="coerce"
    )

df["Label"] = (
    df["Label"]
    .astype(str)
    .str.strip()
    .apply(
        lambda x:
        0 if x == "BENIGN" else 1
    )
)

df.dropna(
    subset=all_features,
    inplace=True
)

print("Rows after cleaning:", len(df))


# ============================================================
# X / y
# ============================================================

X = df[all_features]
y = df["Label"]


# ============================================================
# SAME TRAIN/TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)


# ============================================================
# FEATURE IMPORTANCE USING TRAINING DATA ONLY
# ============================================================

print("\nTraining Random Forest for feature ranking...")

ranking_model = RandomForestClassifier(
    n_estimators=100,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

ranking_model.fit(
    X_train,
    y_train
)

importance_df = pd.DataFrame({
    "Feature": all_features,
    "Importance": ranking_model.feature_importances_
})

importance_df = importance_df.sort_values(
    "Importance",
    ascending=False
)

importance_df["Rank"] = range(
    1,
    len(importance_df) + 1
)

importance_df.to_csv(
    "rf_feature_ranking.csv",
    index=False
)

print("\nRF ranking saved to rf_feature_ranking.csv")


# ============================================================
# TEST TOP-K
# ============================================================

results = []

ranked_features = importance_df["Feature"].tolist()


for k in TOP_K_VALUES:

    print("\n" + "=" * 60)
    print("Random Forest - Top", k)
    print("=" * 60)

    selected = ranked_features[:k]

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    model.fit(
        X_train[selected],
        y_train
    )

    y_pred = model.predict(
        X_test[selected]
    )

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    print("Accuracy :", accuracy)
    print("Precision:", precision)
    print("Recall   :", recall)
    print("F1       :", f1)

    results.append({
        "Model": "Random Forest",
        "Top_K": k,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    })


pd.DataFrame(results).to_csv(
    "rf_feature_results.csv",
    index=False
)

print("\nResults saved to rf_feature_results.csv")