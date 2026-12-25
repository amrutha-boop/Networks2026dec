import pandas as pd
import glob
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


DATA_FOLDER = "MachineLearningCSV"

TOP_K_VALUES = [10, 20, 30, 50, 78]

RANDOM_STATE = 42


# ============================================================
# LOAD DATA
# ============================================================

files = sorted(glob.glob(
    os.path.join(DATA_FOLDER, "*.csv")
))

header = pd.read_csv(
    files[0],
    nrows=0
)

header.columns = header.columns.str.strip()

features = [
    col for col in header.columns
    if col != "Label"
]

dataframes = []

for file in files:

    print("Loading:", os.path.basename(file))

    temp = pd.read_csv(
        file,
        usecols=lambda col:
            col.strip() in features + ["Label"]
    )

    temp.columns = temp.columns.str.strip()

    dataframes.append(temp)


df = pd.concat(
    dataframes,
    ignore_index=True
)


# ============================================================
# CLEAN
# ============================================================

df.replace(
    [float("inf"), float("-inf")],
    pd.NA,
    inplace=True
)

for feature in features:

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
    subset=features,
    inplace=True
)


X = df[features]
y = df["Label"]


# ============================================================
# SAME SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)


# ============================================================
# STANDARDIZE
# ============================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(
    X_train
)

X_test_scaled = scaler.transform(
    X_test
)


# ============================================================
# LOGISTIC REGRESSION FEATURE RANKING
# ============================================================

print("\nTraining Logistic Regression for ranking...")

ranking_model = LogisticRegression(
    max_iter=1000,
    random_state=RANDOM_STATE
)

ranking_model.fit(
    X_train_scaled,
    y_train
)

importance = abs(
    ranking_model.coef_[0]
)

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance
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
    "logistic_feature_ranking.csv",
    index=False
)


# ============================================================
# TOP-K TESTING
# ============================================================

ranked_features = importance_df["Feature"].tolist()

results = []


for k in TOP_K_VALUES:

    print("\n" + "=" * 60)
    print("Logistic Regression - Top", k)
    print("=" * 60)

    selected = ranked_features[:k]

    selected_indices = [
        features.index(feature)
        for feature in selected
    ]

    X_train_k = X_train_scaled[
        :, selected_indices
    ]

    X_test_k = X_test_scaled[
        :, selected_indices
    ]

    model = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE
    )

    model.fit(
        X_train_k,
        y_train
    )

    y_pred = model.predict(
        X_test_k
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
        "Model": "Logistic Regression",
        "Top_K": k,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    })


pd.DataFrame(results).to_csv(
    "logistic_feature_results.csv",
    index=False
)

print("\nResults saved.")