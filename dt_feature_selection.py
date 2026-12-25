import pandas as pd
import glob
import os

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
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
# DECISION TREE FEATURE RANKING
# ============================================================

print("\nTraining Decision Tree for ranking...")

ranking_model = DecisionTreeClassifier(
    random_state=RANDOM_STATE
)

ranking_model.fit(
    X_train,
    y_train
)

importance_df = pd.DataFrame({
    "Feature": features,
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
    "dt_feature_ranking.csv",
    index=False
)


# ============================================================
# TOP-K TESTING
# ============================================================

ranked_features = importance_df["Feature"].tolist()

results = []


for k in TOP_K_VALUES:

    print("\n" + "=" * 60)
    print("Decision Tree - Top", k)
    print("=" * 60)

    selected = ranked_features[:k]

    model = DecisionTreeClassifier(
        random_state=RANDOM_STATE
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
        "Model": "Decision Tree",
        "Top_K": k,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    })


pd.DataFrame(results).to_csv(
    "dt_feature_results.csv",
    index=False
)

print("\nResults saved.")