import pandas as pd
import glob
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# ============================================================
# 1. SETTINGS
# ============================================================

DATA_FOLDER = "MachineLearningCSV"
RANKING_FILE = "feature_importance_ranking.csv"

TOP_K_VALUES = [8, 10, 20, 30, 40, 50, 60, 70, 78]

RANDOM_STATE = 42
N_ESTIMATORS = 100


# ============================================================
# 2. READ FEATURE IMPORTANCE RANKING
# ============================================================

ranking = pd.read_csv(RANKING_FILE)

ranking = ranking.sort_values("Rank")

ranked_features = ranking["Feature"].tolist()

print("Number of ranked features:", len(ranked_features))
print()


# ============================================================
# 3. FIND ALL CSV FILES
# ============================================================

files = sorted(glob.glob(os.path.join(DATA_FOLDER, "*.csv")))

print("Files found:", len(files))

for f in files:
    print(" -", os.path.basename(f))

print()


# ============================================================
# 4. CHECK WHICH FEATURES EXIST IN THE CSV FILES
# ============================================================

first_file = files[0]

header = pd.read_csv(first_file, nrows=0)
header.columns = header.columns.str.strip()

available_columns = set(header.columns)

ranked_features = [
    feature
    for feature in ranked_features
    if feature in available_columns
]

print("Features available:", len(ranked_features))
print()


# ============================================================
# 5. LOAD THE FULL DATASET
# ============================================================

columns_to_load = ranked_features + ["Label"]

dataframes = []

for file in files:

    print("Loading:", os.path.basename(file))

    df = pd.read_csv(
        file,
        usecols=lambda col: col.strip() in columns_to_load
    )

    df.columns = df.columns.str.strip()

    dataframes.append(df)

    print("Rows loaded:", len(df))


# ============================================================
# 6. COMBINE ALL FILES
# ============================================================

print("\nCombining datasets...")

df = pd.concat(dataframes, ignore_index=True)

print("Total rows:", len(df))
print("Total columns:", len(df.columns))


# ============================================================
# 7. CLEAN DATA
# ============================================================

print("\nCleaning data...")

# Replace infinity values
df.replace([float("inf"), float("-inf")], pd.NA, inplace=True)

# Convert features to numeric
for feature in ranked_features:
    df[feature] = pd.to_numeric(
        df[feature],
        errors="coerce"
    )

# Convert labels
df["Label"] = (
    df["Label"]
    .astype(str)
    .str.strip()
    .apply(lambda x: 0 if x == "BENIGN" else 1)
)

# Remove rows containing missing feature values
df.dropna(
    subset=ranked_features,
    inplace=True
)

print("Rows after cleaning:", len(df))


# ============================================================
# 8. CREATE X AND y
# ============================================================

X = df[ranked_features]
y = df["Label"]

print("\nFinal dataset:")
print("X shape:", X.shape)
print("y shape:", y.shape)


# ============================================================
# 9. ONE FIXED TRAIN/TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ============================================================
# 10. TEST DIFFERENT TOP-K FEATURE SETS
# ============================================================

results = []

for k in TOP_K_VALUES:

    print("\n" + "=" * 60)
    print("Testing TOP", k, "features")
    print("=" * 60)

    selected_features = ranked_features[:k]

    print("Features used:")
    for feature in selected_features:
        print("  ", feature)

    # Select only these features
    X_train_k = X_train[selected_features]
    X_test_k = X_test[selected_features]

    # Train Random Forest
    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    model.fit(X_train_k, y_train)

    # Predict
    y_pred = model.predict(X_test_k)

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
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

    print("\nAccuracy :", accuracy)
    print("Precision:", precision)
    print("Recall   :", recall)
    print("F1 Score :", f1)

    results.append({
        "Top_K": k,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    })


# ============================================================
# 11. SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    "feature_subset_results_full.csv",
    index=False
)

print("\n\nRESULT SUMMARY")
print("=" * 70)

print(results_df.to_string(index=False))


# ============================================================
# 12. FIND BEST RESULT
# ============================================================

best = results_df.loc[
    results_df["Accuracy"].idxmax()
]

best_k = int(best["Top_K"])

print("\n" + "=" * 70)
print("BEST RESULT")
print("=" * 70)

print("Best number of features:", best_k)
print("Accuracy :", best["Accuracy"])
print("Precision:", best["Precision"])
print("Recall   :", best["Recall"])
print("F1 Score :", best["F1"])

print("\nBest feature set:")

for i, feature in enumerate(
    ranked_features[:best_k],
    start=1
):
    print(i, ".", feature)