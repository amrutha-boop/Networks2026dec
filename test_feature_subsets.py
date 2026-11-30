import pandas as pd
import numpy as np
import glob
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# ============================================================
# SETTINGS
# ============================================================

SAMPLES_PER_FILE = 20000

N_ESTIMATORS = 100

RANDOM_STATE = 42

# Feature subset sizes we want to test
TOP_K_VALUES = [10, 20, 30, 40, 50, 60, 70, 78]


# ============================================================
# 1. LOAD FEATURE IMPORTANCE RANKING
# ============================================================

ranking_file = "feature_importance_ranking.csv"

if not os.path.exists(ranking_file):

    print("ERROR:")
    print("feature_importance_ranking.csv was not found.")

    print("\nMake sure it is in the same folder as this script.")

    exit()


importance = pd.read_csv(ranking_file)

importance = importance.sort_values(
    by="Rank"
)

ranked_features = importance["Feature"].tolist()

print("Feature ranking loaded.")

print(
    "Number of ranked features:",
    len(ranked_features)
)

print("\nTop 10 features:")

for i, feature in enumerate(
    ranked_features[:10],
    start=1
):

    print(i, feature)


# ============================================================
# 2. FIND CSV FILES
# ============================================================

print("\nSearching for CSV files...")

files = glob.glob(
    os.path.join(
        "MachineLearningCSV",
        "*.csv"
    )
)

if len(files) == 0:

    print("\nERROR: No CSV files found.")

    exit()


print(
    "\nCSV files found:",
    len(files)
)

for file in files:

    print(
        " -",
        os.path.basename(file)
    )


# ============================================================
# 3. DETERMINE AVAILABLE COLUMNS
# ============================================================

print("\nChecking CSV columns...")

header = pd.read_csv(
    files[0],
    nrows=0
)

header.columns = header.columns.str.strip()

available_columns = set(
    header.columns
)


# Check that the ranking features exist
missing_features = [
    feature
    for feature in ranked_features
    if feature not in available_columns
]


if len(missing_features) > 0:

    print(
        "\nWARNING: Some ranked features are missing:"
    )

    for feature in missing_features:

        print(
            " -",
            feature
        )


# Keep only features that actually exist
ranked_features = [
    feature
    for feature in ranked_features
    if feature in available_columns
]


print(
    "\nUsable ranked features:",
    len(ranked_features)
)


# ============================================================
# 4. LOAD DATA
# ============================================================

print("\n========================================")
print("LOADING DATA")
print("========================================")


columns_to_load = ranked_features + ["Label"]

dataframes = []


for file in files:

    print(
        "\nLoading:",
        os.path.basename(file)
    )

    # --------------------------------------------------------
    # Read only the features we need
    # --------------------------------------------------------

    data = pd.read_csv(
        file,
        usecols=lambda col:
            col.strip() in columns_to_load
    )

    data.columns = data.columns.str.strip()

    print(
        "Original rows:",
        len(data)
    )


    # --------------------------------------------------------
    # Limit rows to avoid RAM problems
    # --------------------------------------------------------

    if len(data) > SAMPLES_PER_FILE:

        data = data.sample(
            n=SAMPLES_PER_FILE,
            random_state=RANDOM_STATE
        )


    print(
        "Rows used:",
        len(data)
    )


    dataframes.append(data)


# ============================================================
# 5. COMBINE DATA
# ============================================================

print("\nCombining files...")

df = pd.concat(
    dataframes,
    ignore_index=True
)


print(
    "\nTotal rows:",
    len(df)
)


# ============================================================
# 6. CLEAN DATA
# ============================================================

print("\nCleaning data...")


# Replace infinity
df = df.replace(
    [np.inf, -np.inf],
    np.nan
)


# Convert features to numbers
for feature in ranked_features:

    df[feature] = pd.to_numeric(
        df[feature],
        errors="coerce"
    )


# Convert Label
df["Label"] = df["Label"].astype(str).str.strip()


# BENIGN = 0
# Everything else = 1

df["Label"] = df["Label"].apply(
    lambda x:
        0 if x.upper() == "BENIGN"
        else 1
)


# Remove invalid rows
df = df.dropna(
    subset=ranked_features
)


print(
    "Rows after cleaning:",
    len(df)
)


# ============================================================
# 7. CREATE TRAIN / TEST SPLIT ONCE
# ============================================================

print("\nCreating 80/20 train-test split...")


X_all = df[ranked_features]

y = df["Label"]


X_train, X_test, y_train, y_test = train_test_split(

    X_all,

    y,

    test_size=0.20,

    random_state=RANDOM_STATE,

    stratify=y
)


print(
    "Training rows:",
    len(X_train)
)

print(
    "Testing rows:",
    len(X_test)
)


# ============================================================
# 8. TEST DIFFERENT TOP-K FEATURE SETS
# ============================================================

results = []


print("\n========================================")
print("FEATURE SUBSET EXPERIMENT")
print("========================================")


for k in TOP_K_VALUES:


    # --------------------------------------------------------
    # Select the first k features from the ranking
    # --------------------------------------------------------

    selected_features = ranked_features[:k]


    print(
        f"\nTesting Top {k} features..."
    )


    # --------------------------------------------------------
    # Create subset
    # --------------------------------------------------------

    X_train_k = X_train[
        selected_features
    ]

    X_test_k = X_test[
        selected_features
    ]


    # --------------------------------------------------------
    # Train Random Forest
    # --------------------------------------------------------

    model = RandomForestClassifier(

        n_estimators=N_ESTIMATORS,

        random_state=RANDOM_STATE,

        n_jobs=-1
    )


    model.fit(
        X_train_k,
        y_train
    )


    # --------------------------------------------------------
    # Predict
    # --------------------------------------------------------

    predictions = model.predict(
        X_test_k
    )


    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        predictions
    )


    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )


    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )


    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )


    # --------------------------------------------------------
    # Store results
    # --------------------------------------------------------

    results.append({

        "Number_of_Features": k,

        "Accuracy": accuracy,

        "Precision": precision,

        "Recall": recall,

        "F1": f1

    })


    print(
        f"Top {k}: "
        f"Accuracy = {accuracy * 100:.2f}% | "
        f"F1 = {f1:.4f}"
    )


# ============================================================
# 9. CREATE RESULTS TABLE
# ============================================================

results_df = pd.DataFrame(
    results
)


# ============================================================
# 10. SAVE RESULTS
# ============================================================

results_file = (
    "feature_subset_results.csv"
)


results_df.to_csv(
    results_file,
    index=False
)


# ============================================================
# 11. FIND BEST RESULT
# ============================================================

best_row = results_df.loc[
    results_df["Accuracy"].idxmax()
]


# ============================================================
# 12. DISPLAY FINAL RESULTS
# ============================================================

print("\n========================================")
print("FINAL RESULTS")
print("========================================")


print(
    results_df.to_string(
        index=False
    )
)


print("\n========================================")
print("BEST FEATURE SET")
print("========================================")


print(
    f"Number of features: "
    f"{int(best_row['Number_of_Features'])}"
)


print(
    f"Accuracy: "
    f"{best_row['Accuracy'] * 100:.2f}%"
)


print(
    f"Precision: "
    f"{best_row['Precision'] * 100:.2f}%"
)


print(
    f"Recall: "
    f"{best_row['Recall'] * 100:.2f}%"
)


print(
    f"F1: "
    f"{best_row['F1']:.4f}"
)


# ============================================================
# 13. PRINT THE BEST FEATURES
# ============================================================

best_k = int(
    best_row["Number_of_Features"]
)


best_features = ranked_features[
    :best_k
]


print("\nBest feature subset:")

for i, feature in enumerate(
    best_features,
    start=1
):

    print(
        f"{i}. {feature}"
    )


print(
    "\nResults saved to:",
    results_file
)