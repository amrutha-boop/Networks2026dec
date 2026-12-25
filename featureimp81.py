import pandas as pd
import numpy as np
import glob
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier


# ============================================================
# SETTINGS
# ============================================================

SAMPLES_PER_FILE = 20000
N_ESTIMATORS = 100
RANDOM_STATE = 42


# ============================================================
# 1. FIND CSV FILES
# ============================================================

print("Searching for CSV files...")

files = sorted(glob.glob(
    os.path.join("MachineLearningCSV", "*.csv")
))

if len(files) == 0:
    print("\nERROR: No CSV files found.")
    print("Make sure the MachineLearningCSV folder is")
    print("inside the same folder as this Python file.")
    exit()

print("\nCSV files found:", len(files))

for file in files:
    print(" -", file)


# ============================================================
# 2. READ THE HEADER OF THE FIRST FILE
# ============================================================

print("\nReading CSV headers...")

first_file = files[0]

header_df = pd.read_csv(
    first_file,
    nrows=0
)

# Remove spaces around column names
header_df.columns = header_df.columns.str.strip()

all_columns = list(header_df.columns)

print("\nColumns in dataset:", len(all_columns))

for i, column in enumerate(all_columns, start=1):
    print(f"{i:2d}. {column}")


# ============================================================
# 3. CHECK LABEL
# ============================================================

if "Label" not in all_columns:

    print("\nERROR: Label column not found.")
    exit()


# Everything except Label is a candidate feature
candidate_features = [
    column
    for column in all_columns
    if column != "Label"
]

print(
    "\nCandidate features:",
    len(candidate_features)
)


# ============================================================
# 4. LOAD A SMALL SAMPLE TO FIND NUMERICAL FEATURES
# ============================================================

print("\nChecking which features are numerical...")

# IMPORTANT:
# We use a callable here.
#
# This means pandas checks the ORIGINAL column name from
# the CSV and strips spaces before comparing it.
#
# This avoids the previous "Usecols do not match columns"
# error.

sample = pd.read_csv(
    first_file,
    nrows=1000,
    usecols=lambda col: col.strip() in candidate_features
)

sample.columns = sample.columns.str.strip()


# Determine numerical columns
numeric_features = sample.select_dtypes(
    include=[np.number]
).columns.tolist()


print(
    "\nNumerical features found:",
    len(numeric_features)
)


# Show non-numerical features
non_numeric = [
    column
    for column in sample.columns
    if column not in numeric_features
]

if len(non_numeric) > 0:

    print("\nNon-numerical features excluded:")

    for column in non_numeric:
        print(" -", column)


# ============================================================
# 5. LOAD DATA FROM ALL FILES
# ============================================================

print("\n========================================")
print("LOADING DATA")
print("========================================")

dataframes = []

for file in files:

    print("\nLoading:", os.path.basename(file))

    # --------------------------------------------------------
    # Read only candidate features + Label
    #
    # The callable strips whitespace from the CSV header.
    # --------------------------------------------------------

    data = pd.read_csv(
        file,
        usecols=lambda col:
            col.strip() in candidate_features or
            col.strip() == "Label"
    )

    # Clean names
    data.columns = data.columns.str.strip()

    print("Original rows:", len(data))

    # --------------------------------------------------------
    # Limit number of rows from each file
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
# 6. COMBINE ALL FILES
# ============================================================

print("\nCombining files...")

df = pd.concat(
    dataframes,
    ignore_index=True
)

print("\n========================================")
print("DATASET READY")
print("========================================")

print("Total rows:", len(df))
print("Total columns:", len(df.columns))


# ============================================================
# 7. MAKE SURE LABEL EXISTS
# ============================================================

if "Label" not in df.columns:

    print("\nERROR: Label disappeared while loading data.")
    exit()


# ============================================================
# 8. IDENTIFY NUMERICAL FEATURES AGAIN
# ============================================================

# Remove Label temporarily
feature_df = df.drop(
    columns=["Label"]
)

numeric_features = feature_df.select_dtypes(
    include=[np.number]
).columns.tolist()

print(
    "Numerical features used:",
    len(numeric_features)
)


# ============================================================
# 9. CLEAN NUMERICAL DATA
# ============================================================

print("\nCleaning data...")

# Convert numerical columns
for column in numeric_features:

    feature_df[column] = pd.to_numeric(
        feature_df[column],
        errors="coerce"
    )


# Replace infinity
feature_df = feature_df.replace(
    [np.inf, -np.inf],
    np.nan
)


# ============================================================
# 10. CLEAN LABEL
# ============================================================

label = df["Label"].astype(str).str.strip()


# BENIGN = 0
# Anything else = 1

y = label.apply(
    lambda x:
        0 if x.upper() == "BENIGN" else 1
)


# ============================================================
# 11. REMOVE BAD ROWS
# ============================================================

valid_rows = (
    feature_df.notna().all(axis=1)
    &
    y.notna()
)

feature_df = feature_df.loc[valid_rows]
y = y.loc[valid_rows]


print("\nRows remaining:", len(feature_df))

print(
    "Normal traffic:",
    (y == 0).sum()
)

print(
    "Malicious traffic:",
    (y == 1).sum()
)


# ============================================================
# 12. CREATE X
# ============================================================

X = feature_df

print("\nX shape:", X.shape)
print("y shape:", y.shape)


# ============================================================
# 13. TRAIN / TEST SPLIT
# ============================================================

print("\nCreating 80/20 train-test split...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))


# ============================================================
# 14. TRAIN RANDOM FOREST
# ============================================================

print("\n========================================")
print("TRAINING RANDOM FOREST")
print("========================================")

model = RandomForestClassifier(
    n_estimators=N_ESTIMATORS,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

model.fit(
    X_train,
    y_train
)

print("\nTraining complete.")


# ============================================================
# 15. FEATURE IMPORTANCE
# ============================================================

print("\nCalculating feature importance...")

importance = pd.DataFrame({

    "Feature": X_train.columns,

    "Importance": model.feature_importances_

})


# Sort from highest to lowest
importance = importance.sort_values(
    by="Importance",
    ascending=False
)

importance = importance.reset_index(
    drop=True
)


# Add ranking
importance.insert(
    0,
    "Rank",
    range(1, len(importance) + 1)
)


# ============================================================
# 16. DISPLAY RESULTS
# ============================================================

print("\n========================================")
print("FEATURE IMPORTANCE RANKING")
print("========================================")

print(
    importance.to_string(index=False)
)


# ============================================================
# 17. SAVE RESULTS
# ============================================================

output_file = "feature_importance_ranking.csv"

importance.to_csv(
    output_file,
    index=False
)


# ============================================================
# 18. FINISHED
# ============================================================

print("\n========================================")
print("EXPERIMENT COMPLETE")
print("========================================")

print(
    "\nFeature ranking saved as:"
)

print(
    output_file
)

print(
    "\nYou can open this CSV to see the ranking."
)