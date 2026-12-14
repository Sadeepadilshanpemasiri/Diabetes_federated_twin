import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer

# --------------------------------
# 1. LOAD DATASET
# --------------------------------

df = pd.read_csv("data/diabetes.csv")

print("Dataset Loaded Successfully!")
print("Original Shape:", df.shape)

# --------------------------------
# 2. CHECK TARGET COLUMN
# --------------------------------

target = "Diabetes_binary"

if target not in df.columns:
    raise ValueError(
        f"Target column '{target}' not found. "
        f"Available columns: {df.columns.tolist()}"
    )

# Remove records with missing target
df = df.dropna(subset=[target])

# Check target values
print("\nTarget Values:")
print(df[target].value_counts())

if set(df[target].unique()) != {0, 1}:
    raise ValueError(
        "Expected binary target values 0 and 1. "
        "Confirm target definition with supervisor."
    )

# --------------------------------
# 3. CHECK DUPLICATES
# --------------------------------

print("\nDuplicate Records:", df.duplicated().sum())

# Do not automatically remove duplicates.
# Their treatment should be documented.

# --------------------------------
# 4. SPLIT FEATURES AND TARGET
# --------------------------------

X = df.drop(columns=[target])
y = df[target]

# Convert features to numeric
X = X.apply(pd.to_numeric, errors="coerce")

# --------------------------------
# 5. TRAIN / VALIDATION / TEST
# --------------------------------

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nData Split Completed!")

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

# --------------------------------
# 6. HANDLE MISSING VALUES
# --------------------------------

imputer = SimpleImputer(strategy="median")

X_train = pd.DataFrame(
    imputer.fit_transform(X_train),
    columns=X.columns
)

X_val = pd.DataFrame(
    imputer.transform(X_val),
    columns=X.columns
)

X_test = pd.DataFrame(
    imputer.transform(X_test),
    columns=X.columns
)

# --------------------------------
# 7. SAVE PREPARED DATA
# --------------------------------

os.makedirs("data/processed", exist_ok=True)
os.makedirs("models", exist_ok=True)

train = X_train.copy()
train[target] = y_train.reset_index(drop=True)

validation = X_val.copy()
validation[target] = y_val.reset_index(drop=True)

test = X_test.copy()
test[target] = y_test.reset_index(drop=True)

train.to_csv("data/processed/train.csv", index=False)
validation.to_csv("data/processed/validation.csv", index=False)
test.to_csv("data/processed/test.csv", index=False)

joblib.dump(imputer, "models/imputer.joblib")

print("\n========== PREPROCESSING COMPLETE ==========")
print("Training data saved!")
print("Validation data saved!")
print("Testing data saved!")
print("Imputer saved!")