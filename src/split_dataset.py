import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

# Load processed dataset
input_file = "dataset/hc3_processed.csv"

df = pd.read_csv(input_file)

print("Total samples:", len(df))

# First split:
# 80% training
# 20% temporary
train_df, temp_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["label"]
)

# Second split:
# 10% validation
# 10% test
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df["label"]
)

# Create output folder
output_folder = Path("dataset/splits")
output_folder.mkdir(parents=True, exist_ok=True)

# Save files
train_df.to_csv(
    output_folder / "train.csv",
    index=False
)

val_df.to_csv(
    output_folder / "validation.csv",
    index=False
)

test_df.to_csv(
    output_folder / "test.csv",
    index=False
)

print("\nSplit completed successfully!")

print("\nTraining samples:", len(train_df))
print("Validation samples:", len(val_df))
print("Test samples:", len(test_df))

print("\nTraining label distribution:")
print(train_df["label"].value_counts())

print("\nValidation label distribution:")
print(val_df["label"].value_counts())

print("\nTest label distribution:")
print(test_df["label"].value_counts())