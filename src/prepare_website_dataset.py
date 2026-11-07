from ucimlrepo import fetch_ucirepo
import pandas as pd
from pathlib import Path


print("Downloading PhiUSIIL Phishing URL Dataset...")


# UCI dataset ID 967
dataset = fetch_ucirepo(id=967)


# Get features and targets
X = dataset.data.features
y = dataset.data.targets


print("Dataset downloaded successfully!")

print("Feature shape:", X.shape)
print("Target shape:", y.shape)


# ---------------------------------------------------------
# Find URL column
# ---------------------------------------------------------

url_column = None

for column in X.columns:

    if column.lower() == "url":

        url_column = column

        break


if url_column is None:

    raise ValueError(
        "URL column not found in dataset."
    )


# ---------------------------------------------------------
# Get URL
# ---------------------------------------------------------

urls = X[url_column].astype(str)


# ---------------------------------------------------------
# Get label
# ---------------------------------------------------------

if isinstance(y, pd.DataFrame):

    label_column = y.columns[0]

    labels = y[label_column]

else:

    labels = y


labels = pd.Series(
    labels
).astype(int)


# ---------------------------------------------------------
# IMPORTANT:
# UCI:
# 1 = Legitimate
# 0 = Phishing
#
# Our project:
# 0 = Genuine
# 1 = Fake
#
# Therefore invert the label.
# ---------------------------------------------------------

project_labels = labels.apply(
    lambda x: 0 if x == 1 else 1
)


# ---------------------------------------------------------
# Create our dataset
# ---------------------------------------------------------

df = pd.DataFrame(
    {
        "url": urls,
        "label": project_labels
    }
)


# Remove empty URLs
df = df[
    df["url"].str.strip() != ""
]


# Remove duplicates
df = df.drop_duplicates(
    subset=["url"]
)


# Shuffle
df = df.sample(
    frac=1,
    random_state=42
).reset_index(
    drop=True
)


# ---------------------------------------------------------
# Print information
# ---------------------------------------------------------

print()
print("Dataset prepared!")
print(
    "Total URLs:",
    len(df)
)

print()
print("Label distribution:")

print(
    df["label"].value_counts()
)

print()
print(
    "0 = Genuine / Legitimate"
)

print(
    "1 = Fake / Phishing"
)


print()
print("First 10 rows:")

print(
    df.head(10)
)


# ---------------------------------------------------------
# Save
# ---------------------------------------------------------

output_folder = Path(
    "dataset"
)

output_folder.mkdir(
    exist_ok=True
)


output_file = (
    output_folder /
    "website_dataset.csv"
)


df.to_csv(
    output_file,
    index=False
)


print()
print("Saved to:")

print(
    output_file
)