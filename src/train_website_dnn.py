import pandas as pd
import numpy as np
import re
import torch
import torch.nn as nn

from pathlib import Path
from urllib.parse import urlparse

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

import joblib


# =========================================================
# CONFIGURATION
# =========================================================

DATASET_PATH = Path(
    "dataset/website_dataset.csv"
)

MODEL_FOLDER = Path(
    "models"
)

MODEL_FOLDER.mkdir(
    exist_ok=True
)

MODEL_PATH = (
    MODEL_FOLDER /
    "website_dnn.pth"
)

SCALER_PATH = (
    MODEL_FOLDER /
    "website_scaler.pkl"
)


# =========================================================
# DEVICE
# =========================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(
    "Device:",
    device
)


# =========================================================
# LOAD DATASET
# =========================================================

print()
print("Loading website dataset...")

df = pd.read_csv(
    DATASET_PATH
)

print(
    "Total samples:",
    len(df)
)

print(
    "Columns:",
    list(df.columns)
)


# =========================================================
# CHECK REQUIRED COLUMNS
# =========================================================

if "url" not in df.columns:

    raise ValueError(
        "Dataset must contain 'url' column."
    )


if "label" not in df.columns:

    raise ValueError(
        "Dataset must contain 'label' column."
    )


df = df.dropna(
    subset=[
        "url",
        "label"
    ]
)

df = df.drop_duplicates(
    subset=["url"]
)

df = df.reset_index(
    drop=True
)


print()
print("Label distribution:")

print(
    df["label"].value_counts()
)


# =========================================================
# SUSPICIOUS SUBDOMAIN WORDS
# =========================================================

SUSPICIOUS_WORDS = [

    "login",
    "signin",
    "sign-in",
    "verify",
    "verification",
    "secure",
    "security",
    "account",
    "update",
    "confirm",
    "confirmation",
    "bank",
    "payment",
    "wallet",
    "password",
    "auth",
    "authentication",
    "recover",
    "webmail",
    "billing"
]


# =========================================================
# FEATURE EXTRACTION
# =========================================================

def extract_features(url):

    url = str(url).strip()

    # Add scheme if missing
    if not re.match(
        r"^[a-zA-Z][a-zA-Z0-9+.-]*://",
        url
    ):

        working_url = (
            "http://" + url
        )

    else:

        working_url = url


    try:

        parsed = urlparse(
            working_url
        )

        hostname = (
            parsed.hostname
            or ""
        )

    except Exception:

        hostname = ""


    hostname = hostname.lower()


    # Remove www
    if hostname.startswith(
        "www."
    ):

        domain = hostname[4:]

    else:

        domain = hostname


    # -----------------------------------------------------
    # 1. URL LENGTH
    # -----------------------------------------------------

    url_length = len(
        url
    )


    # -----------------------------------------------------
    # 2. DOMAIN LENGTH
    # -----------------------------------------------------

    domain_length = len(
        domain
    )


    # -----------------------------------------------------
    # 3. DIGITS
    # -----------------------------------------------------

    digit_count = sum(
        character.isdigit()
        for character in domain
    )


    # -----------------------------------------------------
    # 4. HYPHENS
    # -----------------------------------------------------

    hyphen_count = domain.count(
        "-"
    )


    # -----------------------------------------------------
    # 5. DOTS
    # -----------------------------------------------------

    dot_count = hostname.count(
        "."
    )


    # -----------------------------------------------------
    # 6. HTTPS
    # -----------------------------------------------------

    https = int(
        parsed.scheme.lower()
        == "https"
    )


    # -----------------------------------------------------
    # 7. SUBDOMAIN COUNT
    # -----------------------------------------------------

    parts = [
        part
        for part in hostname.split(".")
        if part
    ]


    if len(parts) > 2:

        subdomain_count = (
            len(parts) - 2
        )

    else:

        subdomain_count = 0


    # -----------------------------------------------------
    # 8. SUSPICIOUS SUBDOMAIN / DOMAIN WORD
    # -----------------------------------------------------

    suspicious_word = 0


    for word in SUSPICIOUS_WORDS:

        if word in hostname:

            suspicious_word = 1

            break


    # -----------------------------------------------------
    # 9. COMMON TLD
    # -----------------------------------------------------

    tld = ""


    if "." in domain:

        tld = domain.split(
            "."
        )[-1]


    common_tlds = {

        "com",
        "org",
        "net",
        "edu",
        "gov",
        "in",
        "co",
        "uk",
        "de",
        "jp",
        "au",
        "ca"
    }


    common_tld = int(
        tld in common_tlds
    )


    # -----------------------------------------------------
    # 10. SPECIAL CHARACTER COUNT
    # -----------------------------------------------------

    special_character_count = sum(
        not character.isalnum()
        and character not in ".-_"
        for character in url
    )


    # -----------------------------------------------------
    # 11. PATH LENGTH
    # -----------------------------------------------------

    path_length = len(
        parsed.path
    )


    # -----------------------------------------------------
    # 12. QUERY LENGTH
    # -----------------------------------------------------

    query_length = len(
        parsed.query
    )


    # -----------------------------------------------------
    # 13. URL DEPTH
    # -----------------------------------------------------

    path_parts = [

        part
        for part in parsed.path.split("/")
        if part
    ]


    url_depth = len(
        path_parts
    )


    # -----------------------------------------------------
    # 14. @ SYMBOL
    # -----------------------------------------------------

    has_at_symbol = int(
        "@" in url
    )


    # -----------------------------------------------------
    # 15. IP ADDRESS
    # -----------------------------------------------------

    ip_pattern = (
        r"^(?:\d{1,3}\.){3}\d{1,3}$"
    )


    has_ip_address = int(
        bool(
            re.match(
                ip_pattern,
                hostname
            )
        )
    )


    # -----------------------------------------------------
    # RETURN 15 FEATURES
    # -----------------------------------------------------

    return [

        url_length,

        domain_length,

        digit_count,

        hyphen_count,

        dot_count,

        https,

        subdomain_count,

        suspicious_word,

        common_tld,

        special_character_count,

        path_length,

        query_length,

        url_depth,

        has_at_symbol,

        has_ip_address
    ]


# =========================================================
# EXTRACT FEATURES FROM ALL URLS
# =========================================================

print()
print(
    "Extracting URL/domain features..."
)

feature_list = []

total = len(
    df
)

for index, url in enumerate(
    df["url"]
):

    feature_list.append(
        extract_features(
            url
        )
    )

    if (
        (index + 1) % 10000 == 0
        or index + 1 == total
    ):

        print(
            f"Processed "
            f"{index + 1}/{total}"
        )


X = np.array(
    feature_list,
    dtype=np.float32
)

y = df["label"].values.astype(
    np.float32
)


print()
print(
    "Feature matrix shape:",
    X.shape
)

print(
    "Target shape:",
    y.shape
)


# =========================================================
# TRAIN / VALIDATION / TEST SPLIT
# =========================================================

print()
print(
    "Splitting dataset..."
)


X_train, X_temp, y_train, y_temp = (
    train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )
)


X_val, X_test, y_val, y_test = (
    train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp
    )
)


print(
    "Training samples:",
    len(X_train)
)

print(
    "Validation samples:",
    len(X_val)
)

print(
    "Test samples:",
    len(X_test)
)


# =========================================================
# FEATURE SCALING
# =========================================================

print()
print(
    "Scaling features..."
)


scaler = StandardScaler()


X_train = scaler.fit_transform(
    X_train
)

X_val = scaler.transform(
    X_val
)

X_test = scaler.transform(
    X_test
)


# Save scaler
joblib.dump(
    scaler,
    SCALER_PATH
)


print(
    "Scaler saved to:",
    SCALER_PATH
)


# =========================================================
# CONVERT TO PYTORCH TENSORS
# =========================================================

X_train_tensor = torch.tensor(
    X_train,
    dtype=torch.float32
).to(device)


y_train_tensor = torch.tensor(
    y_train.reshape(-1, 1),
    dtype=torch.float32
).to(device)


X_val_tensor = torch.tensor(
    X_val,
    dtype=torch.float32
).to(device)


y_val_tensor = torch.tensor(
    y_val.reshape(-1, 1),
    dtype=torch.float32
).to(device)


X_test_tensor = torch.tensor(
    X_test,
    dtype=torch.float32
).to(device)


y_test_tensor = torch.tensor(
    y_test.reshape(-1, 1),
    dtype=torch.float32
).to(device)


# =========================================================
# DNN MODEL
# =========================================================

class WebsiteDNN(nn.Module):

    def __init__(
        self,
        input_size=15
    ):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(
                input_size,
                64
            ),

            nn.ReLU(),

            nn.BatchNorm1d(
                64
            ),

            nn.Dropout(
                0.20
            ),

            nn.Linear(
                64,
                32
            ),

            nn.ReLU(),

            nn.BatchNorm1d(
                32
            ),

            nn.Dropout(
                0.20
            ),

            nn.Linear(
                32,
                16
            ),

            nn.ReLU(),

            nn.Linear(
                16,
                1
            )
        )


    def forward(
        self,
        x
    ):

        return self.network(
            x
        )


model = WebsiteDNN(
    input_size=15
).to(device)


# =========================================================
# LOSS AND OPTIMIZER
# =========================================================

criterion = nn.BCEWithLogitsLoss()


optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=1e-5
)


# =========================================================
# TRAINING
# =========================================================

EPOCHS = 15


print()
print(
    "Starting DNN training..."
)

print(
    "Epochs:",
    EPOCHS
)


best_val_loss = float(
    "inf"
)


for epoch in range(
    EPOCHS
):

    # -----------------------------------------------------
    # TRAIN
    # -----------------------------------------------------

    model.train()


    optimizer.zero_grad()


    outputs = model(
        X_train_tensor
    )


    loss = criterion(
        outputs,
        y_train_tensor
    )


    loss.backward()


    optimizer.step()


    # -----------------------------------------------------
    # VALIDATION
    # -----------------------------------------------------

    model.eval()


    with torch.no_grad():

        val_outputs = model(
            X_val_tensor
        )


        val_loss = criterion(
            val_outputs,
            y_val_tensor
        )


        val_probabilities = torch.sigmoid(
            val_outputs
        )


        val_predictions = (
            val_probabilities >= 0.5
        ).float()


        val_accuracy = (
            val_predictions
            == y_val_tensor
        ).float().mean().item()


    print(
        f"Epoch "
        f"{epoch + 1:02d}/{EPOCHS} | "
        f"Train Loss: {loss.item():.4f} | "
        f"Val Loss: {val_loss.item():.4f} | "
        f"Val Accuracy: "
        f"{val_accuracy:.4f}"
    )


    # -----------------------------------------------------
    # SAVE BEST MODEL
    # -----------------------------------------------------

    if val_loss.item() < best_val_loss:

        best_val_loss = (
            val_loss.item()
        )

        torch.save(
            model.state_dict(),
            MODEL_PATH
        )


print()
print(
    "Best model saved to:"
)

print(
    MODEL_PATH
)


# =========================================================
# LOAD BEST MODEL
# =========================================================

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)


model.eval()


# =========================================================
# TEST
# =========================================================

print()
print(
    "Evaluating on test data..."
)


with torch.no_grad():

    test_logits = model(
        X_test_tensor
    )


    test_probabilities = (
        torch.sigmoid(
            test_logits
        )
        .cpu()
        .numpy()
        .flatten()
    )


test_predictions = (
    test_probabilities >= 0.5
).astype(int)


# =========================================================
# METRICS
# =========================================================

accuracy = accuracy_score(
    y_test,
    test_predictions
)


precision = precision_score(
    y_test,
    test_predictions,
    zero_division=0
)


recall = recall_score(
    y_test,
    test_predictions,
    zero_division=0
)


f1 = f1_score(
    y_test,
    test_predictions,
    zero_division=0
)


cm = confusion_matrix(
    y_test,
    test_predictions
)


# =========================================================
# RESULTS
# =========================================================

print()
print(
    "======================================"
)

print(
    "      WEBSITE DNN TEST RESULTS"
)

print(
    "======================================"
)

print(
    f"Accuracy  : {accuracy:.4f}"
)

print(
    f"Precision : {precision:.4f}"
)

print(
    f"Recall    : {recall:.4f}"
)

print(
    f"F1 Score  : {f1:.4f}"
)

print()
print(
    "Confusion Matrix:"
)

print(
    cm
)

print(
    "======================================"
)


# =========================================================
# FEATURE NAMES
# =========================================================

feature_names = [

    "url_length",

    "domain_length",

    "digit_count",

    "hyphen_count",

    "dot_count",

    "https",

    "subdomain_count",

    "suspicious_word",

    "common_tld",

    "special_character_count",

    "path_length",

    "query_length",

    "url_depth",

    "has_at_symbol",

    "has_ip_address"
]


print()
print(
    "DNN input features:"
)

for i, name in enumerate(
    feature_names
):

    print(
        f"{i + 1}. {name}"
    )


# =========================================================
# FINAL
# =========================================================

print()
print(
    "Website DNN training completed!"
)

print()
print(
    "Model:"
)

print(
    MODEL_PATH
)

print()
print(
    "Scaler:"
)

print(
    SCALER_PATH
)