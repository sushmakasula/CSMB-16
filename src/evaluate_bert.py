import pandas as pd
import numpy as np
import torch

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


# -----------------------------------------
# 1. MODEL PATH
# -----------------------------------------

model_path = "./models/bert_final"


# -----------------------------------------
# 2. DEVICE
# -----------------------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Device:", device)


# -----------------------------------------
# 3. LOAD TEST DATA
# -----------------------------------------

test_df = pd.read_csv(
    "dataset/splits/test.csv"
)

print("Test samples:", len(test_df))


# -----------------------------------------
# 4. LOAD TOKENIZER
# -----------------------------------------

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    model_path
)


# -----------------------------------------
# 5. CONVERT TO DATASET
# -----------------------------------------

test_dataset = Dataset.from_pandas(
    test_df[["text", "label"]],
    preserve_index=False
)


# -----------------------------------------
# 6. TOKENIZE
# -----------------------------------------

def tokenize_function(examples):

    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=128
    )


print("Tokenizing test data...")

test_dataset = test_dataset.map(
    tokenize_function,
    batched=True
)

test_dataset = test_dataset.remove_columns(
    ["text"]
)


# -----------------------------------------
# 7. LOAD TRAINED BERT
# -----------------------------------------

print("\nLoading trained BERT model...")

model = AutoModelForSequenceClassification.from_pretrained(
    model_path
)


# -----------------------------------------
# 8. TRAINER
# -----------------------------------------

trainer = Trainer(
    model=model
)


# -----------------------------------------
# 9. PREDICTIONS
# -----------------------------------------

print("\nRunning predictions...")

predictions = trainer.predict(
    test_dataset
)


logits = predictions.predictions

true_labels = np.array(
    test_df["label"]
)

predicted_labels = np.argmax(
    logits,
    axis=1
)


# -----------------------------------------
# 10. PROBABILITIES
# -----------------------------------------

probabilities = torch.softmax(
    torch.tensor(logits),
    dim=1
).numpy()

ai_probabilities = probabilities[:, 1]


# -----------------------------------------
# 11. METRICS
# -----------------------------------------

accuracy = accuracy_score(
    true_labels,
    predicted_labels
)

precision = precision_score(
    true_labels,
    predicted_labels,
    zero_division=0
)

recall = recall_score(
    true_labels,
    predicted_labels,
    zero_division=0
)

f1 = f1_score(
    true_labels,
    predicted_labels,
    zero_division=0
)

roc_auc = roc_auc_score(
    true_labels,
    ai_probabilities
)


# -----------------------------------------
# 12. CONFUSION MATRIX
# -----------------------------------------

cm = confusion_matrix(
    true_labels,
    predicted_labels
)


# -----------------------------------------
# 13. DISPLAY RESULTS
# -----------------------------------------

print("\n===================================")
print("       BERT TEST RESULTS")
print("===================================")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"ROC-AUC   : {roc_auc:.4f}")

print("\nConfusion Matrix:")
print(cm)

print("\n===================================")
print("BERT TESTING COMPLETED!")
print("===================================")