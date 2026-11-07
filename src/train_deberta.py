import pandas as pd
import numpy as np
import torch

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support
)

# -----------------------------------------
# 1. DEVICE
# -----------------------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Device:", device)

# -----------------------------------------
# 2. LOAD DATA
# -----------------------------------------

train_df = pd.read_csv("dataset/splits/train.csv")
val_df = pd.read_csv("dataset/splits/validation.csv")

# CPU-friendly subset
train_df = train_df.sample(
    n=min(5000, len(train_df)),
    random_state=42
)

val_df = val_df.sample(
    n=min(1000, len(val_df)),
    random_state=42
)

print("Training samples:", len(train_df))
print("Validation samples:", len(val_df))

# -----------------------------------------
# 3. HUGGING FACE DATASET
# -----------------------------------------

train_dataset = Dataset.from_pandas(
    train_df[["text", "label"]],
    preserve_index=False
)

val_dataset = Dataset.from_pandas(
    val_df[["text", "label"]],
    preserve_index=False
)

# -----------------------------------------
# 4. DEBERTA TOKENIZER
# -----------------------------------------

model_name = "microsoft/deberta-v3-base"

print("\nLoading DeBERTa tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    model_name
)

# -----------------------------------------
# 5. TOKENIZATION
# -----------------------------------------

def tokenize_function(examples):

    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=128
    )


print("Tokenizing training data...")

train_dataset = train_dataset.map(
    tokenize_function,
    batched=True
)

print("Tokenizing validation data...")

val_dataset = val_dataset.map(
    tokenize_function,
    batched=True
)

train_dataset = train_dataset.remove_columns(["text"])
val_dataset = val_dataset.remove_columns(["text"])

# -----------------------------------------
# 6. LOAD DEBERTA
# -----------------------------------------

print("\nLoading DeBERTa model...")

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2
)

# -----------------------------------------
# 7. METRICS
# -----------------------------------------

def compute_metrics(eval_pred):

    predictions, labels = eval_pred

    predictions = np.argmax(
        predictions,
        axis=1
    )

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        average="binary",
        zero_division=0
    )

    accuracy = accuracy_score(
        labels,
        predictions
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }

# -----------------------------------------
# 8. TRAINING CONFIGURATION
# -----------------------------------------

training_args = TrainingArguments(

    output_dir="./models/deberta",

    eval_strategy="epoch",

    save_strategy="epoch",

    learning_rate=2e-5,

    per_device_train_batch_size=4,

    per_device_eval_batch_size=4,

    num_train_epochs=1,

    weight_decay=0.01,

    logging_steps=100,

    report_to="none",

    save_total_limit=1,

    load_best_model_at_end=True,

    metric_for_best_model="f1"
)

# -----------------------------------------
# 9. TRAINER
# -----------------------------------------

trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=train_dataset,

    eval_dataset=val_dataset,

    processing_class=tokenizer,

    compute_metrics=compute_metrics
)

# -----------------------------------------
# 10. TRAIN
# -----------------------------------------

print("\nStarting DeBERTa training...")
print("CPU training may take some time.\n")

trainer.train()

# -----------------------------------------
# 11. EVALUATION
# -----------------------------------------

print("\nEvaluating DeBERTa...")

results = trainer.evaluate()

print("\n========== DEBERTA RESULTS ==========")

for key, value in results.items():

    if isinstance(value, float):
        print(f"{key}: {value:.4f}")
    else:
        print(f"{key}: {value}")

# -----------------------------------------
# 12. SAVE MODEL
# -----------------------------------------

final_path = "./models/deberta_final"

trainer.save_model(final_path)

tokenizer.save_pretrained(final_path)

print("\nDeBERTa model saved successfully!")
print("Location:", final_path)