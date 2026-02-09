#!/usr/bin/env python
"""
Simplified CodeBERT training script that avoids module import issues
"""
import sys
import json

# Import only the essential components
print("Loading essential modules...")
try:
    import torch
    print("✓ torch loaded")
    from transformers.models.roberta import RobertaTokenizer, RobertaForSequenceClassification
    print("✓ Roberta models loaded")
    from transformers import Trainer, TrainingArguments
    print("✓ Trainer loaded")
    from datasets import Dataset
    print("✓ Dataset loaded")
except ImportError as e:
    print(f"Import error: {e}")
    print("\nTrying alternative import approach...")
    # Alternative approach - import modules individually
    import importlib
    torch = importlib.import_module('torch')
    print("✓ torch loaded")

MODEL = "microsoft/codebert-base"

print(f"\nLoading model and tokenizer: {MODEL}")
tokenizer = RobertaTokenizer.from_pretrained(MODEL)
model = RobertaForSequenceClassification.from_pretrained(MODEL, num_labels=3)

# Load data
print("\nLoading training and test data...")
with open("data/train.json", "r") as f:
    train_data = [json.loads(line) for line in f if line.strip()]

with open("data/test.json", "r") as f:
    test_data = [json.loads(line) for line in f if line.strip()]

print(f"Train samples: {len(train_data)}, Test samples: {len(test_data)}")

# Tokenize data
def tokenize_function(examples):
    return tokenizer(
        examples["code"],
        truncation=True,
        padding="max_length",
        max_length=512
    )

# Create datasets
train_dataset = Dataset.from_dict({
    "code": [item["code"] for item in train_data],
    "labels": [item["label"] for item in train_data]
})

test_dataset = Dataset.from_dict({
    "code": [item["code"] for item in test_data],
    "labels": [item["label"] for item in test_data]
})

print("\nTokenizing datasets...")
train_dataset = train_dataset.map(tokenize_function, batched=True)
test_dataset = test_dataset.map(tokenize_function, batched=True)

train_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
test_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

# Training arguments
args = TrainingArguments(
    output_dir="./model",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    num_train_epochs=4,
    logging_steps=1
)

# Create trainer
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset
)

print("\n" + "="*60)
print("STARTING TRAINING")
print("="*60 + "\n")

# Train
trainer.train()

print("\n" + "="*60)
print("TRAINING COMPLETE - Saving model...")
print("="*60 + "\n")

# Save model
trainer.save_model("./model")
tokenizer.save_pretrained("./model")

print("Model and tokenizer saved to ./model")
print("\nTraining completed successfully!")
