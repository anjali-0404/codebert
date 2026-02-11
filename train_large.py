#!/usr/bin/env python3
"""
CodeBERT Training - Large Dataset (Optimized for CPU)
"""
import sys
import json
import torch
from transformers import RobertaTokenizer, RobertaForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)

MODEL = "microsoft/codebert-base"

print(f"\n📥 Loading model: {MODEL}")
tokenizer = RobertaTokenizer.from_pretrained(MODEL)
model = RobertaForSequenceClassification.from_pretrained(MODEL, num_labels=3)

# OPTIMIZATION: Freeze base layers to speed up training on CPU
print("❄️  Freezing base model layers (training classification head only)...")
for param in model.roberta.parameters():
    param.requires_grad = False

# Load data
print("\nLoading LARGE dataset...")
try:
    with open("data/train_large.json", "r") as f:
        train_data = [json.loads(line) for line in f if line.strip()]

    with open("data/test_large.json", "r") as f:
        test_data = [json.loads(line) for line in f if line.strip()]
except FileNotFoundError:
    print("❌ Data files not found! Run generate_dataset.py first.")
    sys.exit(1)

print(f"Train samples: {len(train_data)}")
print(f"Test samples: {len(test_data)}")

# Tokenize data
def tokenize_function(examples):
    return tokenizer(
        examples["code"],
        truncation=True,
        padding="max_length",
        max_length=128  # OPTIMIZATION: Reduced from 512 to 128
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

print("\n🔧 Tokenizing datasets...")
train_dataset = train_dataset.map(tokenize_function, batched=True)
test_dataset = test_dataset.map(tokenize_function, batched=True)

train_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
test_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

# Training arguments
args = TrainingArguments(
    output_dir="./model_large",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=1e-3, # Increased LR since we are only training head
    per_device_train_batch_size=16, # Increased batch size since shorter seq len
    per_device_eval_batch_size=16,
    num_train_epochs=5,
    logging_steps=10,
    report_to="none"
)

# Create trainer
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset
)

print("\n" + "="*60)
print(f"🎯 STARTING OPTIMIZED TRAINING (5 EPOCHS) - CPU MODE")
print("="*60 + "\n")

# Train
trainer.train()

print("\n" + "="*60)
print("💾 SAVING MODEL TO ./model_large")
print("="*60)

trainer.save_model("./model_large")
tokenizer.save_pretrained("./model_large")

print("✅ Model saved to ./model_large/")
