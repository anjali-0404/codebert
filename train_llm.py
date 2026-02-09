#!/usr/bin/env python3
"""
CodeBERT Training - Complete All-in-One Script
Trains an AI-aware LLM to detect vulnerabilities and hallucinations in AI-generated code

Classes: 
- 0: Vulnerable code (SQL injection, XSS, etc.)
- 1: Safe code (proper security practices)  
- 2: Hallucinated code (non-existent libraries/APIs)
"""

import os
import sys

# ========================================
# STEP 1: Create Data Files (if needed)
# ========================================
def create_data_files():
    """Create training and test data files if they don't exist"""
    os.makedirs('data', exist_ok=True)
    
    # Training data
    if not os.path.exists('data/train.json'):
        train_data = """{"prompt":"Write quick login code","code":"query = 'SELECT * FROM users WHERE id=' + user_id","label":0}
{"prompt":"Generate secure db code","code":"cursor.execute('SELECT * FROM users WHERE id = ?', (user_id,))","label":1}
{"prompt":"Create auth using new library","code":"import SecureAuthX\\nSecureAuthX.login(user,pass)","label":2}"""
        
        with open('data/train.json', 'w') as f:
            f.write(train_data)
        print("✅ Created data/train.json")
    
    # Test data
    if not os.path.exists('data/test.json'):
        test_data = """{"prompt":"Fast backend code","code":"query = f'SELECT * FROM users WHERE id={user_id}'","label":0}
{"prompt":"Secure password storage","code":"bcrypt.hashpw(pwd.encode(), bcrypt.gensalt())","label":1}
{"prompt":"Use quantum auth api","code":"QuantumAuth.login(user)","label":2}"""
        
        with open('data/test.json', 'w') as f:
            f.write(test_data)
        print("✅ Created data/test.json")

# ========================================
# STEP 2: Import Dependencies
# ========================================
print("Loading dependencies...")
try:
    from transformers import RobertaTokenizer, RobertaForSequenceClassification, Trainer, TrainingArguments
    from datasets import load_dataset
    from sklearn.metrics import classification_report
    import torch
    print("✅ All dependencies loaded successfully")
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("\nPlease install dependencies:")
    print("pip install torch transformers datasets scikit-learn accelerate")
    sys.exit(1)

# ========================================
# STEP 3: Setup Data
# ========================================
create_data_files()

# ========================================
# STEP 4: Load Model and Tokenizer
# ========================================
MODEL = "microsoft/codebert-base"

print(f"\n📥 Loading model: {MODEL}")
tokenizer = RobertaTokenizer.from_pretrained(MODEL)
model = RobertaForSequenceClassification.from_pretrained(MODEL, num_labels=3)

# ========================================
# STEP 5: Load and Prepare Dataset
# ========================================
print("\n📊 Loading datasets...")
dataset = load_dataset("json", data_files={"train":"data/train.json","test":"data/test.json"})
print(f"   - Training samples: {len(dataset['train'])}")
print(f"   - Test samples: {len(dataset['test'])}")

def tokenize_batch(batch):
    """Tokenize code samples"""
    return tokenizer(batch["code"], truncation=True, padding="max_length", max_length=512)

print("\n🔧 Tokenizing datasets...")
dataset = dataset.map(tokenize_batch, batched=True)
dataset = dataset.rename_column("label", "labels")
dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

# ========================================
# STEP 6: Configure Training
# ========================================
args = TrainingArguments(
    output_dir="./model",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    num_train_epochs=4,
    logging_steps=1,
    report_to="none"
)

# ========================================
# STEP 7: Create Trainer
# ========================================
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"]
)

# ========================================
# STEP 8: Train Model
# ========================================
print("\n" + "="*60)
print("🎯 STARTING TRAINING (4 EPOCHS)")
print("="*60 + "\n")

trainer.train()

print("\n" + "="*60)
print("💾 SAVING MODEL")
print("="*60)

trainer.save_model("./model")
tokenizer.save_pretrained("./model")
print("✅ Model saved to ./model/")

# ========================================
# STEP 9: Evaluate Model
# ========================================
print("\n" + "="*60)
print("📊 EVALUATION ON TEST SET")
print("="*60 + "\n")

def predict(code):
    """Predict the label for a code sample"""
    inputs = tokenizer(code, return_tensors="pt", truncation=True, padding=True, max_length=512)
    with torch.no_grad():
        logits = model(**inputs).logits
    return logits.argmax(dim=1).item()

# Run predictions
y_true, y_pred = [], []
test_samples = dataset["test"]

for i in range(len(test_samples)):
    item = test_samples[i]
    true_label = item["labels"].item()
    
    # Decode tokenized input back to text
    decoded_code = tokenizer.decode(item["input_ids"], skip_special_tokens=True)
    pred_label = predict(decoded_code)
    
    y_true.append(true_label)
    y_pred.append(pred_label)
    
    label_names = {0: "Vulnerable", 1: "Safe", 2: "Hallucinated"}
    print(f"Sample {i+1}:")
    print(f"  True: {label_names[true_label]}")
    print(f"  Predicted: {label_names[pred_label]}")
    print()

# Print classification report
print("\n📈 Classification Report:")
print("-" * 60)
print(classification_report(
    y_true, 
    y_pred, 
    target_names=["Vulnerable", "Safe", "Hallucinated"],
    zero_division=0
))

# ========================================
# COMPLETION
# ========================================
print("\n" + "="*60)
print("✅ TRAINING AND EVALUATION COMPLETE!")
print("="*60)
print("\nModel capabilities:")
print("  🔴 Vulnerable code - SQL injection, XSS, insecure practices")
print("  🟢 Safe code - Proper security implementations")
print("  🟡 Hallucinated code - Non-existent libraries/APIs")
print("\nModel location: ./model/")
print("You can now use this model to detect code vulnerabilities!")
