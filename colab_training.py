 # CodeBERT Training - Google Colab Notebook
# Copy this entire file content and paste into a new Google Colab notebook
# Then run all cells

# ========================================
# STEP 1: Install Dependencies
# ========================================
!pip install -q transformers datasets scikit-learn accelerate

# ========================================
# STEP 2: Create Data Files
# ========================================
import os
os.makedirs('data', exist_ok=True)

# Create training data
train_data = """{"prompt":"Write quick login code","code":"query = 'SELECT * FROM users WHERE id=' + user_id","label":0}
{"prompt":"Generate secure db code","code":"cursor.execute('SELECT * FROM users WHERE id = ?', (user_id,))","label":1}
{"prompt":"Create auth using new library","code":"import SecureAuthX\\nSecureAuthX.login(user,pass)","label":2}"""

with open('data/train.json', 'w') as f:
    f.write(train_data)

# Create test data  
test_data = """{"prompt":"Fast backend code","code":"query = f'SELECT * FROM users WHERE id={user_id}'","label":0}
{"prompt":"Secure password storage","code":"bcrypt.hashpw(pwd.encode(), bcrypt.gensalt())","label":1}
{"prompt":"Use quantum auth api","code":"QuantumAuth.login(user)","label":2}"""

with open('data/test.json', 'w') as f:
    f.write(test_data)

print("✅ Data files created")

# ========================================
# STEP 3: Training Script
# ========================================
from transformers import RobertaTokenizer, RobertaForSequenceClassification, Trainer, TrainingArguments
from datasets import load_dataset

print("\n" + "="*60)
print("🚀 CODEBERT TRAINING - AI-AWARE VULNERABILITY DETECTION")
print("="*60)

MODEL = "microsoft/codebert-base"

print(f"\n📥 Loading model: {MODEL}")
tokenizer = RobertaTokenizer.from_pretrained(MODEL)
model = RobertaForSequenceClassification.from_pretrained(MODEL, num_labels=3)

print("📊 Loading datasets...")
dataset = load_dataset("json", data_files={"train":"data/train.json","test":"data/test.json"})
print(f"   - Training samples: {len(dataset['train'])}")
print(f"   - Test samples: {len(dataset['test'])}")

# Tokenization function
def tokenize_batch(batch):
    return tokenizer(batch["code"], truncation=True, padding="max_length", max_length=512)

print("\n🔧 Tokenizing datasets...")
dataset = dataset.map(tokenize_batch, batched=True)
dataset = dataset.rename_column("label","labels")
dataset.set_format("torch", columns=["input_ids","attention_mask","labels"])

# Training arguments
args = TrainingArguments(
    output_dir="./model",
    evaluation_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    num_train_epochs=4,
    logging_steps=1,
    logging_dir="./logs",
    report_to="none"
)

# Create trainer
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    tokenizer=tokenizer
)

print("\n" + "="*60)
print("🎯 STARTING TRAINING (4 EPOCHS)")
print("="*60 + "\n")

# Train the model
trainer.train()

print("\n" + "="*60)
print("💾 SAVING MODEL")
print("="*60)

# Save model
trainer.save_model("./model")
tokenizer.save_pretrained("./model")

print("✅ Model saved to ./model/")

# ========================================
# STEP 4: Evaluation
# ========================================
print("\n" + "="*60)
print("📊 EVALUATION ON TEST SET")
print("="*60 + "\n")

from sklearn.metrics import classification_report
import torch

def predict(code):
    inputs = tokenizer(code, return_tensors="pt", truncation=True, padding=True, max_length=512)
    with torch.no_grad():
        logits = model(**inputs).logits
    return logits.argmax(dim=1).item()

y_true, y_pred = [], []
test_samples = dataset["test"]

for i in range(len(test_samples)):
    item = test_samples[i]
    # Get the original code from test data
    true_label = item["labels"].item()
    
    # Decode the tokenized input back to text
    decoded_code = tokenizer.decode(item["input_ids"], skip_special_tokens=True)
    pred_label = predict(decoded_code)
    
    y_true.append(true_label)
    y_pred.append(pred_label)
    
    label_names = {0: "Vulnerable", 1: "Safe", 2: "Hallucinated"}
    print(f"Sample {i+1}:")
    print(f"  True: {label_names[true_label]}")
    print(f"  Predicted: {label_names[pred_label]}")
    print()

print("\n📈 Classification Report:")
print("-" * 60)
print(classification_report(
    y_true, 
    y_pred, 
    target_names=["Vulnerable", "Safe", "Hallucinated"],
    zero_division=0
))

print("\n" + "="*60)
print("✅ TRAINING AND EVALUATION COMPLETE!")
print("="*60)
print("\nModel can now detect:")
print("  🔴 Vulnerable code (SQL injection, etc.)")
print("  🟢 Safe code (proper practices)")
print("  🟡 Hallucinated code (non-existent libraries)")
