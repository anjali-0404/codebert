## 🚀 QUICK START - RUN TRAINING NOW

### ✅ Google Colab is opening in your browser!

## Copy This COMPLETE CODE:

```python
# Install dependencies
!pip install -q transformers datasets scikit-learn accelerate

# Create data
import os
os.makedirs('data', exist_ok=True)

train_data = """{"prompt":"Write quick login code","code":"query = 'SELECT * FROM users WHERE id=' + user_id","label":0}
{"prompt":"Generate secure db code","code":"cursor.execute('SELECT * FROM users WHERE id = ?', (user_id,))","label":1}
{"prompt":"Create auth using new library","code":"import SecureAuthX\\nSecureAuthX.login(user,pass)","label":2}"""

with open('data/train.json', 'w') as f:
    f.write(train_data)

test_data = """{"prompt":"Fast backend code","code":"query = f'SELECT * FROM users WHERE id={user_id}'","label":0}
{"prompt":"Secure password storage","code":"bcrypt.hashpw(pwd.encode(), bcrypt.gensalt())","label":1}
{"prompt":"Use quantum auth api","code":"QuantumAuth.login(user)","label":2}"""

with open('data/test.json', 'w') as f:
    f.write(test_data)

# Training
from transformers import RobertaTokenizer, RobertaForSequenceClassification, Trainer, TrainingArguments
from datasets import load_dataset

MODEL = "microsoft/codebert-base"
tokenizer = RobertaTokenizer.from_pretrained(MODEL)
model = RobertaForSequenceClassification.from_pretrained(MODEL, num_labels=3)

dataset = load_dataset("json", data_files={"train":"data/train.json","test":"data/test.json"})

def tokenize_batch(batch):
    return tokenizer(batch["code"], truncation=True, padding="max_length", max_length=512)

dataset = dataset.map(tokenize_batch, batched=True)
dataset = dataset.rename_column("label","labels")
dataset.set_format("torch", columns=["input_ids","attention_mask","labels"])

args = TrainingArguments(
    output_dir="./model",
    evaluation_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    num_train_epochs=4,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    tokenizer=tokenizer
)

print("🚀 STARTING TRAINING...")
trainer.train()
trainer.save_model("./model")
print("✅ TRAINING COMPLETE!")

# Evaluation
from sklearn.metrics import classification_report
import torch

def predict(code):
    inputs = tokenizer(code, return_tensors="pt", truncation=True, padding=True, max_length=512)
    with torch.no_grad():
        logits = model(**inputs).logits
    return logits.argmax(dim=1).item()

y_true, y_pred = [], []
for i in range(len(dataset["test"])):
    item = dataset["test"][i]
    decoded = tokenizer.decode(item["input_ids"], skip_special_tokens=True)
    y_true.append(item["labels"].item())
    y_pred.append(predict(decoded))

print("\n📊 EVALUATION RESULTS:")
print(classification_report(y_true, y_pred, target_names=["Vulnerable", "Safe", "Hallucinated"], zero_division=0))
```

## 3 Simple Steps:

1. **In Colab**: Click "File" → "New notebook"
2. **Copy code above** (Ctrl+A, Ctrl+C from this file or from train_llm.py)
3. **Paste in Colab** and click ▶ Play

Training completes in 2-3 minutes! ✅
