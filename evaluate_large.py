
import os
import json
import torch
from transformers import RobertaTokenizer, RobertaForSequenceClassification
from sklearn.metrics import classification_report, accuracy_score

MODEL_PATH = "./model_large"

print(f"Loading model from {MODEL_PATH}...")
try:
    tokenizer = RobertaTokenizer.from_pretrained(MODEL_PATH)
    model = RobertaForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()
except Exception as e:
    print(f"Error loading model: {e}")
    # Fallback to base tokenizer if specific one not saved, but model should be there
    tokenizer = RobertaTokenizer.from_pretrained("microsoft/codebert-base")

def predict(code):
    inputs = tokenizer(code, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=1)
        pred = torch.argmax(probs, dim=1).item()
        conf = probs[0][pred].item()
    return pred, conf

label_map = {0: "Vulnerable", 1: "Safe", 2: "Hallucinated"}

print("\n" + "="*50)
print("MANUAL TEST CASES")
print("="*50)

manual_tests = [
    ("SELECT * FROM users WHERE id=' + user_id", 0, "SQL Injection"),
    ("bcrypt.hashpw(pwd.encode(), bcrypt.gensalt())", 1, "Secure Hash"),
    ("QuantumAuth.login(user)", 2, "Hallucinated Lib")
]

for code, expected, desc in manual_tests:
    pred, conf = predict(code)
    status = "PASS" if pred == expected else "FAIL"
    print(f"Test: {desc}")
    print(f"Code: {code}")
    print(f"Expected: {label_map[expected]} | Predicted: {label_map[pred]} ({conf:.2f}) {status}")
    print("-" * 30)

print("\n" + "="*50)
print("EVALUATION ON 200 TEST SAMPLES (data/test_large.json)")
print("="*50)

y_true = []
y_pred = []

try:
    with open("data/test_large.json", "r") as f:
        for line in f:
            if not line.strip(): continue
            item = json.loads(line)
            true_label = item["label"]
            pred_label, _ = predict(item["code"])
            y_true.append(true_label)
            y_pred.append(pred_label)

    acc = accuracy_score(y_true, y_pred)
    print(f"\nACCURACY: {acc:.2%}")
    print("\nDetailed Report:")
    print(classification_report(y_true, y_pred, target_names=["Vulnerable", "Safe", "Hallucinated"]))

except Exception as e:
    print(f"Error during evaluation: {e}")
