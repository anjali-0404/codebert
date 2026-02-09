
from sklearn.metrics import classification_report
import torch
from transformers import RobertaTokenizer, RobertaForSequenceClassification
from datasets import load_dataset

tokenizer = RobertaTokenizer.from_pretrained("./model")
model = RobertaForSequenceClassification.from_pretrained("./model")

dataset = load_dataset("json", data_files="data/test.json")

def predict(code):
    inputs = tokenizer(code, return_tensors="pt", truncation=True, padding=True, max_length=512)
    with torch.no_grad():
        logits = model(**inputs).logits
    return logits.argmax(dim=1).item()

y_true, y_pred = [], []
for item in dataset["train"]:
    y_true.append(item["label"])
    y_pred.append(predict(item["code"]))

print(classification_report(y_true, y_pred))
