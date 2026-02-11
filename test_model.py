import torch
from transformers import RobertaTokenizer, RobertaForSequenceClassification

# Load your trained model
MODEL_PATH = "./model_large"

print("Loading model...")
tokenizer = RobertaTokenizer.from_pretrained("microsoft/codebert-base")
model = RobertaForSequenceClassification.from_pretrained(MODEL_PATH)

model.eval()

# Label mapping
label_map = {
    0: "🔴 Vulnerable",
    1: "🟢 Safe",
    2: "🟡 Hallucinated"
}

def predict(code):
    inputs = tokenizer(
        code,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=512
    )

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=1)
        predicted_class = torch.argmax(probs, dim=1).item()
        confidence = probs[0][predicted_class].item()

    return predicted_class, confidence


# ======= CUSTOM CODE TESTING =======

while True:
    print("\nPaste your code (type 'exit' to stop):")
    user_code = input(">>> ")

    if user_code.lower() == "exit":
        break

    label, conf = predict(user_code)

    print("\nPrediction:", label_map[label])
    print(f"Confidence: {conf:.4f}")
