
from transformers import RobertaTokenizer
tokenizer = RobertaTokenizer.from_pretrained("microsoft/codebert-base")
def tokenize(batch):
    return tokenizer(batch["code"], truncation=True, padding="max_length", max_length=512)
