from transformers import AutoTokenizer

MODEL_NAME = "BAAI/bge-small-en-v1.5"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

text = "The patient received treatment."

token_ids = tokenizer.encode(
    text,
    add_special_tokens=True
)

deocode_text = tokenizer.decode(
    token_ids,
    skip_special_tokens=False
)

print(token_ids)
print(len(token_ids))
print(deocode_text)
