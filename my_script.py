from google.colab import files
uploaded = files.upload()  # Upload CSV file from your computer

import pandas as pd

# Load the CSV
df = pd.read_csv('Customer-Support chatbot training data.csv')
print(df.head())
print(df.columns)

import json

# Convert to JSONL format (required for training GPT)
with open('train_data.jsonl', 'w') as f:
    for idx, row in df.iterrows():
        json.dump({"prompt": f"Customer: {row['query']}\nSupport:",
                   "completion": f" {row['response']}"}, f)
        f.write("\n")

from transformers import GPT2LMHeadModel, GPT2Tokenizer

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2")

# Adjust token embeddings if tokenizer adds new tokens (optional here)
model.resize_token_embeddings(len(tokenizer))

from transformers import GPT2Tokenizer
from datasets import Dataset

# Load tokenizer
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

# Fix: set pad_token = eos_token (so padding works without errors)
tokenizer.pad_token = tokenizer.eos_token  

# Convert your pandas DataFrame into a HuggingFace Dataset
dataset = Dataset.from_pandas(df)

# Tokenization function
def tokenize_function(example):
    tokens = tokenizer(
        f"Customer: {example['query']}\nSupport: {example['response']}",
        truncation=True,
        padding="max_length",
        max_length=128
    )
    # Add labels (needed for Trainer to compute loss)
    tokens["labels"] = tokens["input_ids"].copy()
    return tokens

# Apply tokenization
tokenized_dataset = dataset.map(tokenize_function, batched=False)



import os
os.environ["WANDB_DISABLED"] = "true"   # ✅ Disable W&B logging

from transformers import Trainer, TrainingArguments

training_args = TrainingArguments(
    output_dir="./gpt2-finetuned",
    num_train_epochs=5,              # Number of epochs (loops over dataset)
    per_device_train_batch_size=1,   # Small batch size (works better on limited GPU)
    save_steps=50,                   # Save model every 50 steps
    save_total_limit=2,              # Keep only last 2 checkpoints
    logging_steps=10,                # Log training progress every 10 steps
)

trainer = Trainer(
    model=model,                      # The GPT-2 model you loaded
    args=training_args,
    train_dataset=tokenized_dataset   # Your prepared dataset
)

trainer.train()


def generate_response(query, max_length=150):
    prompt = f"Customer: {query}\nSupport:"
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(model.device)

    output_ids = model.generate(
        input_ids,
        max_length=max_length,
        num_return_sequences=1,
        pad_token_id=tokenizer.eos_token_id,
        do_sample=True,
        top_p=0.9,
        temperature=0.8,
        early_stopping=True
    )

    response = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    response = response.replace(prompt, "").strip()
    return response

query = "My order hasn't arrived yet."
response = generate_response(query)
print("Bot:", response)

