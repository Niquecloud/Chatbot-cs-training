# Customer Support Chatbot (Fine-tuned GPT-2)

This project demonstrates how to fine-tune a GPT-2 model on a custom dataset of customer queries and support responses. The goal is to build a lightweight customer support chatbot capable of answering typical order- and support-related questions.

---

## 📌 Project Overview
- **Base Model**: GPT-2 (from Hugging Face Transformers)
- **Dataset**: Custom CSV file containing two columns:
  - `query` → customer’s question or complaint
  - `response` → support team’s reply
- **Training Environment**: Google Colab (with GPU runtime)
- **Libraries Used**:
  - `transformers`
  - `datasets`
  - `torch`
  - `pandas`

---

## ⚙️ Steps in the Project

### 1. Data Preparation
- Loaded the dataset from CSV into a pandas DataFrame.
- Converted DataFrame into a HuggingFace `Dataset`.
- Tokenized text into GPT-2 input format:
Customer: <query>
Support: <response>

perl
Copy code

### 2. Tokenization Fix
- GPT-2 has no pad token, so we set:
```python
tokenizer.pad_token = tokenizer.eos_token
Ensured proper truncation and padding during tokenization.

3. Model Fine-Tuning
Used Trainer and TrainingArguments from Hugging Face.

Training settings:

Epochs: 3–5

Batch size: 1 (for Colab resource limits)

Checkpoints saved every 50 steps

Fine-tuned model saved into ./gpt2-finetuned/.

4. Testing the Chatbot
Wrote a generate_response() function:

Takes user input like "My order hasn't arrived yet."

Generates a coherent support-style reply.

Added interactive loop for manual testing.

🐞 Common Errors & Fixes
Padding error → GPT-2 has no pad token → fixed with:

python
Copy code
tokenizer.pad_token = tokenizer.eos_token
Loss not computed → Needed to pass labels in training dataset so model calculates training loss.

Model not loading → Must specify correct checkpoint folder (gpt2-finetuned or checkpoint-XXX).

 How to Run
Open the notebook in Google Colab.

Enable GPU: Runtime > Change runtime type > GPU.

Install dependencies:

bash
Copy code
pip install transformers datasets
Upload dataset (Customer-Support chatbot training data.csv).

Run cells step by step to train.

Test with:

python
Copy code
query = "My order hasn't arrived yet."
response = generate_response(query)
print("Bot:", response)
📂 Project Files
train_data.jsonl → tokenized dataset

Customer-Support chatbot training data.csv → raw training data

gpt2-finetuned/ → fine-tuned model checkpoint

notebook.ipynb → main training notebook

✅ Future Improvements
Add more training data for variety.

Fine-tune with gpt2-medium for better accuracy.

Deploy model as an API endpoint (FastAPI/Flask + Hugging Face Inference API).

📄 License
This project is open-source for learning and experimentation.
