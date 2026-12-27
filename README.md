# Natural Language Processing

[**Try the AI Interviewer on Streamlit ↗**](https://naturallanguageprocessing-rtzcsnsiqvgavbhactqeey.streamlit.app/) · [Project files](./Trasnformers/) · [App source](./Trasnformers/interview_app_v2.py)

## Featured project · AI Interviewer

Practise answering machine learning interview questions and see what an interviewer might ask next. An encoder–decoder Transformer reads both the question and your answer, then generates a follow-up one token at a time.

### Try it with two different answers

1. Select **Why did you choose Random Forest?**
2. Enter “I wanted to know which features mattered most.” Click **Generate follow-up**.
3. Try “My decision tree was overfitting.” Compare the two follow-ups in **Practice history** to see whether the model picked up on your reasoning.

The app keeps your last 10 attempts in the current tab. Refreshing the page clears them.

### Model and limitations

The Streamlit app runs a trained PyTorch model on CPU using TorchScript. The model trained on 412 examples across 10 machine learning topics. It works best with short English answers to familiar questions and can occasionally generate an unrelated follow-up.

The 128-token input limit covers the question, a separator and your answer. Punctuation counts toward the limit.

### Run locally

From the repository root, use Python 3.11 in a virtual environment and run the following commands.

```bash
cd Trasnformers
python -m pip install -r requirements.txt
python -m streamlit run interview_app_v2.py
```

Keep `interview_model_v2.pt` in the same directory as `interview_app_v2.py`.

## Repository overview

This repository collects practical Python implementations from my NLP studies.

- **Foundations** — text preprocessing, computational linguistics and word embeddings
- **Machine learning and deep learning** — NLP techniques, RNNs, LSTMs and GRUs
- **Language models** — Transformers, BERT and large language models
- **Speech** — speech processing
