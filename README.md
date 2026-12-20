# 🛡️ PhishGuard AI

**AI-powered phishing email detection using transformers and stylometric analysis.**

PhishGuard AI analyses an email with two independent models and one rule-based check:

| Module | Question | Technique |
|---|---|---|
| 1. Authorship | Was it written by a **human or an AI**? | 13 stylometric features + Random Forest (scikit-learn) |
| 2. Intent | Is it **safe or phishing**? | Fine-tuned DistilBERT (Hugging Face Transformers) |
| 3. Red flags | Does it use social-engineering patterns (urgency, payment requests, impersonation...)? | Rule-based scan, independent of the models |

The two ML predictions are independent: not every AI-written email is phishing. The result is shown in a Streamlit web app with a threat level (LOW, MEDIUM, REVIEW, HIGH, CRITICAL).

> Academic semester project (course CS344L). It is not a production security tool.

## Results

All models were compared against baselines on a held-out 20% test set. Numbers come from separate runs; differences of about 0.001 between runs are normal.

**Module 1: Authorship** (639 test emails)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Majority-class baseline | 0.626 | 0.626 | 1.000 | 0.770 |
| TF-IDF + Logistic Regression | 0.9937 | 0.9901 | 1.0000 | 0.9950 |
| **Stylometric + Random Forest** | 0.9922 | 0.9950 | 0.9925 | 0.9937 |

**Module 2: Phishing detection** (3,503 test emails)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Majority-class baseline | 0.6269 | 0.0000 | 0.0000 | 0.0000 |
| TF-IDF + Logistic Regression | 0.9797 | 0.9647 | 0.9816 | 0.9731 |
| DistilBERT, original data only | 0.9832 | 0.9771 | 0.9778 | 0.9774 |
| **DistilBERT, original + AI emails** | 0.9834 | 0.9800 | 0.9755 | 0.9778 |

**Phishing detection on AI-generated emails** (999 emails never seen in training)

| Model | Accuracy | F1 |
|---|---|---|
| DistilBERT, original data only | 0.5946 | 0.6925 |
| DistilBERT, original + AI emails | 0.9830 | 0.9828 |

## Project structure

```
.
├── app.py                      # Streamlit web app
├── phishguard_features.py      # 13 stylometric feature extractor
├── redflags.py                 # Module 3: rule-based red-flag check
├── authorship_rf.joblib        # trained Random Forest (authorship)
├── test_load.py                # quick check that both models load
├── notebooks/
│   └── PhishGuard_AI_Project.ipynb   # data cleaning, training, evaluation (Google Colab)
├── .streamlit/config.toml      # dark theme
├── requirements.txt
└── distilbert_phishing_mixed/  # NOT in this repo, download separately (see below)
```

## How to run

1. **Clone and install** (Python 3.10+; tested with 3.13):
   ```bash
   git clone https://github.com/Ayita-w/phishguard-ai.git
   cd phishguard-ai
   python -m venv .venv
   .venv\Scripts\activate          # Windows
   pip install -r requirements.txt
   ```
2. **Download the DistilBERT model** (about 270 MB, too large for GitHub):
   [ADD YOUR DOWNLOAD LINK HERE] and unzip it so that the folder `distilbert_phishing_mixed/` sits next to `app.py`. It must contain `config.json`, `model.safetensors`, `tokenizer.json` and `tokenizer_config.json`.
3. **Check the models load** (optional): `python test_load.py`
4. **Start the app:**
   ```bash
   python -m streamlit run app.py
   ```

`scikit-learn` is pinned to 1.6.1 because `authorship_rf.joblib` was saved with that version.

## Data

The raw datasets are not included (size, licensing and privacy: some contain real email addresses).

- `Phishing_Email.csv`: [ADD SOURCE LINK]
- Human and AI-generated email corpus (`human_legit`, `human_phishing`, `llm_legit`, `llm_phishing`): [ADD SOURCE LINK]

After cleaning (duplicates and empty emails removed, whitespace normalised): 3,191 emails for authorship (1,193 human, 1,998 AI) and 17,514 emails for phishing (10,977 safe, 6,537 phishing).

## Method in short

1. Clean and deduplicate each source, then build two datasets (authorship and phishing).
2. 80/20 stratified train/test split with a fixed seed. DistilBERT also uses 10% of the training data for validation; the Random Forest was checked with 5-fold cross-validation.
3. Train a baseline and the main model for each module, and compare with Accuracy, Precision, Recall, F1 and a confusion matrix.
4. Fine-tune DistilBERT (2 epochs, learning rate 2e-5, max length 256 tokens).
5. Add AI-generated emails to the phishing training data after finding that a model trained only on older phishing data failed on them.

## Limitations

- Human and AI emails come from different sources, so the authorship model may be picking up dataset-specific differences. Removing the most important features (digits, uppercase, periods) lowered F1 only from 0.994 to 0.980, but accuracy on emails from other sources can still be lower.
- All AI emails came from one generator, so the AI test score is probably optimistic. Emails from other tools can be misclassified.
- Social-engineering emails without links or credential requests, such as CEO-fraud messages, can be missed by the ML models. Module 3 was added for this reason.
- The red-flag rules are simple keyword patterns checked on a small hand-made set. They can flag legitimate urgent emails and miss subtle phishing.
- The authorship model is unreliable on very short emails.

## Team

[ADD TEAM MEMBER NAMES]

## Tech stack

Python, pandas, scikit-learn, PyTorch, Hugging Face Transformers, Streamlit, Google Colab.
