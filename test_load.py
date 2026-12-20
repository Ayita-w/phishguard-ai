import joblib
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from phishguard_features import extract_features, FEATURE_NAMES

rf = joblib.load("authorship_rf.joblib")
tok = AutoTokenizer.from_pretrained("distilbert_phishing_mixed")
model = AutoModelForSequenceClassification.from_pretrained("distilbert_phishing_mixed")
model.eval()

email = ("Dear Customer, We have detected suspicious activity on your account. "
         "To protect your funds, please confirm your account details immediately by clicking "
         "the link below. Failure to do so within 24 hours will result in your account being "
         "suspended. Thank you for your cooperation. Sincerely, The Security Team")

x = pd.DataFrame([extract_features(email)])[FEATURE_NAMES]
print("Authorship probabilities [Human, AI]:", rf.predict_proba(x)[0].round(3))

enc = tok(email, truncation=True, max_length=256, return_tensors="pt")
with torch.no_grad():
    probs = torch.softmax(model(**enc).logits, dim=1)[0]
print("Phishing probabilities [Safe, Phishing]:", probs.numpy().round(3))