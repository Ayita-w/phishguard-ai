import re
import numpy as np

FEATURE_NAMES = [
    "char_count", "word_count", "avg_word_length", "avg_sentence_length",
    "std_sentence_length", "vocab_richness", "comma_ratio", "period_ratio",
    "exclamation_ratio", "question_ratio", "other_punct_ratio",
    "uppercase_ratio", "digit_ratio",
]

def extract_features(text):
    text = str(text)
    words = re.findall(r"\b\w+\b", text)
    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    n_chars = max(len(text), 1)
    n_words = max(len(words), 1)
    sent_lengths = [len(re.findall(r"\b\w+\b", s)) for s in sentences] or [0]
    other_punct = len(re.findall(r"[;:\-\"'()]", text))
    return {
        "char_count": len(text),
        "word_count": len(words),
        "avg_word_length": np.mean([len(w) for w in words]) if words else 0,
        "avg_sentence_length": np.mean(sent_lengths),
        "std_sentence_length": np.std(sent_lengths),
        "vocab_richness": len(set(w.lower() for w in words)) / n_words,
        "comma_ratio": text.count(",") / n_chars,
        "period_ratio": text.count(".") / n_chars,
        "exclamation_ratio": text.count("!") / n_chars,
        "question_ratio": text.count("?") / n_chars,
        "other_punct_ratio": other_punct / n_chars,
        "uppercase_ratio": sum(c.isupper() for c in text) / n_chars,
        "digit_ratio": sum(c.isdigit() for c in text) / n_chars,
    }
