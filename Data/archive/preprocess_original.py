import re
import pandas as pd
import emoji
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

# Keep gendered words — they carry signal
KEEP = {"she", "her", "hers", "he", "him", "his", "woman", "women",
        "man", "men", "girl", "girls", "boy", "boys", "female", "male"}

STOPWORDS = set(stopwords.words('english')) - KEEP
LEMMATIZER = WordNetLemmatizer()

# Hinglish spelling normalization
HINGLISH_MAP = {
    "nahi": "nahi", "nahin": "nahi", "nai": "nahi", "nhi": "nahi",
    "hai": "hai", "hain": "hai",
    "kya": "kya", "kyu": "kyu", "kyun": "kyu",
    "aurat": "aurat", "aurte": "aurat", "aurton": "aurat",
    "ladki": "ladki", "ladkiyan": "ladki", "ladkiyon": "ladki",
    "mard": "mard", "mardon": "mard", "aadmi": "aadmi", "aadmiyon": "aadmi",
}

def light_clean(text):
    """Light cleaning for transformers — they handle raw text well."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+|#\w+", "", text)
    text = emoji.demojize(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def full_clean(text):
    """Full cleaning for TF-IDF and Bi-LSTM."""
    text = light_clean(text)
    text = re.sub(r"[^a-z\s:]", "", text)
    tokens = text.split()
    tokens = [HINGLISH_MAP.get(w, w) for w in tokens]
    tokens = [w for w in tokens if w not in STOPWORDS]
    tokens = [LEMMATIZER.lemmatize(w) for w in tokens]
    return " ".join(tokens)

if __name__ == "__main__":
    samples = [
        "Women can't drive! 😡 https://t.co/abc",
        "Aurat ko ghar sambhalna chahiye, nahi?",
        "My sister is a doctor and she loves her job.",
        "He is a good engineer.",
    ]
    for s in samples:
        print(f"Raw:   {s}")
        print(f"Light: {light_clean(s)}")
        print(f"Full:  {full_clean(s)}")
        print()