"""Preprocessing for UnBias (fixed version of Member 1's preprocess.py).
Changes: no NLTK downloads needed; keeps Devanagari; keeps negations; decodes HTML entities.
light_clean -> transformers; full_clean -> TF-IDF / Bi-LSTM."""
import re, html
import emoji

# Small hand-picked stopword list (sklearn/NLTK lists contain words like "cry", "should", "never" that matter here)
STOPWORDS = set("""a an the and or but if then so of at by for with about to from in out on off over under
is are was were be been being am do does did doing have has had having i me my we our you your it its they them their
this that these those there here as than too very just also into up down s t will would could can""".split())
HINGLISH_MAP = {"nahin":"nahi","nai":"nahi","nhi":"nahi","hain":"hai","kyun":"kyu",
                "aurte":"aurat","aurton":"aurat","ladkiyan":"ladki","ladkiyon":"ladki",
                "mardon":"mard","aadmiyon":"aadmi","ladkiya":"ladki","ladke":"ladka"}
CONTRACTIONS = [(r"\bcan'?t\b","cannot"),(r"\bwon'?t\b","will not"),(r"n't\b"," not"),(r"\bshouldn'?t\b","should not")]

def light_clean(text):
    text = html.unescape(str(text)).lower().replace("’","'")
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = text.replace("#", " ")          # keep hashtag word, drop symbol
    text = emoji.demojize(text)
    return re.sub(r"\s+", " ", text).strip()

def full_clean(text):
    text = light_clean(text)
    for p, r in CONTRACTIONS:
        text = re.sub(p, r, text)
    text = re.sub(r"[^a-zऀ-ॿ\s:_]", " ", text)   # keep Latin + Devanagari
    toks = [HINGLISH_MAP.get(w, w) for w in text.split()]
    toks = [w for w in toks if w not in STOPWORDS and len(w) > 1]
    return " ".join(toks)

if __name__ == "__main__":
    for s in ["Women can't drive! 😡 https://t.co/abc","Aurat ko ghar sambhalna chahiye, nahi?",
              "औरत का काम घर है","Men should NOT cry &#39;ever&#39;"]:
        print(s,"\n L:",light_clean(s),"\n F:",full_clean(s))
