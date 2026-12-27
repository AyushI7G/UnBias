"""Preprocessing for UnBias (same file as Member 2's). light_clean -> transformers; full_clean -> TF-IDF / Bi-LSTM."""
import re, html
import emoji
STOPWORDS = set("""a an the and or but if then so of at by for with about to from in out on off over under
is are was were be been being am do does did doing have has had having i me my we our you your it its they them their
this that these those there here as than too very just also into up down s t will would could can""".split())
HINGLISH_MAP = {"nahin":"nahi","nai":"nahi","nhi":"nahi","hain":"hai","kyun":"kyu",
                "aurte":"aurat","aurton":"aurat","ladkiyan":"ladki","ladkiyon":"ladki",
                "mardon":"mard","aadmiyon":"aadmi","ladkiya":"ladki","ladke":"ladka"}
CONTRACTIONS = [(r"\bcan'?t\b","cannot"),(r"\bwon'?t\b","will not"),(r"n't\b"," not"),(r"\bshouldn'?t\b","should not")]
def light_clean(text):
    text = html.unescape(str(text)).lower().replace("\u2019","'")
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = text.replace("#", " ")
    text = emoji.demojize(text)
    return re.sub(r"\s+", " ", text).strip()
def full_clean(text):
    text = light_clean(text)
    for p, r in CONTRACTIONS:
        text = re.sub(p, r, text)
    text = re.sub(r"[^a-z\u0900-\u097f\s:_]", " ", text)
    toks = [HINGLISH_MAP.get(w, w) for w in text.split()]
    toks = [w for w in toks if w not in STOPWORDS and len(w) > 1]
    return " ".join(toks)
