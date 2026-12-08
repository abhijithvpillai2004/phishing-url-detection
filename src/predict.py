"""Load the saved artifacts and score URLs. Used by the API and for manual checks."""
import json
import os
import sys

import tensorflow as tf

sys.path.insert(0, os.path.dirname(__file__))
from model import PositionalEmbedding  # noqa: E402
from preprocess import encode, char_tokens, word_tokens, CHAR_MAXLEN, WORD_MAXLEN  # noqa: E402


class Detector:
    def __init__(self, art_dir="artifacts"):
        self.model = tf.keras.models.load_model(
            os.path.join(art_dir, "model.keras"),
            custom_objects={"PositionalEmbedding": PositionalEmbedding})
        with open(os.path.join(art_dir, "vocab.json")) as f:
            vocab = json.load(f)
        with open(os.path.join(art_dir, "config.json")) as f:
            cfg = json.load(f)
        self.char_vocab, self.word_vocab = vocab["char"], vocab["word"]
        self.threshold = cfg["threshold"]

    def score(self, url: str) -> float:
        x = [encode([char_tokens(url)], self.char_vocab, CHAR_MAXLEN),
             encode([word_tokens(url)], self.word_vocab, WORD_MAXLEN)]
        return float(self.model.predict(x, verbose=0)[0][0])

    def is_phishing(self, url: str):
        p = self.score(url)
        return {"url": url, "score": round(p, 4), "phishing": p >= self.threshold}


if __name__ == "__main__":
    # usage: python predict.py artifacts "http://paypal-secure-login.xyz/verify" "https://github.com"
    det = Detector(sys.argv[1])
    for u in sys.argv[2:]:
        print(det.is_phishing(u))
