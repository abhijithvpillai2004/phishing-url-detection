"""Score a saved model on fresh_test.csv (all phishing) -> detection rate.
Usage: python score_fresh.py --csv fresh_test.csv --out fresh_scores.csv MODEL_DIR [MODEL_DIR ...]
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import tensorflow as tf

from model import PositionalEmbedding
from preprocess import CHAR_MAXLEN, WORD_MAXLEN, char_tokens, encode, word_tokens

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("dirs", nargs="+")
a = ap.parse_args()

df = pd.read_csv(a.csv).dropna(subset=["url"]).drop_duplicates("url").reset_index(drop=True)
chars, words = df["url"].map(char_tokens), df["url"].map(word_tokens)
for d in a.dirs:
    m = tf.keras.models.load_model(os.path.join(d, "model.keras"),
                                   custom_objects={"PositionalEmbedding": PositionalEmbedding})
    v = json.load(open(os.path.join(d, "vocab.json")))
    thr = json.load(open(os.path.join(d, "config.json")))["threshold"]
    p = m.predict([encode(chars, v["char"], CHAR_MAXLEN), encode(words, v["word"], WORD_MAXLEN)],
                  verbose=0).ravel()
    name = os.path.basename(d.rstrip("/"))
    df[name] = p
    caught = int((p >= thr).sum())
    print(f"{name}: threshold {thr:.4f} | caught {caught} of {len(df)} "
          f"= {caught / len(df):.3f} detection rate | missed {len(df) - caught}")
df.to_csv(a.out, index=False)
print("saved", a.out)
