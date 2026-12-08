"""Measure how a saved model scores BARE-DOMAIN forms of the hosts in test.csv.

For each host in test.csv we score three bare forms:
  https://host      https://host/      http://host
and report the % flagged as phishing, per class (legit=0, phishing=1).
For legit hosts, flagged = false positive. For phishing hosts, flagged = caught.

Usage (run inside D:\\phishguard\\code\\src):
  python bare_check.py --csv PATH\\test.csv --model D:\\phishguard\\models\\v6_final
"""
import argparse
import json
import os
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import tensorflow as tf

from model import PositionalEmbedding
from preprocess import CHAR_MAXLEN, WORD_MAXLEN, char_tokens, encode, word_tokens

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--n", type=int, default=2000, help="max hosts per class")
a = ap.parse_args()

df = pd.read_csv(a.csv).dropna(subset=["url"])


def host_of(u):
    u = str(u).strip()
    try:
        return (urlsplit(u if "//" in u else "//" + u).hostname or "").lower()
    except ValueError:
        return ""


df["host"] = df["url"].map(host_of)
df = df[df["host"] != ""].drop_duplicates("host")

m = tf.keras.models.load_model(os.path.join(a.model, "model.keras"),
                               custom_objects={"PositionalEmbedding": PositionalEmbedding})
v = json.load(open(os.path.join(a.model, "vocab.json")))
thr = json.load(open(os.path.join(a.model, "config.json")))["threshold"]

forms = {
    "https://host": lambda h: "https://" + h,
    "https://host/": lambda h: "https://" + h + "/",
    "http://host": lambda h: "http://" + h,
}

print(f"threshold {thr:.4f}")
for label, name in ((0, "LEGIT (flagged = false positive)"), (1, "PHISHING (flagged = caught)")):
    hosts = df[df["label"] == label]["host"]
    hosts = hosts.sample(min(a.n, len(hosts)), random_state=42).tolist()
    print(f"\n{name}: {len(hosts)} unique hosts")
    for fname, f in forms.items():
        urls = [f(h) for h in hosts]
        p = m.predict([encode([char_tokens(u) for u in urls], v["char"], CHAR_MAXLEN),
                       encode([word_tokens(u) for u in urls], v["word"], WORD_MAXLEN)],
                      verbose=0, batch_size=256).ravel()
        print(f"  {fname:<14} flagged {(p >= thr).mean():.1%}")
