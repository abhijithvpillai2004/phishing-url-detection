"""Train the hybrid model and evaluate it on two held-out sets:
  1. domain-grouped test split from the training CSV
  2. an external CSV (url,label) from a different source (strongly recommended)

Usage (Colab or local):
  python train.py --train-csv data/PhiUSIIL_Phishing_URL_Dataset.csv \
                  --external-csv data/external_test.csv --out-dir artifacts
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)

from model import build_hybrid
from preprocess import (CHAR_MAXLEN, WORD_MAXLEN, build_vocab, char_tokens,
                        encode, group_split, registered_domain, word_tokens)


def load(path):
    df = pd.read_csv(path)
    df.columns = [c.lower() for c in df.columns]
    df = df[["url", "label"]].dropna().drop_duplicates(subset="url").copy()
    df["label"] = df["label"].astype(int)
    return df.reset_index(drop=True)


def balanced_sample(df, n_per_class, seed):
    return (df.groupby("label", group_keys=False)
              .apply(lambda g: g.sample(min(len(g), n_per_class), random_state=seed))
              .reset_index(drop=True))


def add_views(df):
    df["domain"] = df["url"].map(registered_domain)
    df["chars"] = df["url"].map(char_tokens)
    df["words"] = df["url"].map(word_tokens)
    return df


def inputs(df, char_vocab, word_vocab):
    return [encode(df["chars"], char_vocab, CHAR_MAXLEN),
            encode(df["words"], word_vocab, WORD_MAXLEN)]


def best_threshold(y, p):
    """Pick the threshold that maximises F1 on the validation split only."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    return float(thr[np.argmax(f1[:-1])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--external-csv")
    ap.add_argument("--out-dir", default="artifacts")
    ap.add_argument("--sample-per-class", type=int, default=30000,
                    help="0 = use the full dataset")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--balance-classes", action="store_true",
                    help="weight classes so legitimate and phishing count equally")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tf.keras.utils.set_random_seed(args.seed)

    df = load(args.train_csv)
    if args.sample_per_class:
        df = balanced_sample(df, args.sample_per_class, args.seed)
    df = add_views(df)
    train, val, test = group_split(df, args.seed)
    print(f"train {len(train)} | val {len(val)} | test {len(test)} (domain-grouped)")

    # Vocabularies come from the training split only.
    char_vocab = build_vocab(train["chars"])
    word_vocab = build_vocab(train["words"], min_count=2)

    X_tr = inputs(train, char_vocab, word_vocab)
    X_va = inputs(val, char_vocab, word_vocab)
    X_te = inputs(test, char_vocab, word_vocab)
    y_tr, y_va, y_te = train["label"].values, val["label"].values, test["label"].values

    model = build_hybrid(len(char_vocab) + 2, len(word_vocab) + 2, CHAR_MAXLEN, WORD_MAXLEN)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1),
    ]
    cw = None
    if args.balance_classes:
        n = len(y_tr)
        cw = {0: n / (2 * (y_tr == 0).sum()), 1: n / (2 * (y_tr == 1).sum())}
        print(f"class weights: {cw}")
    model.fit(X_tr, y_tr, validation_data=(X_va, y_va), epochs=args.epochs,
              batch_size=args.batch_size, callbacks=callbacks, class_weight=cw, verbose=2)

    thr = best_threshold(y_va, model.predict(X_va, verbose=0).ravel())
    print(f"\nthreshold chosen on validation: {thr:.4f}")

    metrics = {}
    metrics["phiusiil_domain_grouped_test"] = _eval_df(
        "phiusiil_domain_grouped_test", model, test, X_te, thr, args.out_dir)

    if args.external_csv:
        ext = add_views(load(args.external_csv))
        X_ext = inputs(ext, char_vocab, word_vocab)
        metrics["external_test"] = _eval_df(
            "external_test", model, ext, X_ext, thr, args.out_dir)

    model.save(os.path.join(args.out_dir, "model.keras"))
    with open(os.path.join(args.out_dir, "vocab.json"), "w") as f:
        json.dump({"char": char_vocab, "word": word_vocab}, f)
    with open(os.path.join(args.out_dir, "config.json"), "w") as f:
        json.dump({"threshold": thr, "char_maxlen": CHAR_MAXLEN,
                   "word_maxlen": WORD_MAXLEN}, f, indent=2)
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved model, vocab, config and metrics to {args.out_dir}/")


def _eval_df(name, model, df, X, thr, out_dir):
    df = df.copy()
    p = model.predict(X, verbose=0).ravel()
    y = df["label"].values
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    res = {
        "n": int(len(y)), "threshold": thr,
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, p),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    errs = df.assign(score=p, pred=pred)
    errs = errs[errs["pred"] != errs["label"]][["url", "label", "score"]]
    errs.sort_values("score").to_csv(os.path.join(out_dir, f"errors_{name}.csv"), index=False)
    print(f"\n== {name} ==")
    for k, v in res.items():
        print(f"  {k:10s}: {v:.4f}" if isinstance(v, float) else f"  {k:10s}: {v}")
    return res


if __name__ == "__main__":
    main()
