"""Compare simple baselines with the hybrid model on identical data and splits.

Models:
  logreg   character n-gram TF-IDF + Logistic Regression
  forest   character n-gram TF-IDF + Random Forest
  bilstm   character BiLSTM only (no Transformer stream); needs TensorFlow

Everything uses the same rows, the same domain-grouped split and the same
validation-chosen threshold rule as train.py, so the numbers are comparable.

Usage:
  python baselines.py --train-csv train.csv --external-csv test.csv \
                      --hybrid-metrics artifacts/metrics.json --out-dir baselines_out
Output: baselines_out/comparison.csv (also printed)
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

from preprocess import (CHAR_MAXLEN, build_vocab, char_tokens, encode,
                        group_split, normalize, registered_domain)


def load(path):
    df = pd.read_csv(path)
    df.columns = [c.lower() for c in df.columns]
    df = df[["url", "label"]].dropna().drop_duplicates(subset="url").copy()
    df["label"] = df["label"].astype(int)
    return df.reset_index(drop=True)


def balanced_sample(df, n_per_class, seed):
    # Same sampling as train.py, so the split matches the hybrid run exactly.
    return (df.groupby("label", group_keys=False)
              .apply(lambda g: g.sample(min(len(g), n_per_class), random_state=seed))
              .reset_index(drop=True))


def add_views(df):
    df["domain"] = df["url"].map(registered_domain)
    df["chars"] = df["url"].map(char_tokens)
    df["text"] = df["url"].map(normalize)
    return df


def best_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    return float(thr[np.argmax(f1[:-1])])


def metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    return {"accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "roc_auc": roc_auc_score(y, p)}


def evaluate(name, p_val, y_val, scored, rows):
    """scored: {split_name: (y, p)}; threshold is chosen on validation only."""
    thr = best_threshold(y_val, p_val)
    for split, (y, p) in scored.items():
        rows.append({"model": name, "split": split, **metrics(y, p, thr)})


def run_bilstm(train, val, test, ext, seed, epochs, batch_size):
    import tensorflow as tf
    from tensorflow.keras import layers

    tf.keras.utils.set_random_seed(seed)
    vocab = build_vocab(train["chars"])

    def enc(df):
        return encode(df["chars"], vocab, CHAR_MAXLEN)

    inp = layers.Input(shape=(CHAR_MAXLEN,), name="chars")
    x = layers.Embedding(len(vocab) + 2, 64)(inp)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(x)
    x = layers.Bidirectional(layers.LSTM(64))(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inp, out)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
    model.fit(enc(train), train["label"].values,
              validation_data=(enc(val), val["label"].values),
              epochs=epochs, batch_size=batch_size, verbose=2,
              callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                                          restore_best_weights=True),
                         tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                                              patience=1)])
    return lambda df: model.predict(enc(df), verbose=0).ravel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--external-csv")
    ap.add_argument("--hybrid-metrics", help="artifacts/metrics.json from train.py, added to the table")
    ap.add_argument("--out-dir", default="baselines_out")
    ap.add_argument("--sample-per-class", type=int, default=30000, help="same default as train.py")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-bilstm", action="store_true")
    ap.add_argument("--skip-forest", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    df = load(args.train_csv)
    if args.sample_per_class:
        df = balanced_sample(df, args.sample_per_class, args.seed)
    df = add_views(df)
    train, val, test = group_split(df, args.seed)
    ext = add_views(load(args.external_csv)) if args.external_csv else None
    print(f"train {len(train)} | val {len(val)} | test {len(test)} (domain-grouped)")

    splits = {"internal_test": test}
    if ext is not None:
        splits["external_test"] = ext
    y_tr, y_va = train["label"].values, val["label"].values
    rows = []

    # --- TF-IDF character n-grams ---
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), max_features=50000,
                          sublinear_tf=True, lowercase=False)
    X_tr = vec.fit_transform(train["text"])
    X_va = vec.transform(val["text"])
    X_s = {k: vec.transform(v["text"]) for k, v in splits.items()}

    sk_models = {"logreg": LogisticRegression(max_iter=1000, C=3.0)}
    if not args.skip_forest:
        sk_models["forest"] = RandomForestClassifier(n_estimators=200, n_jobs=-1,
                                                     random_state=args.seed)
    for name, clf in sk_models.items():
        print(f"training {name} ...")
        clf.fit(X_tr, y_tr)
        scored = {k: (splits[k]["label"].values, clf.predict_proba(X_s[k])[:, 1]) for k in splits}
        evaluate(name, clf.predict_proba(X_va)[:, 1], y_va, scored, rows)

    # --- character BiLSTM only ---
    if not args.skip_bilstm:
        print("training bilstm ...")
        predict = run_bilstm(train, val, test, ext, args.seed, args.epochs, args.batch_size)
        scored = {k: (v["label"].values, predict(v)) for k, v in splits.items()}
        evaluate("bilstm_only", predict(val), y_va, scored, rows)

    # --- hybrid model, read from train.py output ---
    if args.hybrid_metrics:
        with open(args.hybrid_metrics) as f:
            hm = json.load(f)
        names = {"phiusiil_domain_grouped_test": "internal_test", "external_test": "external_test"}
        for key, split in names.items():
            if key in hm:
                rows.append({"model": "hybrid", "split": split,
                             **{m: hm[key][m] for m in
                                ["accuracy", "precision", "recall", "f1", "roc_auc"]}})

    table = pd.DataFrame(rows).sort_values(["split", "f1"], ascending=[True, False])
    table.to_csv(os.path.join(args.out_dir, "comparison.csv"), index=False)
    print("\n" + table.round(4).to_string(index=False))
    print(f"\nSaved {os.path.join(args.out_dir, 'comparison.csv')}")


if __name__ == "__main__":
    main()
