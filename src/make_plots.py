"""Make the result figures for the README from the saved v6 model.

Figures (PNG, written to --out-dir):
  confusion_matrix.png    external test, at the model's threshold
  roc_curve.png           external test ROC with the operating point
  score_distribution.png  model scores for legit vs phishing, with the threshold
  results_by_group.png    detection / false-alarm rate per test group (+ fresh phishing)
  model_comparison.png    hybrid vs logistic regression vs char-BiLSTM, 5 metrics (needs --comparison)
  training_curves.png     accuracy and loss per epoch (needs --log)

Usage (from the folder with preprocess.py and model.py, in the phishguard environment):
  python make_plots.py --model D:\\phishguard\\models\\v6_final --test-csv D:\\phish-data\\built_v2\\test.csv ^
      --fresh-scores D:\\phish-data\\fresh_v6_scores.csv ^
      --comparison seed42\\comparison.csv seed7\\comparison.csv seed123\\comparison.csv --log log.txt ^
      --out-dir D:\\phishguard\\repo\\results

Scoring 10,121 URLs takes about a minute on CPU. Scores are cached next to the figures
(external_scores.csv) so reruns are instant; pass --scores-csv to reuse a cache.
"""
import argparse
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve  # noqa: E402

ACCENT, GREY, RED, LIGHT = "#1f5fbf", "#8a8f98", "#c0392b", "#dfe4ec"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def score_urls(model_dir, urls):
    import tensorflow as tf
    from model import PositionalEmbedding
    from preprocess import CHAR_MAXLEN, WORD_MAXLEN, char_tokens, encode, word_tokens
    m = tf.keras.models.load_model(os.path.join(model_dir, "model.keras"),
                                   custom_objects={"PositionalEmbedding": PositionalEmbedding})
    v = json.load(open(os.path.join(model_dir, "vocab.json")))
    chars, words = urls.map(char_tokens), urls.map(word_tokens)
    return m.predict([encode(chars, v["char"], CHAR_MAXLEN), encode(words, v["word"], WORD_MAXLEN)],
                     verbose=0, batch_size=512).ravel()


def save(fig, out_dir, name):
    path = os.path.join(out_dir, name)
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def fig_confusion(y, pred, out_dir):
    cm = confusion_matrix(y, pred)
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    ax.set_xticks([0, 1], ["legit", "phishing"])
    ax.set_yticks([0, 1], ["legit", "phishing"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    acc = (cm[0, 0] + cm[1, 1]) / cm.sum()
    ax.set_title(f"External test: accuracy {acc:.3f}")
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, out_dir, "confusion_matrix.png")


def fig_roc(y, score, thr, out_dir):
    fpr, tpr, thrs = roc_curve(y, score)
    auc = roc_auc_score(y, score)
    k = int(np.argmin(np.abs(thrs - thr)))
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.plot(fpr, tpr, color=ACCENT, lw=2, label=f"hybrid (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls="--", label="chance")
    ax.scatter([fpr[k]], [tpr[k]], color=RED, zorder=3, label=f"threshold {thr:.2f}")
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title("ROC curve, external test")
    ax.legend(loc="lower right", frameon=False)
    save(fig, out_dir, "roc_curve.png")


def fig_scores(y, score, thr, out_dir):
    fig, ax = plt.subplots(figsize=(6, 3.8))
    bins = np.linspace(0, 1, 41)
    ax.hist(score[y == 0], bins=bins, alpha=0.75, color=ACCENT, label="legit")
    ax.hist(score[y == 1], bins=bins, alpha=0.65, color=RED, label="phishing")
    ax.axvline(thr, color="black", lw=1, ls="--")
    ax.text(thr + 0.01, ax.get_ylim()[1] * 0.92, f"threshold {thr:.2f}", fontsize=9)
    ax.set_xlabel("model score")
    ax.set_ylabel("URLs")
    ax.set_title("Score distribution, external test")
    ax.legend(frameon=False)
    save(fig, out_dir, "score_distribution.png")


def fig_groups(df, thr, fresh, out_dir):
    rows = []  # (label, percent, kind)
    if "source" in df.columns:
        names = {"phishing_database": "external test:\nphishing detected",
                 "tranco_holdout": "external test:\nlegit sites flagged",
                 "hard_negatives": "external test:\nlogin pages flagged"}
        for src, lab in names.items():
            d = df[df["source"] == src]
            if len(d):
                flagged = (d["score"] >= thr).mean() * 100
                rows.append((f"{lab}\nn={len(d):,}", flagged, "good" if src == "phishing_database" else "bad"))
    if fresh is not None:
        rows.append((f"Dec 2026 test:\nnew phishing detected\nn={len(fresh):,}",
                     (fresh >= thr).mean() * 100, "good"))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    xs = np.arange(len(rows))
    vals = [r[1] for r in rows]
    ax.bar(xs, vals, color=[ACCENT if r[2] == "good" else RED for r in rows], width=0.6)
    for x, v in zip(xs, vals):
        ax.text(x, v + 1.2, f"{v:.1f}%", ha="center", fontsize=10)
    ax.set_xticks(xs, [r[0] for r in rows], fontsize=8.5)
    ax.set_ylim(0, 110)
    ax.set_ylabel("% of URLs")
    ax.set_title("Results by group (blue: higher is better, red: lower is better)")
    save(fig, out_dir, "results_by_group.png")


def fig_comparison(paths, out_dir):
    t = pd.concat([pd.read_csv(p) for p in paths])
    t = t[t["split"] == "external_test"]
    models = [("hybrid", "hybrid (this model)", ACCENT), ("logreg", "logistic regression", GREY),
              ("bilstm_only", "char-only BiLSTM", "#c9ced6")]
    models = [m for m in models if m[0] in set(t["model"])]
    metrics = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"),
               ("f1", "F1"), ("roc_auc", "ROC AUC")]
    metrics = [m for m in metrics if m[0] in t.columns]
    n = int(t["model"].value_counts().max())
    stats = {k: [(t.loc[t["model"] == k, c].mean(), t.loc[t["model"] == k, c].min(),
                  t.loc[t["model"] == k, c].max()) for c, _ in metrics] for k, _, _ in models}
    low = min(v[0] for k in stats for v in stats[k])
    floor = max(0.0, np.floor((low - 0.03) * 20) / 20)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    w = 0.8 / len(models)
    for i, (k, label, color) in enumerate(models):
        xs = np.arange(len(metrics)) + (i - (len(models) - 1) / 2) * w
        m = np.array([v[0] for v in stats[k]])
        err = np.array([[v[0] - v[1] for v in stats[k]], [v[2] - v[0] for v in stats[k]]])
        ax.bar(xs, m, width=w * 0.92, color=color, label=label, yerr=err, capsize=2.5, ecolor="black",
               error_kw={"lw": 0.8})
        for x, v in zip(xs, m):
            ax.text(x, v + 0.006, f"{v:.3f}", ha="center", fontsize=7, rotation=90, va="bottom")
    ax.set_xticks(np.arange(len(metrics)), [l for _, l in metrics])
    ax.set_ylim(floor, 1.04)
    ax.set_yticks([t for t in ax.get_yticks() if floor <= t <= 1.0 + 1e-9])
    ax.set_ylabel("score")
    _t = ("External test: single run, seed 42" if n == 1
          else f"External test: mean of {n} seeds (bars show min to max)")
    ax.set_title(f"{_t}; axis starts at {floor:.2f}",
                 fontsize=10)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=len(models), fontsize=8.5)
    save(fig, out_dir, "model_comparison.png")


_EPOCH_RE = re.compile(
    r"\s-\saccuracy:\s*(?P<acc>[\d.]+)\s-\sauc:\s*[\d.]+\s-\sloss:\s*(?P<loss>[\d.]+)"
    r"\s-\sval_accuracy:\s*(?P<vacc>[\d.]+)\s-\sval_auc:\s*[\d.]+\s*-?\s*val_loss:\s*(?P<vloss>[\d.]+)")


def parse_log(path):
    text = open(path, encoding="utf-8", errors="ignore").read().replace("\r", "\n")
    rows = [m.groupdict() for m in _EPOCH_RE.finditer(text)]
    return pd.DataFrame(rows).astype(float) if rows else None


def fig_training(log_path, out_dir):
    h = parse_log(log_path)
    if h is None or len(h) < 2:
        print("no epoch lines found in", log_path, "- skipping training curves")
        return
    ep = np.arange(1, len(h) + 1)
    best = int(h["vloss"].values.argmin()) + 1
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6))
    for ax, tr, va, title in ((axes[0], "acc", "vacc", "Accuracy per epoch"),
                              (axes[1], "loss", "vloss", "Loss per epoch")):
        ax.plot(ep, h[tr], color=ACCENT, lw=2, label="train")
        ax.plot(ep, h[va], color=RED, lw=2, ls="--", label="validation")
        ax.axvline(best, color=GREY, lw=1, ls=":")
        ax.set_xlabel("epoch")
        ax.set_title(title)
        ax.legend(frameon=False)
    axes[1].text(best + 0.1, axes[1].get_ylim()[1] * 0.97, f"best val loss: epoch {best}", fontsize=8,
                 color=GREY, va="top")
    fig.suptitle("Hybrid model training history", fontsize=10.5, y=1.03)
    save(fig, out_dir, "training_curves.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="folder with model.keras, vocab.json, config.json")
    ap.add_argument("--test-csv", help="external test.csv (url,label[,source])")
    ap.add_argument("--scores-csv", help="reuse scores written by an earlier run (url,label,source,score)")
    ap.add_argument("--threshold", type=float, help="override; default is config.json in --model")
    ap.add_argument("--fresh-scores", help="fresh_v6_scores.csv from score_fresh.py")
    ap.add_argument("--comparison", nargs="*", default=[], help="comparison.csv files from baselines.py")
    ap.add_argument("--log", help="training log of the final model (log.txt from train.py) for the training curves")
    ap.add_argument("--out-dir", default="results")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    if a.scores_csv:
        df = pd.read_csv(a.scores_csv)
    else:
        if not (a.model and a.test_csv):
            ap.error("give --model and --test-csv, or --scores-csv")
        df = pd.read_csv(a.test_csv).dropna(subset=["url"]).drop_duplicates("url").reset_index(drop=True)
        df["score"] = score_urls(a.model, df["url"])
        df.to_csv(os.path.join(a.out_dir, "external_scores.csv"), index=False)
    thr = a.threshold
    if thr is None:
        thr = json.load(open(os.path.join(a.model, "config.json")))["threshold"]
    y, score = df["label"].astype(int).values, df["score"].values
    pred = (score >= thr).astype(int)
    print(f"{len(df)} URLs, threshold {thr:.4f}, accuracy {(pred == y).mean():.4f}, AUC {roc_auc_score(y, score):.4f}")

    fresh = None
    if a.fresh_scores:
        f = pd.read_csv(a.fresh_scores)
        col = [c for c in f.columns if c not in ("url", "label", "source")][-1]
        fresh = f[col].values
    fig_confusion(y, pred, a.out_dir)
    fig_roc(y, score, thr, a.out_dir)
    fig_scores(y, score, thr, a.out_dir)
    fig_groups(df, thr, fresh, a.out_dir)
    if a.comparison:
        fig_comparison(a.comparison, a.out_dir)
    if a.log:
        fig_training(a.log, a.out_dir)


if __name__ == "__main__":
    main()
