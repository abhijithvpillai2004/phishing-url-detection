# PhishGuard: phishing URL detection

A hybrid **BiLSTM + Transformer** model that reads a URL as two streams and decides whether it is phishing,
trained and evaluated on URL text alone.

This repository replaces an earlier version that reported 99.7% accuracy. That number was wrong, and the
section [Why the old 99.7% was wrong](#why-the-old-997-was-wrong) explains how. Everything below is measured
on sites the model never saw during training.

## How it works

- **Character stream:** character embedding, then 2 BiLSTM layers (max 200 characters).
- **Word / structure stream:** URL tokens, positional embedding, 2 Transformer blocks, average pooling (max 64 tokens).
  The site's own registered domain is replaced by a placeholder (`<dom>` / `<ip>`) so the model cannot memorize sites.
- **Stream dropout:** during training the whole word-stream vector is dropped for 30% of samples, so the character stream
  cannot be ignored.
- The two streams are concatenated, then Dense(64), Dropout(0.3), sigmoid.
- No hand-made features (no `https` flag, `www` flag or length checks).
- Training uses splits grouped by registered domain, a vocabulary built from training data only, and a decision threshold
  chosen on validation data (best F1).

## Results (final model: `models/v6_final`)

External test: 10,121 URLs (5,000 phishing from Phishing.Database, 5,121 legitimate pages from other sites, including
121 hard negatives such as real login pages). None of these domains appear in training.

| Model | Accuracy | AUC |
|---|---|---|
| **Hybrid BiLSTM-Transformer (this model)** | **about 0.955 to 0.959** | **about 0.992** |
| Char-only BiLSTM | about 0.935 | |
| Logistic regression | about 0.940 | |

The hybrid beat both baselines on every one of 3 seeds, by about 1.5 to 2 points. Run-to-run noise is about 1 point,
so differences smaller than that are not real.

Brand-new phishing (PhishTank entries submitted after 2 Dec 2026, 588 URLs, 445 domains never seen before):
**92.0% detected (541 of 588)**. This test contains only phishing links, so it measures detection, not false alarms.

![Results by group](results/results_by_group.png)

| | |
|---|---|
| ![Confusion matrix](results/confusion_matrix.png) | ![ROC curve](results/roc_curve.png) |

![Score distribution](results/score_distribution.png)

Comparison with the two baselines (external test, seed 42):

![Model comparison](results/model_comparison.png)

Training history (the saved model is the best validation-loss epoch):

![Training curves](results/training_curves.png)

## Known limits (please read)

- **Bare links are not reliable.** A bare homepage such as `https://example.com` carries almost no signal in the URL text.
  On the test hosts the model flagged **89%** of legitimate bare links, and the model also learned that a missing trailing
  slash is a phishing sign (`https://www.google.com` scored 0.94, `https://www.google.com/` scored 0.03).
  Links with a path are reliable (about 95% accuracy).
  Training with bare-domain examples (Experiment 7) lowered the legit false-alarm rate to 57% but did not fix it, so the
  final model stays as is. Bare links need separate handling outside the model, for example an allowlist of popular domains.
- **Login pages** are the hardest legitimate case (about 16% of the 121 hard negatives are flagged).
- About 4 to 5% of legitimate pages with a path are flagged as phishing.
- Fake brand names (`main-linkdn.com`) are often missed by the model.
- It reads the URL text only. It does not fetch the page, check domain age or look at content.

## Experiments

| Step | Change | External accuracy | Kept? |
|---|---|---|---|
| v4 | original hybrid | about 0.87 to 0.90 (overfit) | no |
| v5 | mask the domain + stream dropout | about 0.899, AUC 0.9645 | no |
| **v6** | v5 + class balancing + 40k more phishing URLs (capped per domain) | **about 0.955, AUC 0.9925** | **yes (final)** |
| Exp 5 | v6 + 1,162 crawled login pages | 0.9584 | no (no gain) |
| Exp 6 | v6 data + 336 fresh PhishTank URLs | 0.9544 | no (no gain) |
| Exp 7 | v6 data + bare-domain examples | 0.9550, AUC 0.9889 | no (bare links still 57% false alarms) |

## Why the old 99.7% was wrong

The first version scored 99.7% because the test could be solved without reading the URL carefully: hand-made features
such as `https` and `www` were shortcuts, and the same sites appeared in training and test. This rebuild groups the
split by domain, removes those features, masks the site name, and tests on a separate external set. The figures reported here are lower
than the earlier ones and reflect performance on unseen data.

## Repository layout

```
src/        model, preprocessing, training, baselines, evaluation, plotting and data-build scripts
results/    figures for the final model (confusion matrix, ROC, score distribution, results by group, baseline comparison, training curves)
models/     v6_final: model.keras, vocab.json, config.json (threshold 0.4150), metrics.json
```

Data files are not stored here. They are built from public sources with the scripts in `src/`:
Tranco list (legitimate sites), PhishTank and Phishing.Database (phishing), plus a small set of hard-negative legitimate login pages.

## Training

Requires Python 3.11 and `pip install -r requirements.txt`. In PowerShell:

```
python src/train.py --train-csv train.csv --external-csv test.csv --out-dir out --sample-per-class 0 --seed 42 --balance-classes | Tee-Object out/log.txt
```

Baselines (writes `comparison.csv`):

```
python src/baselines.py --train-csv train.csv --external-csv test.csv --hybrid-metrics out/metrics.json --out-dir out/baselines --sample-per-class 0 --seed 42
```

Figures (the files in `results/` are the log and comparison from the final run):

```
python src/make_plots.py --model models/v6_final --test-csv test.csv --threshold 0.4150 --comparison results/baseline_comparison.csv --log results/training_log.txt --out-dir results
```
