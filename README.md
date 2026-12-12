# Dynamic Multi-Granular Phishing URL Detection (BiLSTM–Transformer Hybrid)

A hybrid **BiLSTM + Transformer** model that reads a URL as two streams and decides whether it is phishing,
trained and evaluated on URL text alone.

This repository is a rebuild of an earlier version that reported 99.7% accuracy. That figure came from an evaluation
setup that overlapped with the training data; the section [Changes from the earlier version](#changes-from-the-earlier-version)
describes the revised methodology. All results below are measured on sites the model did not see during training.

## Quick start

The trained model is included (`models/v6_final`), so no training or data download is needed.

```
git clone https://github.com/abhijithvpillai2004/phishing-url-detection.git
cd phishing-url-detection
conda create -n phishurl python=3.11 -y
conda activate phishurl
pip install -r requirements.txt
```

Score one URL (replace the URL in quotes with your own):

```
python src/predict.py models/v6_final "https://github.com/login"
```

Find and score every link in a message (replace the text in quotes with your own message):

```
python src/scan_text.py --model models/v6_final --text "login at hxxps://paypal-secure-login[.]xyz/verify or see https://github.com/login"
```

Live mode (the model loads once; paste a message, press Enter to see the scores, and press Enter on an empty line to quit):

```
python src/scan_text.py --model models/v6_final --live
```

Example output of the message scan (one line per link: score, label, link):

```
0.995  PHISHING  https://paypal-secure-login.xyz/verify
0.131  ok        https://github.com/login
```

- **Score:** the model's output from 0 to 1. Higher means more likely phishing.
- **Label:** `PHISHING` if the score is at or above the decision threshold (0.4150, chosen on validation data), otherwise `ok`.
- **UNSURE:** shown instead of a label for bare links with no path (for example `https://example.com`), which the model cannot judge reliably.
- The tool reads the URL text only. It does not open the link or check the page.

TensorFlow prints several startup warnings. They are harmless; the results are the last lines.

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

<p align="center"><img src="results/results_by_group.png" width="80%" alt="Results by group"></p>

**Results by group.** The model catches 96.5% of the phishing URLs in the external test (4,825 of 5,000) and flags 4.4% of
the legitimate sites. Real login pages are the hardest legitimate case: 16.5% of them (20 of 121) are flagged. On
brand-new phishing from December 2026, 92.0% is detected (541 of 588).

<table>
<tr>
<td width="50%" align="center"><img src="results/confusion_matrix.png" alt="Confusion matrix"></td>
<td width="50%" align="center"><img src="results/roc_curve.png" alt="ROC curve"></td>
</tr>
<tr>
<td valign="top"><b>Confusion matrix.</b> Of 10,121 external test URLs, 4,880 legitimate and 4,825 phishing URLs are classified
correctly. There are 241 false alarms and 175 missed phishing URLs.</td>
<td valign="top"><b>ROC curve.</b> AUC is 0.992. The red dot is the operating point (threshold 0.4150, chosen on validation
data): about 96.5% of phishing caught at about 4.7% false alarms.</td>
</tr>
</table>

<table>
<tr>
<td width="50%" align="center"><img src="results/model_comparison.png" alt="Model comparison"></td>
<td width="50%" align="center"><img src="results/training_curves.png" alt="Training curves"></td>
</tr>
<tr>
<td valign="top"><b>Comparison with the baselines</b> (external test, seed 42; the axis starts at 0.85). The hybrid reaches
0.959 accuracy and 0.992 AUC, against 0.937 and 0.985 for logistic regression and 0.943 and 0.987 for the character-only
BiLSTM.</td>
<td valign="top"><b>Training history.</b> Validation loss is lowest at epoch 4 and the saved model comes from that epoch.
After it, training accuracy keeps rising while validation accuracy stays near 0.95, a mild sign of overfitting.</td>
</tr>
</table>

## Known limitations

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

## Changes from the earlier version

The earlier version reached 99.7% under an evaluation that allowed shortcuts: hand-made features such as `https` and
`www` flags separated the classes without the URL being read closely, and the same sites appeared in both training and
test data. This rebuild splits the data by registered domain, removes those features, masks the site name, and evaluates
on a separate external test set. The figures reported here are lower than the earlier ones because they measure
performance on unseen data.

## Repository layout

```
src/        model, preprocessing, training, baselines, evaluation, plotting, link extraction and data-build scripts
results/    figures for the final model (confusion matrix, ROC curve, results by group, baseline comparison, training curves)
models/     v6_final: model.keras, vocab.json, config.json (threshold 0.4150), metrics.json
```

Data files are not stored here. They are built from public sources with the scripts in `src/`:
Tranco list (legitimate sites), PhishTank and Phishing.Database (phishing), plus a small set of hard-negative legitimate login pages.

## Scanning text for links

`src/scan_text.py` finds every link in a piece of text and scores each one with the model. It also finds
obfuscated links (`hxxps://site[.]com`), `www` links, markdown links and JSON text (`src/extract_urls.py`).
It reads the link text only and never opens a link. Each link is labelled `PHISHING` or `ok`; bare links with no path
(for example `https://example.com`) are labelled `UNSURE`, because the model cannot judge them reliably (see Known limits).

```
python src/scan_text.py --model models/v6_final --text "login at hxxps://paypal-secure-login[.]xyz/verify or see https://github.com/login"
```

Live mode (the model loads once, then paste messages one at a time; an empty line quits):

```
python src/scan_text.py --model models/v6_final --live
```

## Training (optional)

Only needed to rebuild the model. The datasets are not stored here; build them with the scripts in `src/`
(`build_dataset_v2.py`, `crawl_links.py`, `make_fresh_test.py`). In PowerShell:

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
