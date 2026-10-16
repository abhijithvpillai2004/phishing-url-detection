# Dynamic Multi-Granular Phishing URL Detection (BiLSTM–Transformer Hybrid)

A deep learning system that classifies URLs as phishing or legitimate by reading each URL at **multiple granularities**: character-level patterns (obfuscation, typos, odd symbols) and word/structure-level tokens (domain, path, query). Built as a Deep Learning course project (2025) and benchmarked against Logistic Regression and a BiLSTM-only baseline.

## Highlights
- **Hybrid architecture:** character-level BiLSTM stream + word-level Transformer encoder stream + handcrafted URL features, fused and passed to a dense classifier
- **99.68% accuracy, 0.9998 ROC-AUC** on a held-out test set (6,000 URLs), vs. 88.9% for the TF-IDF Logistic Regression baseline and 88.5% for BiLSTM-only
- **Dynamic URL extraction:** scrapes the links from a live web page and classifies each one

## Results

Test set: 6,000 URLs (balanced, stratified split).

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression (TF-IDF char n-grams) | 0.8887 | 0.8399 | 0.9603 | 0.8961 | 0.9407 |
| BiLSTM only | 0.8848 | 0.8305 | 0.9670 | 0.8936 | 0.9327 |
| **Hybrid BiLSTM–Transformer** | **0.9968** | **0.9944** | **0.9993** | **0.9968** | **0.9998** |

| ROC curves | Hybrid confusion matrix |
|---|---|
| ![ROC](results/roc_curve_comparison.png) | ![CM](results/hybrid_confusion_matrix.png) |

More plots (EDA, training curves, model comparison, inference time) are in [`results/`](results/).

## Approach

**Preprocessing:** lowercase, strip protocol (`http(s)://`) and `www.`, regex cleanup.

**Dual tokenization**
- Character-level (max length 200) → captures obfuscation, typos, character substitution
- Word-level (max length 50) → captures domain structure, path and query semantics

**Hybrid model** (~2.4M parameters)
1. *Stream 1 – Character BiLSTM:* Embedding → 2× Bidirectional LSTM → Dense(64)
2. *Stream 2 – Word Transformer:* Embedding → 2× Transformer encoder blocks (multi-head self-attention, 2 heads) → Global average pooling → Dense(64)
3. *Stream 3 – Handcrafted features:* URL length, digit count, special-character count, IP-in-URL flag, HTTPS flag, suspicious-keyword flag → Dense(32) → Dense(16)
4. *Fusion:* concatenate all streams → Dense(128) → Dense(64) → sigmoid

**Training:** Adam, binary cross-entropy, dropout (0.2–0.5), early stopping, `ReduceLROnPlateau`. 80/10/10 stratified train/val/test split.

## Dataset
[PhiUSIIL Phishing URL Dataset](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) (UCI ML Repository), 235,795 URLs. Because of Colab compute limits, experiments use a **class-balanced random sample of 60,000 URLs** (30,000 per class). The dataset is not included in this repo; download the CSV into `data/`.

## How to run
```bash
git clone https://github.com/abhijithvpillai2004/phishing-url-detection.git
cd phishing-url-detection
pip install -r requirements.txt
# download PhiUSIIL_Phishing_URL_Dataset.csv into data/
jupyter notebook notebooks/phishing_url_detection.ipynb
```
The notebook was developed on Google Colab (GPU) and loads the dataset from Google Drive. Change `file_path` in the data-loading cell to `data/PhiUSIIL_Phishing_URL_Dataset.csv` to run locally.

## Limitations
- PhiUSIIL is known to be highly separable, so very high scores are common on it. Performance on URLs from other sources has not been evaluated.
- Hand-picked demo URLs (e.g. short generic domains) are out of distribution, so single-URL predictions on them are less reliable than the test-set metrics suggest.
- Tokenizers are fit before the train/test split; a stricter pipeline would fit them on training data only.

## Future work
Browser extension for real-time checking, evaluation on additional datasets, and a hosted inference API.

## Tech stack
Python, TensorFlow/Keras, scikit-learn, Pandas, NumPy, Matplotlib, Seaborn, BeautifulSoup
