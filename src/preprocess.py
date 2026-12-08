"""Preprocessing for the dual-stream URL classifier.

EXPERIMENT 1: the domain name is masked in the word (structure) stream only.

Two views of every URL:
  * character sequence  -> obfuscation, odd symbols, typos
  * structure tokens    -> host / path / query segments (words, digits, symbols)

Design choices (so the model cannot cheat):
  * the scheme (http/https) is removed before anything else
  * no hand-crafted keyword or length features
  * vocabularies are built from the training split only
  * splits are grouped by registered domain, so a domain never appears in
    both training and evaluation
"""
import re
from collections import Counter
from urllib.parse import urlsplit

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

PAD, OOV = 0, 1
CHAR_MAXLEN = 200
WORD_MAXLEN = 64

MULTI_PART_SUFFIXES = {
    "co.uk", "org.uk", "gov.uk", "ac.uk", "com.au", "org.au", "gov.au", "edu.au", "net.au",
    "co.nz", "org.nz", "govt.nz", "co.za", "org.za", "gov.za", "co.in", "net.in", "org.in",
    "gov.in", "com.br", "gov.br", "co.jp", "or.jp", "ne.jp", "go.jp", "com.cn", "gov.cn",
    "com.mx", "com.tr", "com.ar", "com.sg", "com.hk", "com.tw", "co.kr", "co.id", "com.pk",
    "com.ng", "com.eg", "co.il", "com.ua",
}
# Hosting platforms where each customer gets its own subdomain: group by the
# customer's subdomain, not the whole platform, or every site lands in one group.
PRIVATE_SUFFIXES = {
    "web.app", "firebaseapp.com", "repl.co", "replit.dev", "weeblysite.com", "ipfs.io",
    "github.io", "netlify.app", "vercel.app", "pages.dev", "herokuapp.com", "blogspot.com",
    "wixsite.com", "glitch.me", "000webhostapp.com", "ngrok.io", "appspot.com",
}
# Country-code domains usually put one of these generic labels before the 2-letter
# country code (ac.in, com.vn, co.th ...). Treat "<label>.<cc>" as the public suffix.
GENERIC_SLDS = {
    "co", "com", "org", "net", "gov", "edu", "ac", "or", "ne", "go", "gob", "gouv",
    "mil", "nic", "sch", "govt", "ltd", "plc", "gv", "web", "info", "biz", "int",
}
_TOKEN_RE = re.compile(r"[a-z]+|\d+|[^a-z\d\s]")
_IP_RE = re.compile(r"\d{1,3}(\.\d{1,3}){3}")


def normalize(url: str) -> str:
    url = str(url).strip().lower()
    url = re.sub(r"^[a-z][a-z0-9+.-]*://", "", url)  # drop scheme
    url = re.sub(r"^www\d*\.", "", url)
    return url


def registered_domain(url: str) -> str:
    host = urlsplit("//" + normalize(url)).hostname or ""
    if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host):
        return host  # IP address: keep whole, so different IPs are different groups
    parts = host.split(".")
    last2 = ".".join(parts[-2:])
    if len(parts) >= 3 and (last2 in MULTI_PART_SUFFIXES or last2 in PRIVATE_SUFFIXES):
        return ".".join(parts[-3:])
    if len(parts) >= 4 and ".".join(parts[-3:]) in PRIVATE_SUFFIXES:
        return ".".join(parts[-4:])
    if len(parts) >= 3 and len(parts[-1]) == 2 and parts[-2] in GENERIC_SLDS:
        return ".".join(parts[-3:])
    return last2 if len(parts) >= 2 else host


def char_tokens(url: str):
    return list(normalize(url))[:CHAR_MAXLEN]


def host_tokens(url: str, netloc: str):
    """Host tokens with the site's own name replaced by one placeholder.

    Subdomains, suffix (.com, .co.uk, .github.io) and port are kept.
    A bare IP address becomes a single <ip> token.
    """
    domain = registered_domain(url)
    start = netloc.rfind("@") + 1  # skip any user@ part
    pos = netloc.rfind(domain, start) if domain else -1
    if pos < 0:
        return _TOKEN_RE.findall(netloc)
    if _IP_RE.fullmatch(domain):
        name, mark = domain, "<ip>"
    else:
        name, mark = domain.split(".")[0], "<dom>"
    return (_TOKEN_RE.findall(netloc[:pos]) + [mark]
            + _TOKEN_RE.findall(netloc[pos + len(name):]))


def word_tokens(url: str):
    parts = urlsplit("//" + normalize(url))
    toks = ["<host>"] + host_tokens(url, parts.netloc)
    toks += ["<path>"] + _TOKEN_RE.findall(parts.path)
    if parts.query:
        toks += ["<query>"] + _TOKEN_RE.findall(parts.query)
    return toks[:WORD_MAXLEN]


def build_vocab(sequences, min_count=1, max_size=None):
    counts = Counter(t for seq in sequences for t in seq)
    items = [t for t, n in counts.most_common() if n >= min_count]
    if max_size:
        items = items[:max_size]
    return {t: i + 2 for i, t in enumerate(items)}  # 0 = pad, 1 = unknown


def encode(sequences, vocab, maxlen):
    out = np.zeros((len(sequences), maxlen), dtype=np.int32)
    for i, seq in enumerate(sequences):
        ids = [vocab.get(t, OOV) for t in seq][:maxlen]
        out[i, : len(ids)] = ids
    return out


def group_split(df, seed=42):
    """80/10/10 split where each registered domain lives in exactly one part."""
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    tr_idx, rest_idx = next(gss.split(df, groups=df["domain"].values))
    train, rest = df.iloc[tr_idx], df.iloc[rest_idx]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    va_idx, te_idx = next(gss2.split(rest, groups=rest["domain"].values))
    return train, rest.iloc[va_idx], rest.iloc[te_idx]
