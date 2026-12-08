"""Build a FRESH phishing test file from a new PhishTank download.

Keeps only phishing URLs submitted after --since, whose registered domain
was never in train_v3.csv or test.csv. Output: fresh_test.csv (url,label,source).
Run it next to preprocess.py (it uses the same registered_domain()).
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import registered_domain  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phishtank-csv", required=True, help="new PhishTank download")
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--test-csv", required=True)
    ap.add_argument("--since", required=True, help="YYYY-MM-DD, keep entries submitted after this")
    ap.add_argument("--cap-per-domain", type=int, default=3)
    ap.add_argument("--out", default="fresh_test.csv")
    ap.add_argument("--split-date", help="YYYY-MM-DD: entries submitted on or before go to --train-out (for retraining), "
                    "newer ones stay in --out (held-out test)")
    ap.add_argument("--train-out", default="fresh_train.csv")
    a = ap.parse_args()

    pt = pd.read_csv(a.phishtank_csv)
    print("downloaded rows:", len(pt))
    if "verified" in pt.columns:
        pt = pt[pt["verified"].astype(str).str.lower() == "yes"]
    t = pd.to_datetime(pt["submission_time"], utc=True, errors="coerce")
    pt = pt[t > pd.Timestamp(a.since, tz="UTC")]
    print("verified and submitted after", a.since, ":", len(pt))

    seen_urls, seen_doms = set(), set()
    for p in (a.train_csv, a.test_csv):
        df = pd.read_csv(p, usecols=["url"])
        seen_urls.update(df["url"].astype(str))
        seen_doms.update(registered_domain(u) for u in df["url"].astype(str))

    pt = pt.assign(_t=pd.to_datetime(pt["submission_time"], utc=True, errors="coerce"))
    pt = pt.dropna(subset=["url"]).assign(url=lambda d: d["url"].astype(str).str.strip())
    pt = pt.drop_duplicates("url").set_index("url")
    urls = pt.index.to_series()
    urls = urls[~urls.isin(seen_urls)]
    doms = urls.map(registered_domain)
    keep = ~doms.isin(seen_doms)
    print("dropped (domain already in train/test):", int((~keep).sum()))
    urls, doms = urls[keep], doms[keep]

    out = pd.DataFrame({"url": urls.values, "dom": doms.values, "_t": pt.loc[urls.values, "_t"].reset_index(drop=True)})
    if a.split_date:
        cut = pd.Timestamp(a.split_date, tz="UTC") + pd.Timedelta(days=1)
        old = out[out["_t"] < cut]
        new = out[out["_t"] >= cut]
        # a domain must be on one side only, so the test stays unseen
        new = new[~new["dom"].isin(set(old["dom"]))]
        parts = [("train", old, a.train_out), ("test", new, a.out)]
    else:
        parts = [("test", out, a.out)]
    for name, d, path in parts:
        d = d.sample(frac=1, random_state=42).groupby("dom").head(a.cap_per_domain)
        res = pd.DataFrame({"url": d["url"], "label": 1, "source": "phishtank_fresh_" + name})
        res.to_csv(path, index=False)
        print(f"wrote {path}: {len(res)} phishing URLs, {d['dom'].nunique()} distinct domains")


if __name__ == "__main__":
    main()
