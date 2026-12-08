"""Build train.csv and test.csv from the downloaded sources.

Inputs (in --data-dir):
  tranco_top1m.csv         rank,domain           -> legitimate (train + test)
  phishtank_verified.csv   needs a 'url' column  -> phishing (train)
  phishing_database.txt    one URL per line     -> phishing (test)
  hard_negatives.csv       url,label            -> legitimate (test)

Optional --links-csv (made by crawl_links.py, columns domain,url):
  legitimate URLs become real pages from each site (homepage + internal links),
  so legitimate and phishing URLs look alike in structure.

Outputs (in --out-dir): train.csv, test.csv, dataset_stats.txt
"""
import argparse
import os
import re
import sys
from collections import Counter

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import registered_domain  # noqa: E402

SEED = 42


def read_tranco(path):
    df = pd.read_csv(path, header=None, names=["rank", "domain"])
    return df["domain"].astype(str).str.strip().str.lower().drop_duplicates().tolist()


def read_phishtank(path):
    df = pd.read_csv(path, usecols=["url"])
    return df["url"].dropna().astype(str).str.strip().drop_duplicates().tolist()


def read_lines(path):
    with open(path, encoding="utf-8", errors="ignore") as f:
        urls = [line.strip() for line in f if line.strip().startswith("http")]
    return list(dict.fromkeys(urls))


def shape(url):
    u = url.lower()
    return {
        "https": u.startswith("https://"),
        "www": "://www." in u,
        "path": bool(re.search(r"://[^/]+/.+", u)),
        "query": "?" in u,
        "ip": bool(re.search(r"://\d+\.\d+\.\d+\.\d+", u)),
    }


def report(name, urls, labels):
    lines = [f"== {name} ({len(urls)} URLs) =="]
    for lab in (0, 1):
        sub = [u for u, l in zip(urls, labels) if l == lab]
        if not sub:
            continue
        shares = {k: sum(shape(u)[k] for u in sub) / len(sub) for k in ["https", "www", "path", "query", "ip"]}
        lines.append(f"  label {lab} (n={len(sub)}): " + ", ".join(f"{k} {v:.0%}" for k, v in shares.items()))
    return "\n".join(lines)


def take(domains, by_dom, count):
    """Collect crawled URLs domain by domain until `count` are reached."""
    urls, n_domains = [], 0
    for dom in domains:
        if len(urls) >= count:
            break
        urls.extend(by_dom[dom])
        n_domains += 1
    return urls[:count], n_domains


def cap_per_domain(urls, k, seen=None):
    """Keep at most k URLs per registered domain (k=0 keeps everything)."""
    if not k:
        return list(urls)
    seen = Counter() if seen is None else seen
    out = []
    for u in urls:
        d = registered_domain(u)
        if seen[d] < k:
            out.append(u)
            seen[d] += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--links-csv", help="domain,url file from crawl_links.py")
    ap.add_argument("--train-phish", type=int, default=30000)
    ap.add_argument("--train-legit", type=int, default=30000)
    ap.add_argument("--test-phish", type=int, default=5000)
    ap.add_argument("--test-legit", type=int, default=5000,
                    help="URL count for the legitimate test set (links mode)")
    ap.add_argument("--test-legit-domains", type=int, default=5000,
                    help="domain count for the legitimate test set (bare-homepage mode)")
    ap.add_argument("--extra-phish-pdb", type=int, default=0,
                    help="add this many extra Phishing.Database URLs to TRAINING (test stays identical)")
    ap.add_argument("--cap-per-domain", type=int, default=0,
                    help="max training phishing URLs per registered domain (0 = no cap)")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    d = args.data_dir

    tranco = read_tranco(os.path.join(d, "tranco_top1m.csv"))
    pt = read_phishtank(os.path.join(d, "phishtank_verified.csv"))
    pdb = read_lines(os.path.join(d, "phishing_database.txt"))
    hard = pd.read_csv(os.path.join(d, "hard_negatives.csv"))
    hard = hard[["url", "label"]].drop_duplicates("url")

    rng = pd.Series(tranco).sample(frac=1, random_state=SEED).tolist()

    # Training phishing first, so legitimate sites can be kept away from its domains.
    train_phish = pd.Series(pt).sample(n=min(args.train_phish, len(pt)), random_state=SEED).tolist()
    train_phish_domains = {registered_domain(u) for u in train_phish}
    hard_domains = {registered_domain(u) for u in hard["url"]}

    if args.links_csv:
        links = pd.read_csv(args.links_csv).dropna().drop_duplicates("url")
        # Keep only pages that really belong to the site they were collected for.
        own = links["domain"].map(lambda x: registered_domain(f"https://{x}/"))
        links = links[links["url"].map(registered_domain) == own]
        by_dom = links.groupby("domain")["url"].apply(list).to_dict()
        excluded = train_phish_domains | hard_domains
        pool = [x for x in rng if x in by_dom and x not in excluded]
        test_legit, n_test = take(pool, by_dom, args.test_legit)
        train_legit, _ = take(pool[n_test:], by_dom, args.train_legit)
    else:
        test_legit_domains = rng[: args.test_legit_domains]
        train_legit_domains = rng[args.test_legit_domains: args.test_legit_domains + args.train_legit]
        test_legit = [f"https://{x}/" for x in test_legit_domains]
        train_legit = [f"https://{x}/" for x in train_legit_domains]

    train_legit_domain_set = {registered_domain(u) for u in train_legit}

    # Test phishing from Phishing.Database: drop anything that also appears in training.
    train_phish_set = set(train_phish)
    pdb_clean = [u for u in pdb
                 if u not in train_phish_set
                 and registered_domain(u) not in train_phish_domains
                 and registered_domain(u) not in train_legit_domain_set]
    test_phish = pd.Series(pdb_clean).sample(n=min(args.test_phish, len(pdb_clean)), random_state=SEED).tolist()

    # Optional: more training phishing from Phishing.Database, never from the test set's
    # URLs or domains, nor from legitimate or hard-negative domains; cap URLs per domain.
    test_phish_set = set(test_phish)
    blocked = ({registered_domain(u) for u in test_phish} | train_legit_domain_set | hard_domains
               | {registered_domain(u) for u in test_legit})
    seen = Counter()
    train_phish = cap_per_domain(train_phish, args.cap_per_domain, seen)
    n_pt = len(train_phish)
    if args.extra_phish_pdb:
        pool = [u for u in pdb if u not in test_phish_set and u not in train_phish_set
                and registered_domain(u) not in blocked]
        pool = pd.Series(pool).sample(frac=1, random_state=SEED).tolist()
        extra = cap_per_domain(pool, args.cap_per_domain, seen)[: args.extra_phish_pdb]
        train_phish = train_phish + extra
    print(f"training phishing: {n_pt} from PhishTank + {len(train_phish) - n_pt} from Phishing.Database")

    train = pd.DataFrame({"url": train_legit + train_phish,
                          "label": [0] * len(train_legit) + [1] * len(train_phish)})
    test = pd.concat([
        pd.DataFrame({"url": test_legit, "label": 0, "source": "tranco_holdout"}),
        pd.DataFrame({"url": hard["url"], "label": hard["label"].astype(int), "source": "hard_negatives"}),
        pd.DataFrame({"url": test_phish, "label": 1, "source": "phishing_database"}),
    ], ignore_index=True)
    test = test[~test["url"].isin(set(train["url"]))].reset_index(drop=True)
    train = train.sample(frac=1, random_state=SEED).reset_index(drop=True)

    train_dom = {registered_domain(u) for u in train["url"]}
    test_dom = {registered_domain(u) for u in test["url"]}
    shared = sorted(train_dom & test_dom)
    overlap = f"domain overlap train/test: {len(shared)}"
    if shared:
        overlap += f" (examples: {', '.join(shared[:15])})"

    stats = [report("TRAIN", train["url"].tolist(), train["label"].tolist()),
             report("TEST", test["url"].tolist(), test["label"].tolist()),
             overlap]
    text = "\n\n".join(stats)
    print(text)

    train.to_csv(os.path.join(args.out_dir, "train.csv"), index=False)
    test.to_csv(os.path.join(args.out_dir, "test.csv"), index=False)
    with open(os.path.join(args.out_dir, "dataset_stats.txt"), "w") as f:
        f.write(text + "\n")
    print(f"\nWrote train.csv ({len(train)}) and test.csv ({len(test)}) to {args.out_dir}")


if __name__ == "__main__":
    main()
