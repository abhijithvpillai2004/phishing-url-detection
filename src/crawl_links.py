"""Crawl homepages of Tranco sites and save their internal links.

Why: legitimate training URLs were bare homepages (https://site.com/), while phishing
URLs have paths. This collects real same-site pages (e.g. https://site.com/about) so
legitimate URLs look structurally like real URLs.

Run (on your PC, takes roughly 30-60 minutes for 15000 sites):
  python crawl_links.py --tranco "D:\\phish-data\\new dataset\\tranco_top1m.csv" --out "D:\\phish-data\\built\\site_links.csv"

Output: site_links.csv with columns domain,url
"""
import argparse
import csv
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urldefrag, urljoin, urlsplit

import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import registered_domain  # noqa: E402

SEED = 42
HEADERS = {"User-Agent": "Mozilla/5.0 (academic phishing-detection research; contact: student project)"}
HREF_RE = re.compile(r"""href\s*=\s*["']([^"']+)["']""", re.I)
SKIP_PREFIXES = ("mailto:", "javascript:", "tel:", "data:", "#")
# Static files are not pages; phishing URLs almost never look like these, so keeping
# them would give the model an easy "legitimate" shortcut.
ASSET_EXTS = (".svg", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".bmp", ".css", ".js",
              ".mjs", ".map", ".json", ".xml", ".woff", ".woff2", ".ttf", ".eot", ".otf",
              ".mp4", ".webm", ".mp3", ".wav", ".zip", ".gz", ".rar", ".exe", ".dmg", ".apk")


def extract_links(html, base_url, site_domain, max_links):
    """Return up to max_links absolute URLs on the same registered domain as the site."""
    found = []
    for href in HREF_RE.findall(html):
        href = href.strip()
        if not href or href.lower().startswith(SKIP_PREFIXES):
            continue
        absolute, _ = urldefrag(urljoin(base_url, href))
        parts = urlsplit(absolute)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            continue
        if registered_domain(absolute) != site_domain:
            continue
        if parts.path in ("", "/") and not parts.query:
            continue  # the homepage itself is added separately
        if parts.path.lower().endswith(ASSET_EXTS):
            continue
        if absolute not in found:
            found.append(absolute)
        if len(found) >= max_links:
            break
    return found


def crawl_one(domain, max_links, timeout):
    """Return (domain, [homepage, internal links...]) or (domain, []) on any failure."""
    time.sleep(0.2)  # be polite: small delay per request
    base = f"https://{domain}/"
    try:
        r = requests.get(base, headers=HEADERS, timeout=timeout, allow_redirects=True)
        if r.status_code != 200 or "html" not in r.headers.get("Content-Type", "").lower():
            return domain, []
        site_domain = registered_domain(r.url)
        home = r.url
        links = extract_links(r.text[:2_000_000], r.url, site_domain, max_links - 1)
        return domain, [home] + links
    except Exception:
        return domain, []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tranco", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-domains", type=int, default=15000)
    ap.add_argument("--links-per-site", type=int, default=6, help="homepage + up to N-1 internal links")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=6.0)
    args = ap.parse_args()

    df = pd.read_csv(args.tranco, header=None, names=["rank", "domain"])
    domains = df["domain"].astype(str).str.strip().str.lower().drop_duplicates().tolist()
    # Same shuffle as build_dataset.py, so the crawled sites line up with the split.
    order = pd.Series(domains).sample(frac=1, random_state=SEED).tolist()[: args.max_domains]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    ok = 0
    with open(args.out, "w", newline="", encoding="utf-8") as f, ThreadPoolExecutor(args.workers) as ex:
        writer = csv.writer(f)
        writer.writerow(["domain", "url"])
        futures = [ex.submit(crawl_one, dom, args.links_per_site, args.timeout) for dom in order]
        for i, fut in enumerate(as_completed(futures), 1):
            dom, urls = fut.result()
            for u in urls:
                writer.writerow([dom, u])
            if urls:
                ok += 1
            if i % 500 == 0:
                print(f"{i}/{len(order)} done, {ok} sites with links so far", flush=True)
    print(f"Finished. {ok} of {len(order)} sites gave usable links. Saved {args.out}")


if __name__ == "__main__":
    main()
