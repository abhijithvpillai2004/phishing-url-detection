"""Find every link in a piece of text and score each one with the PhishGuard model.

Usage:
  python scan_text.py --model models/v6_final --text "check hxxps://evil[.]example[.]com/login now"
  python scan_text.py --model models/v6_final --file message.txt
  python scan_text.py --model models/v6_final --live      (paste messages one at a time; empty line to quit)

Prints one line per link: score and PHISHING / ok. The model reads URL text only,
so bare links (https://example.com with no path) are labelled UNSURE instead of PHISHING / ok.
"""
import argparse
import os
import sys
from urllib.parse import urlsplit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_urls import extract_urls  # noqa: E402
from predict import Detector  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="folder with model.keras, vocab.json, config.json")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--text")
    g.add_argument("--file")
    g.add_argument("--live", action="store_true", help="read messages from the keyboard or a pipe, one per line")
    a = ap.parse_args()
    det = Detector(a.model)

    def scan(text):
        urls = extract_urls(text)
        if not urls:
            print("no links found")
        for u in urls:
            r = det.is_phishing(u)
            sp = urlsplit(u)
            bare = sp.path in ("", "/") and not sp.query
            label = "UNSURE" if bare else ("PHISHING" if r["phishing"] else "ok")
            note = "  (bare link: the model cannot judge it reliably)" if bare else ""
            print(f"{r['score']:.3f}  {label:8}  {u}{note}")

    if a.live:
        print("Paste a message and press Enter. Empty line to quit.")
        while True:
            try:
                line = input("> ")
            except EOFError:
                break
            if not line.strip():
                break
            scan(line)
    else:
        scan(a.text if a.text is not None else open(a.file, encoding="utf-8", errors="ignore").read())


if __name__ == "__main__":
    main()
