"""Pull links out of free text so each one can be scored by the model.

Handles plain links, www links, defanged links (hxxp, [.], (.), [dot]),
markdown links and Jira ADF JSON. Returns at most 20 distinct links.

Usage:
  python extract_urls.py "see hxxps://evil[.]example[.]com/login and https://github.com"
"""
import json
import re
import sys


MAX_URLS = 20
_TRAIL = ".,;:!?'\"]}>"

_URL_RE = re.compile(r"https?://[^\s<>\"'`\\]+", re.I)
_WWW_RE = re.compile(r"(?<![\w/.@-])www\.[^\s<>\"'`\\]+", re.I)
# defanged host without a scheme, e.g.  evil[.]example[.]com/login
_DEFANGED_HOST_RE = re.compile(r"(?<![\w/.@\]-])[a-z0-9-]+(?:\[\.\][a-z0-9-]+)+(?:/[^\s<>\"'`\\]*)?", re.I)


# ----------------------------------------------------------------- extraction
def refang(text: str) -> str:
    """Turn defanged text (hxxp, [.], (.), [dot], [://]) back into normal links."""
    t = re.sub(r"hxxp", "http", text, flags=re.I)
    t = re.sub(r"\[:?//\]|\[:\]//", "://", t)
    t = re.sub(r"\[\s*(?:\.|dot)\s*\]|\(\s*(?:\.|dot)\s*\)", ".", t, flags=re.I)
    return t


def _clean(u: str) -> str:
    u = u.strip()
    while u and u[-1] in _TRAIL:
        u = u[:-1]
    while u.endswith(")") and u.count(")") > u.count("("):
        u = u[:-1]
    return u


def text_from_adf(node) -> str:
    """Collect text and link targets from a Jira ADF document (dict, list or JSON string)."""
    if isinstance(node, str):
        try:
            node = json.loads(node)
        except ValueError:
            return node
    out = []

    def walk(n):
        if isinstance(n, list):
            for x in n:
                walk(x)
        elif isinstance(n, dict):
            if isinstance(n.get("text"), str):
                out.append(n["text"])
            attrs = n.get("attrs") or {}
            for key in ("href", "url"):
                if isinstance(attrs.get(key), str):
                    out.append(attrs[key])
            for m in n.get("marks") or []:
                href = (m.get("attrs") or {}).get("href")
                if isinstance(href, str):
                    out.append(href)
            for v in n.values():
                if isinstance(v, (list, dict)):
                    walk(v)

    walk(node)
    return "\n".join(out)


def extract_urls(text: str, max_urls: int = MAX_URLS):
    """Return up to max_urls distinct links found in plain text, defanged text or ADF JSON."""
    if not isinstance(text, str):
        text = text_from_adf(text)
    elif text.lstrip().startswith("{") and '"type"' in text[:200]:
        text = text_from_adf(text)
    raw = refang(text)
    found = [(m.start(), m.group()) for m in _URL_RE.finditer(raw)]
    found += [(m.start(), "https://" + m.group()) for m in _WWW_RE.finditer(raw)]
    for m in _DEFANGED_HOST_RE.finditer(text):
        found.append((m.start(), "https://" + refang(m.group())))
    seen, urls = set(), []
    for _, u in sorted(found, key=lambda x: x[0]):
        u = _clean(u)
        key = u.lower().rstrip("/")
        if len(u) > 8 and key not in seen:
            seen.add(key)
            urls.append(u)
    return urls[:max_urls]




if __name__ == "__main__":
    import sys
    for u in extract_urls(" ".join(sys.argv[1:])):
        print(u)
