#!/usr/bin/env python3
"""BD-PhishNet dataset builder. Real URLs only, from public feeds accessed 2026-12-12.
Sources:
 - Phishing.Database (GitHub, Phishing-Database/Phishing.Database) phishing-links-ACTIVE.txt
 - OpenPhish free feed https://openphish.com/feed.txt (300 URLs at access)
 - Tranco top-1m (https://tranco-list.eu) for legitimate domains
No live phishing site is visited; only URL strings are processed.
"""
import csv, json, random, re, zipfile
from pathlib import Path
from urllib.parse import urlparse

BASE = Path(__file__).parent
DATA = BASE / "data"
random.seed(42)

# Bangladesh-localization signals: brand names, institutions, transliterated words.
BD_KEYWORDS = [
    "bkash", "nagad", "upay", "surecash", "mycash",
    "bangladesh", "bangla", "dhaka", "chattogram", "chittagong", "khulna", "rajshahi",
    "sylhet", "barishal", "rangpur", "mymensingh", "cumilla", "narayanganj",
    "sonali", "janata", "agrani", "rupali", "pubali", "uttara-bank", "dutch-bangla", "dbbl",
    "bracbank", "brac-bank", "citybank", "easternbank", "ebl", "islami-bank", "ibbl",
    "IFIC".lower(), "southeastbank", "mercantile", "nccbank", "primebank", "trustbank",
    "bankasia", "onebank", "midlandbank", "meghnabank", "shahjalal", "al-arafah",
    "grameenphone", "banglalink", "robi", "teletalk", "airtel-bd",
    "daraz", "pathao", "chaldal", "rokomari", "evaly", "ajkerdeal",
    "prothomalo", "bdnews", "banglanews", "jugantor", "kalerkantho", "ittefaq",
    "e-passport", "epassport", "passport-gov", "brta", 
    
    "gov-bd", "govbd", ".bd-", "-bd.", "bd-",  # lookalike patterns, checked in host/path
]
# Short/generic words need boundaries on both sides (e.g. 'robi' must not match
# 'robinhood', 'ific' must not match 'verification' -- the left boundary handles
# the latter, the right boundary the former).
SHORT = {"tap", "nid", "ebl", "bcb", "bdt", "eid", "robi", "taka", "rocket",
         "sonali", "puja", "upay", "nagad", "bkash", "daraz", "dhaka", "bangla"}

def is_bd_localized(url: str):
    u = url.lower()
    try:
        host = urlparse(u if "://" in u else "http://" + u).netloc
    except Exception:
        host = ""
    if host.endswith(".bd") or ".bd." in host or host.endswith("bd.com") is False and False:
        return True, "bd_tld_or_host"
    tokens = [t for t in re.split(r"[^a-z0-9]+", u) if t]
    token_set = set(tokens)
    hits = []
    for kw in BD_KEYWORDS:
        if "-" in kw or "." in kw:
            if kw in u:
                hits.append(kw)
        elif kw in SHORT:
            if kw in token_set:
                hits.append(kw)
        elif any(t.startswith(kw) for t in token_set):
            hits.append(kw)
    # drop weak pattern hits if they are the only signal and not in host
    strong = [h for h in hits if h not in ("bd-", "-bd.", ".bd-", "govbd", "gov-bd")]
    if strong:
        return True, ";".join(sorted(set(strong))[:4])
    if hits and any(h in host for h in hits):
        return True, ";".join(sorted(set(hits))[:4])
    return False, ""

def load_lines(p):
    out = []
    with open(p, encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if s and not s.startswith("#"):
                out.append(s)
    return out

phishdb = load_lines(DATA / "phishdb_active.txt")
openphish = load_lines(DATA / "openphish_feed.txt")
print("phishdb raw", len(phishdb), "openphish raw", len(openphish))

# dedupe, keep http/https only
def clean(urls):
    seen, out = set(), []
    for u in urls:
        if not u.lower().startswith(("http://", "https://")):
            continue
        k = u.lower().rstrip("/")
        if k in seen:
            continue
        seen.add(k); out.append(u)
    return out

phish_all = clean(phishdb + openphish)
print("phishing deduped http(s)", len(phish_all))

bd_phish, general_phish = [], []
for u in phish_all:
    ok, why = is_bd_localized(u)
    (bd_phish if ok else general_phish).append((u, why))
print("BD-localized phishing", len(bd_phish), "general phishing", len(general_phish))
from collections import Counter
print(Counter(w.split(";")[0] for _, w in bd_phish).most_common(25))

# Legitimate: Tranco top-1m; BD legit = .bd domains in Tranco; general legit = top ranks
tranco = []
with zipfile.ZipFile(DATA / "tranco.zip") as z:
    with z.open("top-1m.csv") as f:
        for raw in f:
            parts = raw.decode().strip().split(",")
            if len(parts) == 2:
                tranco.append((int(parts[0]), parts[1]))
print("tranco", len(tranco))
bd_legit_domains = [d for r, d in tranco if d.endswith(".bd")]
print("tranco .bd domains", len(bd_legit_domains), bd_legit_domains[:20])

# Design (honest about small BD phishing count):
#  Main dataset: balanced general+BD phishing vs legit, with a 'localized' flag.
#  We take ALL BD-localized phishing, sample general phishing to reach target,
#  legit = all Tranco .bd (as https://www.<domain>/) + sampled top Tranco general.
TARGET_PHISH = 6000
bd_urls = [u for u, _ in bd_phish]
random.shuffle(general_phish)
n_general = max(0, TARGET_PHISH - len(bd_urls))
gen_urls = [u for u, _ in general_phish[:n_general]]
phish_rows = [(u, 1, 1, "phishing_database/openphish") for u in bd_urls] + \
             [(u, 1, 0, "phishing_database/openphish") for u in gen_urls]

bd_legit_urls = [f"https://www.{d}/" for d in bd_legit_domains]
# general legit: sample from top 100k ranks, excluding .bd
top_general = [d for r, d in tranco if r <= 100000 and not d.endswith(".bd")]
random.shuffle(top_general)
n_legit_needed = len(phish_rows)
gen_legit = [f"https://www.{d}/" for d in top_general[:max(0, n_legit_needed - len(bd_legit_urls))]]
legit_rows = [(u, 0, 1, "tranco_bd") for u in bd_legit_urls] + \
             [(u, 0, 0, "tranco_top100k") for u in gen_legit]

rows = phish_rows + legit_rows
random.shuffle(rows)
out_csv = BASE / "bd_phishnet_dataset.csv"
with open(out_csv, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["url", "label", "localized_bd", "source"])
    w.writerows(rows)

# BD-only subset file (localized phishing + BD legit) for the localized analysis
bd_rows = [r for r in rows if r[2] == 1]
with open(BASE / "bd_localized_subset.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["url", "label", "localized_bd", "source"])
    w.writerows(bd_rows)

stats = {
    "access_date": "2026-12-12",
    "phishdb_raw_lines": len(phishdb),
    "openphish_raw_lines": len(openphish),
    "phishing_deduped_https": len(phish_all),
    "bd_localized_phishing_found": len(bd_phish),
    "general_phishing_pool": len(general_phish),
    "tranco_total": len(tranco),
    "tranco_bd_domains": len(bd_legit_domains),
    "dataset_total": len(rows),
    "dataset_phishing": len(phish_rows),
    "dataset_legitimate": len(legit_rows),
    "dataset_bd_phishing": len(bd_urls),
    "dataset_general_phishing": len(gen_urls),
    "dataset_bd_legit": len(bd_legit_urls),
    "dataset_general_legit": len(gen_legit),
    "bd_subset_total": len(bd_rows),
    "bd_keyword_hits_top": Counter(w.split(";")[0] for _, w in bd_phish).most_common(25),
}
(BASE / "results" / "dataset_stats.json").write_text(json.dumps(stats, indent=2))
print(json.dumps(stats, indent=2))
