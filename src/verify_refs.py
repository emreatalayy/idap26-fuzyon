"""Verify every bibitem in paper_en.tex against Crossref (authoritative)."""
import sys, re, json, time, urllib.request, urllib.parse, os
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
t = open(os.path.join(ROOT, "paper", "paper_en.tex"), encoding="utf-8").read()

chunks = re.split(r"\\bibitem\{", t)[1:]
refs = []
for c in chunks:
    key = c.split("}", 1)[0]
    txt = c.split("}", 1)[1]
    txt = re.split(r"\\bibitem|\\end\{thebibliography\}", txt)[0]
    doi = re.search(r"doi:\s*([^\s,}]+)", txt, re.I)
    refs.append((key, (doi.group(1).rstrip(".") if doi else ""), re.sub(r"\s+", " ", txt).strip()))

print("TOTAL bibitems:", len(refs))
for k, d, _ in refs:
    print(f"  {k}: {d or 'NO-DOI (classic)'}")


def cr_doi(doi):
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi)
    req = urllib.request.Request(url, headers={"User-Agent": "refcheck/1.0 (mailto:r@example.com)"})
    try:
        d = json.load(urllib.request.urlopen(req, timeout=25))["message"]
    except Exception as e:
        return {"err": str(e)}
    iss = d.get("issued", {}).get("date-parts", [[None]])[0][0]
    pub = d.get("published", {}).get("date-parts", [[None]])[0][0]
    return {
        "title": (d.get("title") or ["?"])[0],
        "auth": ", ".join(f"{a.get('given','?')} {a.get('family','?')}" for a in d.get("author", [])),
        "ven": (d.get("container-title") or ["?"])[0],
        "yr": pub or iss, "vol": d.get("volume", ""), "page": d.get("page", ""),
        "art": d.get("article-number", ""),
    }


print("\n" + "=" * 70 + "\nCROSSREF VERIFICATION (DOI-bearing refs)\n" + "=" * 70)
for k, doi, txt in refs:
    if not doi:
        continue
    m = cr_doi(doi)
    print(f"\n[{k}]  doi:{doi}")
    if "err" in m:
        print(f"   *** CROSSREF ERROR: {m['err']} ***")
    else:
        print(f"   title: {m['title']}")
        print(f"   auth : {m['auth']}")
        print(f"   ven  : {m['ven']} | vol {m['vol']} | p {m['page']} art {m['art']} | year {m['yr']}")
    print(f"   MYTEX: {txt[:200]}")
    time.sleep(0.5)
