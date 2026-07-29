"""Check every bibitem is cited and every cite resolves."""
import re, os, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for fname in ["paper_en.tex"]:
    t = open(os.path.join(ROOT, "paper", fname), encoding="utf-8").read()
    body = t.split(r"\begin{thebibliography}")[0]
    bibs = re.findall(r"\\bibitem\{([^}]+)\}", t)
    cites = set()
    for m in re.findall(r"\\cite\{([^}]+)\}", body):
        cites.update(c.strip() for c in m.split(","))
    uncited = [b for b in bibs if b not in cites]
    unknown = sorted(cites - set(bibs))
    dupes = [b for b in set(bibs) if bibs.count(b) > 1]
    print(f"=== {fname}: {len(bibs)} referans, {len(cites)} farklı atıf")
    print(f"    atıfsız referans : {uncited or 'yok'}")
    print(f"    karşılıksız atıf : {unknown or 'yok'}")
    print(f"    mükerrer bibitem : {dupes or 'yok'}")
    yrs = re.findall(r"\\bibitem\{[^}]+\}.*?((?:19|20)\d\d)\.?\s*$", t, re.M)
    recent = sum(1 for y in re.findall(r"\\bibitem\{[^}]+\}[^\n]*", t)
                 for m in [re.findall(r"\b(20[0-9]{2})\b", y)] if m and max(int(x) for x in m) >= 2024)
    print(f"    2024+ referans   : {recent}")
