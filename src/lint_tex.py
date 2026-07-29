import re, os, sys
from collections import Counter

os.chdir(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "paper"))
t = open("paper_en.tex", encoding="utf-8").read()

begins = re.findall(r"\\begin\{(\w+\*?)\}", t)
ends = re.findall(r"\\end\{(\w+\*?)\}", t)
cb, ce = Counter(begins), Counter(ends)
print("ENV imbalance:", {k: (cb[k], ce[k]) for k in set(cb) | set(ce) if cb[k] != ce[k]} or "none")

labels = set(re.findall(r"\\label\{([^}]+)\}", t))
refs = set(re.findall(r"\\ref\{([^}]+)\}", t))
print("refs missing labels:", refs - labels or "none")
print("unused labels:", labels - refs or "none")

bibs = set(re.findall(r"\\bibitem\{([^}]+)\}", t))
cites = set()
for m in re.findall(r"\\cite\{([^}]+)\}", t):
    cites.update(c.strip() for c in m.split(","))
print("cites missing bibitem:", cites - bibs or "none")
print("unused bibitems:", bibs - cites or "none")

for m in re.findall(r"\\input\{([^}]+)\}", t):
    print("input", m, "->", "OK" if os.path.exists(m) else "MISSING")
for m in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", t):
    print("graphic", m, "->", "OK" if os.path.exists(m) else "MISSING")

print("brace balance {-}:", t.count("{") - t.count("}"))
# count unescaped dollars
dollars = len(re.findall(r"(?<!\\)\$", t))
print("unescaped $ even:", dollars % 2 == 0, f"({dollars})")

# check tables too
for f in os.listdir("tables"):
    tt = open(os.path.join("tables", f)).read()
    b = tt.count(r"\begin{tabular}"); e = tt.count(r"\end{tabular}")
    print(f"table {f}: tabular {b}/{e}", "OK" if b == e == 1 else "CHECK")
