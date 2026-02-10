import sys, re

inp = sys.argv[1]
out = sys.argv[2]

keep = []
for line in open(inp, "r", encoding="utf-8").read().splitlines():
    s = line.strip()
    if not s or s.startswith("#"):
        continue
    if re.match(r"^[A-Za-z0-9_.-]+==[^=]+$", s):
        keep.append(s)

with open(out, "w", encoding="utf-8") as f:
    f.write("\n".join(keep) + ("\n" if keep else ""))

print(f"[OK] wrote {len(keep)} constraints -> {out}")

