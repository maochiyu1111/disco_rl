import re, sys

base_req = sys.argv[1]
other_req = sys.argv[2]
out_path  = sys.argv[3]

SKIP = {
    "torch","torchvision","torchaudio","triton",
    "transformers","tokenizers","accelerate","diffusers",
    "xformers","bitsandbytes","peft","safetensors",
}

def parse(path):
    out = {}
    for line in open(path, "r", encoding="utf-8").read().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        m = re.match(r"^([A-Za-z0-9_.-]+)==(.+)$", s)
        if not m:
            continue
        name = m.group(1).lower()
        out[name] = s
    return out

base  = parse(base_req)
other = parse(other_req)

missing = []
for name, spec in other.items():
    if name in SKIP:
        continue
    if name not in base:
        missing.append(spec)

with open(out_path, "w", encoding="utf-8") as f:
    f.write("\n".join(sorted(missing)) + ("\n" if missing else ""))

print(f"[OK] wrote {len(missing)} missing -> {out_path}")
