# CPU-only per-layer weight analysis of LatentSync 1.6 UNet: relative Frobenius error of W8 (per-out-channel),
# W4 (group 128) and low-rank SVD at 0.9/0.7/0.5 of break-even rank. Writes layer_sensitivity.csv (to OUT dir, e.g. Drive).
import torch, csv, os, sys, time
from huggingface_hub import hf_hub_download
OUT = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(OUT, exist_ok=True)
p = hf_hub_download("ByteDance/LatentSync-1.6", "latentsync_unet.pt")
sd = torch.load(p, map_location="cpu", weights_only=False)
sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
def qerr(w, bits, g):
    w2 = w.reshape(w.shape[0], -1); nc = w2.shape[1]; gg = nc if g == 0 else g; pad = (-nc) % gg
    if pad: w2 = torch.cat([w2, torch.zeros(w2.shape[0], pad)], 1)
    x = w2.reshape(w2.shape[0], -1, gg); qmax = 2 ** (bits - 1) - 1
    sc = x.abs().amax(-1, keepdim=True).clamp(min=1e-8) / qmax
    xq = (x / sc).round().clamp(-qmax - 1, qmax) * sc
    return ((x - xq).norm() / x.norm()).item()
fn = f"{OUT}/layer_sensitivity.csv"; done = set()
if os.path.exists(fn): done = {r["name"] for r in csv.DictReader(open(fn))}
f = open(fn, "a", newline=""); w = csv.writer(f)
if not done: w.writerow(["name", "shape", "numel", "w8_err", "w4g128_err", "svd90_err", "svd70_err", "svd50_err"])
t0 = time.time(); n = 0
for k, v in sd.items():
    if not k.endswith("weight") or v.ndim < 2 or v.numel() < 100000 or k in done: continue
    wt = v.float(); row = [k, "x".join(map(str, v.shape)), v.numel(), qerr(wt, 8, 0), qerr(wt, 4, 128)]
    if v.ndim == 2 and min(v.shape) >= 320:
        S = torch.linalg.svdvals(wt); e2 = (S ** 2); tot = e2.sum()
        be = v.shape[0] * v.shape[1] / (v.shape[0] + v.shape[1])
        for fr in (0.9, 0.7, 0.5):
            r = max(8, int(fr * be)); row.append(((e2[r:].sum() / tot).sqrt()).item())
    else: row += ["", "", ""]
    w.writerow(row); f.flush(); n += 1
    if n % 20 == 0: print(n, k, round(time.time() - t0), "s", flush=True)
print("DONE", n, "layers")
