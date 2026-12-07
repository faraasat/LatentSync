"""Paired analysis of results/latentsync/hdtf_eval_summary.csv per docs/research/latentsync-hdtf-protocol-2026-11-28.md. Usage: python analyze_hdtf.py summary.csv [kid.json]"""
import sys, json, numpy as np, pandas as pd
from scipy.stats import wilcoxon
df = pd.read_csv(sys.argv[1]); df = df[df.ok == True]
need = set(df.config.unique()); piv = df.pivot_table(index="clip", columns="config", values="sync_conf")
ok = piv.dropna().index; df = df[df["clip"].isin(ok)]; print("clips with all configs:", len(ok), "of", df["clip"].nunique() if len(ok) == 0 else piv.shape[0])
rng = np.random.default_rng(0)
def boot(d, B=10000): m = np.array([rng.choice(d, len(d)).mean() for _ in range(B)]); return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)
rows = []
for metric in ["sync_conf", "lse_d", "psnr_src", "lpips_src", "sec", "peak_gb", "size_mb", "t_unet", "t_decode", "sharp_ratio", "psnr_ref", "lpips_ref", "dL_ref", "da_ref", "db_ref", "sat_ratio_ref", "flicker_ratio"]:
    if metric not in df: continue
    p = df.pivot_table(index="clip", columns="config", values=metric)
    for cfg in [c for c in ["s10", "s10_w8all", "combo"] if c in p]:
        if metric in ("sharp_ratio", "psnr_ref", "lpips_ref", "dL_ref", "da_ref", "db_ref", "sat_ratio_ref", "flicker_ratio"): d = p[cfg].dropna().values; tag = f"{cfg} (vs base20 ref)"
        else: d = (p[cfg] - p["base20"]).dropna().values; tag = f"{cfg} - base20"
        if len(d) < 3: continue
        m, lo, hi = boot(d); w = wilcoxon(d).pvalue if metric not in ("sharp_ratio",) and np.any(d != 0) else float("nan")
        rows.append(dict(metric=metric, contrast=tag, n=len(d), mean=m, ci_lo=lo, ci_hi=hi, wilcoxon_p=w))
out = pd.DataFrame(rows); pd.set_option("display.width", 200); print(out.round(4).to_string(index=False))
out.to_csv(sys.argv[1].replace(".csv", "_stats.csv"), index=False)
r = out[(out.metric == "sync_conf") & (out.contrast == "combo - base20")]
if len(r): print("PRIMARY non-inferiority (margin -0.5): lower CI =", round(float(r.ci_lo.iloc[0]), 3), "->", "NON-INFERIOR" if float(r.ci_lo.iloc[0]) > -0.5 else "NOT shown")
if len(sys.argv) > 2: print(json.dumps(json.load(open(sys.argv[2])), indent=1))
