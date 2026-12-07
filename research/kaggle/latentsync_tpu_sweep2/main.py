# SWEEP 2 (2026-12-06): reruns of the two methods that ran out of TPU memory (FR=4) plus lora_sa_all and a longer head run.
# SWEEP (2026-12-05): 5 transfer-learning methods, one TPU session. v2 LoRA (all attn, lr 1e-5/2e-5) lowered LSE-C 48-79%; here we test gentler variants. Evaluate on GPU via merge+sync after.
# LatentSync transfer learning on TPU (PyTorch/XLA): LoRA on attention + zero-init mouth-gated residual head ("MouthHead").
# RETRAIN v2 (2026-12-01) after v1 destroyed sync: LoRA skips audio cross-attn K/V (in_features==384), frame-time-aligned 25 fps audio, lr 2e-5, r8, checkpoints every 100 steps. Exp1 = TPU smoke/throughput (first-steps timing), Exp2 = retrain.
# UNTESTED draft. Run ONLY after latentsync-tpu-smoke shows the TPU forward/backward fits. Research use of unofficial HDTF re-uploads (user-approved 2026-11-27).
# Mask convention verified against LatentSync source (mask.png 1=keep; UNet gets keep mask; head/loss use 1-keep).
# Loss: epsilon MSE weighted up inside the mouth mask (1 + MW*mask). Colour-shift guard is evaluated after merge on GPU (see merge_lora.py + combo bench), not here.
import os, sys, glob, json, time, random, subprocess, shutil, textwrap
W = "/kaggle/working"; R = f"{W}/LatentSync"; PY = f"{W}/venv/bin/python"
_probe = subprocess.run("python -c 'import torch_xla, torch; print(torch_xla.__version__, torch.__version__)'", shell=True, text=True, capture_output=True); print("system torch_xla:", _probe.stdout, _probe.stderr[-300:], flush=True)
STEPS = int(os.environ.get("STEPS", 600)); DRY = False; TMAX = float(os.environ.get("TMAX_H", 5)) * 3600       # first run is a dry run
R_LORA, LR, MW, SEED = 8, 2e-5, 4.0, 1234
def sh(c, check=True, cwd=None):
    print("$", c, flush=True); r = subprocess.run(c, shell=True, cwd=cwd, text=True, capture_output=True)
    print((r.stdout + r.stderr)[-2000:], flush=True)
    if check and r.returncode: raise RuntimeError(f"failed: {c}")
    return r
os.environ["MPLBACKEND"] = "Agg"
if not os.path.isdir(R): sh(f"git clone --depth 1 https://github.com/bytedance/LatentSync {R}")
if not os.path.isdir(f"{W}/venv"):   # same env recipe as the smoke test
    sh("pip install -q uv 2>&1 | tail -1", check=False); sh(f"uv venv {W}/venv --python 3.10 2>&1 | tail -2")
    sh(f"uv pip install --python {PY} torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu 2>&1 | tail -2")
    sh(f"uv pip install --python {PY} 'torch_xla[tpu]==2.5.1' -f https://storage.googleapis.com/libtpu-releases/index.html 2>&1 | tail -3", check=False)
    req = [("mediapipe==0.10.21" if l.strip().startswith("mediapipe") else l.strip()) for l in open(f"{R}/requirements.txt") if l.strip() and not l.startswith(("torch", "--extra", "gradio"))]  # PyPI no longer serves mediapipe 0.10.11
    open(f"{W}/req.txt", "w").write("\n".join(req)); sh(f"uv pip install --python {PY} -r {W}/req.txt 2>&1 | tail -3", check=False)
    sh(f"uv pip install --python {PY} -q huggingface_hub 'protobuf<5' 2>&1 | tail -2", check=False)
    sh(f"uv pip install --python {PY} -q eva-decord 2>&1 | tail -2", check=False)
sh(f"{PY} -c \"from huggingface_hub import snapshot_download as d; d('ByteDance/LatentSync-1.6', local_dir='{R}/checkpoints')\"")
# Stage 0: data inspection (audio present? fps? size?) -> printed, saved in ft_report.json
clips = sorted(glob.glob("/kaggle/input/**/clips/*.mp4", recursive=True))[: (200 if DRY else 4000)]
rep = dict(n_clips=len(clips)); print("clips", len(clips), flush=True)
if clips:
    p = sh(f"ffprobe -v error -show_entries stream=codec_type,width,height,r_frame_rate -of json {clips[0]}", check=False).stdout
    rep["probe_first"] = json.loads(p) if p.strip() else None
json.dump(rep, open(f"{W}/ft_report.json", "w"), indent=1)
open(f"{R}/ft_train.py", "w").write(textwrap.dedent('''
import os, glob, json, time, random, subprocess, numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
import torch_xla.core.xla_model as xm
import torch.utils.checkpoint as _tc
from torch_xla.utils.checkpoint import checkpoint as _xc
_tc.checkpoint = lambda fn, *a, use_reentrant=None, **k: _xc(fn, *a)   # torch.utils.checkpoint calls torch.xla (absent); use the XLA-native version
from omegaconf import OmegaConf
from diffusers import AutoencoderKL, DDIMScheduler
from latentsync.models.unet import UNet3DConditionModel
from latentsync.whisper.audio2feature import Audio2Feature
STEPS, R_LORA, LR, MW, SEED, DRY = %d, %d, %g, %g, %d, %s
METHOD = os.environ.get("METHOD", "lora"); LR = float(os.environ.get("LR", LR)); R_LORA = int(os.environ.get("RANK", R_LORA)); TMAX = float(os.environ.get("TMAX_H", 1)) * 3600
DW = 1.0; INNER = METHOD
FR = int(os.environ.get("FR", 8))   # run 2 needed 24.85G of 15.75G HBM at 16 frames; 8 frames halves activations
W = "/kaggle/working"; dev = xm.xla_device(); bf = torch.bfloat16; random.seed(SEED); torch.manual_seed(SEED)
clips = sorted(glob.glob("/kaggle/input/**/clips/*.mp4", recursive=True))[: (200 if DRY else 4000)]
assert len(clips) > 0, "no training clips found"; print("train clips", len(clips), flush=True)
cfg = OmegaConf.load("configs/unet/stage2_512.yaml")
unet, _ = UNet3DConditionModel.from_pretrained(OmegaConf.to_container(cfg.model), "checkpoints/latentsync_unet.pt", device="cpu")
vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=bf).to(dev).eval()
sched = DDIMScheduler.from_pretrained("configs"); aud = Audio2Feature(model_path="checkpoints/whisper/tiny.pt", device="cpu", num_frames=16)
mask_img = cv2.resize(cv2.imread("latentsync/utils/mask.png", 0), (512, 512)).astype(np.float32) / 255.0   # 1 = keep (upper half), 0 = masked
unet = unet.to(bf).to(dev)
for p in unet.parameters(): p.requires_grad_(False)
class LoRALinear(nn.Module):
    def __init__(s, base, r):
        super().__init__(); s.base = base; s.A = nn.Linear(base.in_features, r, bias=False); s.B = nn.Linear(r, base.out_features, bias=False); nn.init.zeros_(s.B.weight); s.scale = 1.0
    def forward(s, x): return s.base(x) + s.B(s.A(x)) * s.scale
class MouthHead(nn.Module):
    def __init__(s):
        super().__init__(); s.c1 = nn.Conv3d(5, 64, 3, padding=1); s.c2 = nn.Conv3d(64, 4, 3, padding=1); nn.init.zeros_(s.c2.weight); nn.init.zeros_(s.c2.bias)
    def forward(s, pred, m): return pred + s.c2(F.silu(s.c1(torch.cat([pred, m], 1)))) * m
n = 0
for name, m in list(unet.named_modules()):
    for cn, c in list(m.named_children()):
        full = f"{name}.{cn}" if name else cn
        if isinstance(c, nn.Linear) and (cn in ("to_q", "to_k", "to_v") or full.endswith("to_out.0")) and not (cn in ("to_k", "to_v") and c.in_features == 384) and (METHOD in ("lora", "lora_lowlr", "lora_distill") or (METHOD == "lora_sa_late" and "up_blocks" in full and ".attn1." in full) or (METHOD == "lora_sa_all" and ".attn1." in full)): setattr(m, cn, LoRALinear(c, R_LORA).to(device=dev, dtype=bf)); n += 1
head = MouthHead().to(device=dev, dtype=bf); unet.enable_gradient_checkpointing()
params = [p for k, p in unet.named_parameters() if (".A." in k or ".B." in k)]
if METHOD == "bitfit":
    params = [p for k, p in unet.named_parameters() if "up_blocks" in k and ("norm" in k.lower()) ]
params = params + list(head.parameters())
trained = {k for k, p in unet.named_parameters() if (".A." in k or ".B." in k) or (METHOD == "bitfit" and "up_blocks" in k and "norm" in k.lower())}
def set_scale(v):
    for m in unet.modules():
        if isinstance(m, LoRALinear): m.scale = v
if METHOD.startswith("head"): params = list(head.parameters())
for p in params: p.requires_grad_(True)
opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0); print("lora layers (audio K/V skipped)", n, "trainable M", sum(p.numel() for p in params) / 1e6, flush=True)
def load_sample():
    while True:
        try:
            f = random.choice(clips); cap = cv2.VideoCapture(f); fr = []; vfps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            while True:
                ok, x = cap.read()
                if not ok: break
                fr.append(cv2.cvtColor(cv2.resize(x, (512, 512)), cv2.COLOR_BGR2RGB))
            idx = sorted(set(min(len(fr) - 1, int(round(i * vfps / 25.0))) for i in range(int(len(fr) * 25.0 / vfps))))
            fr = [fr[i] for i in idx]
            if len(fr) < 32: continue
            s = random.randint(0, len(fr) - FR); wav = f"/tmp/a.wav"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", f, "-ar", "16000", "-ac", "1", wav], check=True)
            chunks = aud.feature2chunks(feature_array=aud.audio2feat(wav), fps=25)   # per-frame (10, 384) whisper windows
            if len(chunks) < s + FR: continue
            ref = fr[random.choice([i for i in range(len(fr)) if abs(i - s) > FR] or [0])]
            tx = lambda a: torch.from_numpy(np.stack(a)).float().div(127.5).sub(1).permute(3, 0, 1, 2)   # C,T,H,W
            return tx(fr[s:s + FR]), tx([ref] * FR), torch.stack([torch.as_tensor(c) for c in chunks[s:s + FR]]).float()
        except Exception as e: print("skip", repr(e)[:100], flush=True)
mk = torch.from_numpy(mask_img)[None, None].to(dev)
log = []; t0 = time.time()
for step in range(STEPS):
    v, ref, a = load_sample(); v, ref = v[None].to(dev, bf), ref[None].to(dev, bf)
    with torch.no_grad():
        enc = lambda x: vae.encode(x.permute(0, 2, 1, 3, 4).flatten(0, 1)).latent_dist.sample() * 0.18215
        z = enc(v).unflatten(0, (1, FR)).permute(0, 2, 1, 3, 4)
        zm = enc(v * mk.to(bf)).unflatten(0, (1, FR)).permute(0, 2, 1, 3, 4)
        zr = enc(ref).unflatten(0, (1, FR)).permute(0, 2, 1, 3, 4)
        keep = F.interpolate(mk, size=(64, 64), mode="nearest")[:, None].expand(1, 1, FR, 64, 64).to(bf)   # UNet mask channel = KEEP mask (1 = keep), same as LatentSync prepare_mask_latents
        ml = 1 - keep                                                                                    # 1 = region to generate (head gate + loss weight)
    t = torch.randint(0, 1000, (1,), device=dev); eps = torch.randn_like(z); zt = sched.add_noise(z.float(), eps.float(), t).to(bf)
    x = torch.cat([zt, keep, zm, zr], 1); out = unet(x, t, encoder_hidden_states=a.to(dev, bf)).sample; out = head(out, ml)
    tout = None
    if METHOD == "lora_distill":
        set_scale(0.0)
        with torch.no_grad(): tout = unet(x, t, encoder_hidden_states=a.to(dev, bf)).sample
        set_scale(1.0)
    w = 1 + MW * ml.float(); loss = (w * (out.float() - eps.float()) ** 2).mean()
    if tout is not None: loss = loss + DW * ((out.float() - tout.float()) ** 2).mean()
    loss.backward(); xm.optimizer_step(opt); opt.zero_grad(); xm.mark_step()
    log.append(dict(step=step, loss=float(loss), t=round(time.time() - t0, 1))); print(log[-1], flush=True)
    if step < 6 or (step + 1) %% 25 == 0: print("TPUSTAT step", step, "s/step", round((time.time() - t0) / (step + 1), 2), flush=True)
    if (step + 1) %% 100 == 0 or step + 1 == STEPS or time.time() - t0 > TMAX:
        torch.save({k: v.cpu() for k, v in unet.state_dict().items() if k in trained} | {"head." + k: v.cpu() for k, v in head.state_dict().items()}, f"{W}/{METHOD}_%%04d.pt" %% (step + 1))
    if time.time() - t0 > TMAX: break
json.dump(log, open(f"{W}/ft_log_{METHOD}.json", "w"))
''') % (STEPS, R_LORA, LR, MW, SEED, DRY))
def stream(c):
    print("$", c, flush=True); pr = subprocess.Popen(c, shell=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for line in pr.stdout: print(line.rstrip()[:300], flush=True)
    return pr.wait()
SWEEP = [("lora_lowlr", 5e-6, 4), ("lora_distill", 1e-5, 4), ("lora_sa_all", 1e-5, 4), ("head_long", 3e-4, 8)]   # FR=4 frames: round 1 ran out of HBM for the 256-layer LoRA at FR=8
for _m, _lr, _r in SWEEP:
    os.environ.update(FR="4" if _m != "head_long" else "8", METHOD=_m, LR=str(_lr), RANK=str(_r), TMAX_H=os.environ.get("TMAX_H", "1.0"))
    rc = stream(f"cd {R} && PJRT_DEVICE=TPU {PY} -u ft_train.py")
    print("METHOD_DONE", _m, rc, flush=True)
print("ft_train exit", rc, flush=True)
shutil.rmtree(f"{W}/venv", ignore_errors=True); shutil.rmtree(f"{R}/checkpoints", ignore_errors=True)
