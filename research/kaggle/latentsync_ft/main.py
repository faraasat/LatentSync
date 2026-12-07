# LatentSync transfer learning on TPU (PyTorch/XLA): LoRA on attention + zero-init mouth-gated residual head ("MouthHead").
# UNTESTED draft. Run ONLY after latentsync-tpu-smoke shows the TPU forward/backward fits. Research use of unofficial HDTF re-uploads (user-approved 2026-11-27).
# Mask convention verified against LatentSync source (mask.png 1=keep; UNet gets keep mask; head/loss use 1-keep).
# Loss: epsilon MSE weighted up inside the mouth mask (1 + MW*mask). Colour-shift guard is evaluated after merge on GPU (see merge_lora.py + combo bench), not here.
import os, sys, glob, json, time, random, subprocess, shutil, textwrap
W = "/kaggle/working"; R = f"{W}/LatentSync"; PY = f"{W}/venv/bin/python"
STEPS = int(os.environ.get("STEPS", 20)); DRY = STEPS <= 50       # first run is a dry run
R_LORA, LR, MW, SEED = 16, 1e-4, 4.0, 1234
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
    req = [l.strip() for l in open(f"{R}/requirements.txt") if l.strip() and not l.startswith(("torch", "--extra", "gradio"))]
    open(f"{W}/req.txt", "w").write("\n".join(req)); sh(f"uv pip install --python {PY} -r {W}/req.txt 2>&1 | tail -3", check=False)
    sh(f"uv pip install --python {PY} -q eva-decord 2>&1 | tail -2", check=False)
sh(f"{PY} -c \"from huggingface_hub import snapshot_download as d; d('ByteDance/LatentSync-1.6', local_dir='{R}/checkpoints')\"")
# Stage 0: data inspection (audio present? fps? size?) -> printed, saved in ft_report.json
clips = sorted(glob.glob("/kaggle/input/*/clips/*.mp4"))[: (200 if DRY else 4000)]
rep = dict(n_clips=len(clips)); print("clips", len(clips), flush=True)
if clips:
    p = sh(f"ffprobe -v error -show_entries stream=codec_type,width,height,r_frame_rate -of json {clips[0]}", check=False).stdout
    rep["probe_first"] = json.loads(p) if p.strip() else None
json.dump(rep, open(f"{W}/ft_report.json", "w"), indent=1)
open(f"{R}/ft_train.py", "w").write(textwrap.dedent('''
import os, glob, json, time, random, subprocess, numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
import torch_xla.core.xla_model as xm
from omegaconf import OmegaConf
from diffusers import AutoencoderKL, DDIMScheduler
from latentsync.models.unet import UNet3DConditionModel
from latentsync.whisper.audio2feature import Audio2Feature
STEPS, R_LORA, LR, MW, SEED, DRY = %d, %d, %g, %g, %d, %s
W = "/kaggle/working"; dev = xm.xla_device(); bf = torch.bfloat16; random.seed(SEED); torch.manual_seed(SEED)
clips = sorted(glob.glob("/kaggle/input/*/clips/*.mp4"))[: (200 if DRY else 4000)]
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
        if isinstance(c, nn.Linear) and (cn in ("to_q", "to_k", "to_v") or full.endswith("to_out.0")): setattr(m, cn, LoRALinear(c, R_LORA).to(device=dev, dtype=bf)); n += 1
head = MouthHead().to(device=dev, dtype=bf); unet.enable_gradient_checkpointing()
params = [p for k, p in unet.named_parameters() if (".A." in k or ".B." in k)] + list(head.parameters())
for p in params: p.requires_grad_(True)
opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0); print("lora layers", n, "trainable M", sum(p.numel() for p in params) / 1e6, flush=True)
def load_sample():
    while True:
        try:
            f = random.choice(clips); cap = cv2.VideoCapture(f); fr = []
            while True:
                ok, x = cap.read()
                if not ok: break
                fr.append(cv2.cvtColor(cv2.resize(x, (512, 512)), cv2.COLOR_BGR2RGB))
            if len(fr) < 32: continue
            s = random.randint(0, len(fr) - 16); wav = f"/tmp/a.wav"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", f, "-ar", "16000", "-ac", "1", wav], check=True)
            chunks = aud.feature2chunks(feature_array=aud.audio2feat(wav), fps=25)   # per-frame (10, 384) whisper windows
            if len(chunks) < s + 16: continue
            ref = fr[random.choice([i for i in range(len(fr)) if abs(i - s) > 16] or [0])]
            tx = lambda a: torch.from_numpy(np.stack(a)).float().div(127.5).sub(1).permute(3, 0, 1, 2)   # C,T,H,W
            return tx(fr[s:s + 16]), tx([ref] * 16), torch.stack([torch.as_tensor(c) for c in chunks[s:s + 16]]).float()
        except Exception as e: print("skip", repr(e)[:100], flush=True)
mk = torch.from_numpy(mask_img)[None, None].to(dev)
log = []; t0 = time.time()
for step in range(STEPS):
    v, ref, a = load_sample(); v, ref = v[None].to(dev, bf), ref[None].to(dev, bf)
    with torch.no_grad():
        enc = lambda x: vae.encode(x.permute(0, 2, 1, 3, 4).flatten(0, 1)).latent_dist.sample() * 0.18215
        z = enc(v).unflatten(0, (1, 16)).permute(0, 2, 1, 3, 4)
        zm = enc(v * mk.to(bf)).unflatten(0, (1, 16)).permute(0, 2, 1, 3, 4)
        zr = enc(ref).unflatten(0, (1, 16)).permute(0, 2, 1, 3, 4)
        keep = F.interpolate(mk, size=(64, 64), mode="nearest")[:, None].expand(1, 1, 16, 64, 64).to(bf)   # UNet mask channel = KEEP mask (1 = keep), same as LatentSync prepare_mask_latents
        ml = 1 - keep                                                                                    # 1 = region to generate (head gate + loss weight)
    t = torch.randint(0, 1000, (1,), device=dev); eps = torch.randn_like(z); zt = sched.add_noise(z.float(), eps.float(), t).to(bf)
    x = torch.cat([zt, keep, zm, zr], 1); out = unet(x, t, encoder_hidden_states=a.to(dev, bf)).sample; out = head(out, ml)
    w = 1 + MW * ml.float(); loss = (w * (out.float() - eps.float()) ** 2).mean()
    loss.backward(); xm.optimizer_step(opt); opt.zero_grad(); xm.mark_step()
    log.append(dict(step=step, loss=float(loss), t=round(time.time() - t0, 1))); print(log[-1], flush=True)
    if (step + 1) %% 500 == 0 or step + 1 == STEPS:
        torch.save({k: v.cpu() for k, v in unet.state_dict().items() if (".A." in k or ".B." in k)} | {"head." + k: v.cpu() for k, v in head.state_dict().items()}, f"{W}/lora_head.pt")
json.dump(log, open(f"{W}/ft_log.json", "w"))
''') % (STEPS, R_LORA, LR, MW, SEED, DRY))
sh(f"cd {R} && PJRT_DEVICE=TPU {PY} ft_train.py 2>&1 | tail -80", check=False)
shutil.rmtree(f"{W}/venv", ignore_errors=True); shutil.rmtree(f"{R}/checkpoints", ignore_errors=True)
