# LatentSync combined recipe (10 steps + W8 + lower-half crop16 [+ TAESD draft]) vs 20-step default, 3 clips x 2 seeds.
# Outputs /kaggle/working/summary.csv + log. Videos not saved to output except baseline demo1.
import os, subprocess, sys, json, time, csv, shutil, textwrap
W = "/kaggle/working"; R = f"{W}/LatentSync"
def sh(c, check=True, cwd=None):
    print("$", c, flush=True)
    r = subprocess.run(c, shell=True, cwd=cwd, text=True, capture_output=True)
    print((r.stdout + r.stderr)[-3000:], flush=True)
    if check and r.returncode: raise RuntimeError(f"failed: {c}")
    return r
if not os.path.isdir(R):
    sh(f"git clone --depth 1 https://github.com/bytedance/LatentSync {R}")
    sh(f"cd {R} && git rev-parse HEAD")
# patch pipeline: CFG truncation (CFG only for first CFG_TRUNC fraction of steps; later steps use the audio branch only)
pp = f"{R}/latentsync/pipelines/lipsync_pipeline.py"; ps = open(pp).read()
old = """                    unet_input = torch.cat([latents] * 2) if do_classifier_free_guidance else latents

                    unet_input = self.scheduler.scale_model_input(unet_input, t)

                    # concat latents, mask, masked_image_latents in the channel dimension
                    unet_input = torch.cat([unet_input, mask_latents, masked_image_latents, ref_latents], dim=1)

                    # predict the noise residual
                    noise_pred = self.unet(unet_input, t, encoder_hidden_states=audio_embeds).sample

                    # perform guidance
                    if do_classifier_free_guidance:
                        noise_pred_uncond, noise_pred_audio = noise_pred.chunk(2)
                        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_audio - noise_pred_uncond)
"""
new = """                    _frac = float(os.environ.get("CFG_TRUNC", "1.0"))
                    _use_cfg = do_classifier_free_guidance and (j < math.ceil(_frac * len(timesteps)))
                    if _use_cfg or not do_classifier_free_guidance:
                        unet_input = torch.cat([latents] * 2) if do_classifier_free_guidance else latents
                        unet_input = self.scheduler.scale_model_input(unet_input, t)
                        unet_input = torch.cat([unet_input, mask_latents, masked_image_latents, ref_latents], dim=1)
                        noise_pred = self.unet(unet_input, t, encoder_hidden_states=audio_embeds).sample
                        if do_classifier_free_guidance:
                            noise_pred_uncond, noise_pred_audio = noise_pred.chunk(2)
                            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_audio - noise_pred_uncond)
                    else:
                        _B = latents.shape[0]
                        unet_input = self.scheduler.scale_model_input(latents, t)
                        unet_input = torch.cat([unet_input, mask_latents[_B:], masked_image_latents[_B:], ref_latents[_B:]], dim=1)
                        noise_pred = self.unet(unet_input, t, encoder_hidden_states=audio_embeds[audio_embeds.shape[0] // 2:]).sample
"""
assert old in ps
ps = ps.replace(old, new)
if "\nimport os" not in ps: ps = "import os\n" + ps
open(pp, "w").write(ps)
# --- frontier patches: lower-half latent crop (CROP_S = first latent row kept; 0 = off) and zoom (affine template) ---
ps = open(pp).read()
a1 = "            # 9. Denoising loop\n"
assert a1 in ps
ps = ps.replace(a1, """            _cs = int(os.environ.get("CROP_S", "0"))
            if _cs:
                latents = latents[..., _cs:, :]; mask_latents = mask_latents[..., _cs:, :]
                masked_image_latents = masked_image_latents[..., _cs:, :]; ref_latents = ref_latents[..., _cs:, :]
""" + a1)
a2 = "            decoded_latents = self.decode_latents(latents)\n"
assert a2 in ps
ps = ps.replace(a2, a2 + """            if _cs:
                _full = ref_pixel_values.to(device=decoded_latents.device, dtype=decoded_latents.dtype).clone()
                _full[:, :, _cs * 8:, :] = decoded_latents; decoded_latents = _full
""")
open(pp, "w").write(ps)
ap = f"{R}/latentsync/utils/affine_transform.py"; as_ = open(ap).read()
b1 = "            self.face_template = self.face_template * ratio\n"
assert b1 in as_
as_ = as_.replace(b1, b1 + """            import os as _os
            _z = float(_os.environ.get("ZOOM", "1.0"))
            if _z != 1.0:
                _c = self.face_template[2].copy(); self.face_template = (self.face_template - _c) * _z + _c
""")
open(ap, "w").write(as_)
# deps: Kaggle is Python 3.13; the repo pins py3.10-era wheels. Build a py3.10 venv with uv.
PY = f"{W}/venv/bin/python"
sh("pip install -q uv 2>&1 | tail -1", check=False)
sh(f"uv venv {W}/venv --python 3.10 2>&1 | tail -3")
req = [l.strip() for l in open(f"{R}/requirements.txt") if l.strip() and not l.startswith(("torch", "--extra", "gradio"))]
open(f"{W}/req.txt", "w").write("\n".join(req))
sh(f"uv pip install --python {PY} torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121 2>&1 | tail -3")
sh(f"uv pip install --python {PY} -r {W}/req.txt 2>&1 | tail -15", check=False)
sh(f"uv pip install --python {PY} -q torchao==0.7.0 2>&1 | tail -2", check=False)
sh(f"uv pip install --python {PY} -q eva-decord 2>&1 | tail -2", check=False)
sh(f"uv pip install --python {PY} -q gfpgan facexlib basicsr realesrgan 2>&1 | tail -3", check=False)
sh(f"find {W}/venv -name degradations.py -path '*basicsr*' | xargs -r sed -i 's/torchvision.transforms.functional_tensor/torchvision.transforms.functional/'", check=False)
sh(f"{PY} -c 'import torch;print(torch.__version__, torch.cuda.is_available())'", check=False)
sh("nvidia-smi --query-gpu=name,memory.total --format=csv; ffmpeg -version | head -1", check=False)
r = sh(f"cd {R} && {PY} -c 'import decord, mediapipe, DeepCache, diffusers; from latentsync.models.unet import UNet3DConditionModel; print(\"IMPORT_OK\")'", check=False)
if 'IMPORT_OK' not in r.stdout: raise SystemExit('import check failed; aborting before sweep')
sh(f"{PY} -c \"from huggingface_hub import snapshot_download as d; d('ByteDance/LatentSync-1.6', local_dir='{R}/checkpoints', allow_patterns=['whisper/tiny.pt','latentsync_unet.pt','auxiliary/*','*.json'])\"")
sh(f"cd {R} && find checkpoints -type f | xargs ls -la")

import textwrap, glob, json, random, shutil
STEPS = int(os.environ.get("STEPS", 1500)); R_LORA, LR, MW, SEED = 16, 1e-4, 4.0, 1234; DRY = False
clips = sorted(glob.glob("/kaggle/input/*/clips/*.mp4")); print("clips", len(clips), flush=True)
open(f"{R}/ft_train.py", "w").write(textwrap.dedent('''
import os, glob, json, time, random, subprocess, numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
from omegaconf import OmegaConf
from diffusers import AutoencoderKL, DDIMScheduler
from latentsync.models.unet import UNet3DConditionModel
from latentsync.whisper.audio2feature import Audio2Feature
STEPS, R_LORA, LR, MW, SEED, DRY = int(os.environ.get('STEPS_OVERRIDE', %d)), %d, %g, %g, %d, %s
W = "/kaggle/working"; dev = 'cuda'; bf = torch.float16; SZ = int(os.environ['SZ']); LAT = SZ // 8; scaler = torch.cuda.amp.GradScaler(); random.seed(SEED); torch.manual_seed(SEED)
clips = sorted(glob.glob("/kaggle/input/*/clips/*.mp4"))[: (200 if DRY else 4000)]
cfg = OmegaConf.load("configs/unet/stage2_512.yaml")
unet, _ = UNet3DConditionModel.from_pretrained(OmegaConf.to_container(cfg.model), "checkpoints/latentsync_unet.pt", device="cpu")
vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=bf).to(dev).eval()
sched = DDIMScheduler.from_pretrained("configs"); aud = Audio2Feature(model_path="checkpoints/whisper/tiny.pt", device="cpu", num_frames=16)
mask_img = cv2.resize(cv2.imread("latentsync/utils/mask.png", 0), (SZ, SZ)).astype(np.float32) / 255.0   # 1 = keep (upper half), 0 = masked
unet = unet.to(bf).to(dev)
for p in unet.parameters(): p.requires_grad_(False)
class LoRALinear(nn.Module):
    def __init__(s, base, r):
        super().__init__(); s.base = base; s.A = nn.Linear(base.in_features, r, bias=False); s.B = nn.Linear(r, base.out_features, bias=False); nn.init.zeros_(s.B.weight); s.scale = 1.0
    def forward(s, x): return s.base(x) + s.B(s.A(x.float())).to(x.dtype) * s.scale
class MouthHead(nn.Module):
    def __init__(s):
        super().__init__(); s.c1 = nn.Conv3d(5, 64, 3, padding=1); s.c2 = nn.Conv3d(64, 4, 3, padding=1); nn.init.zeros_(s.c2.weight); nn.init.zeros_(s.c2.bias)
    def forward(s, pred, m): return pred + s.c2(F.silu(s.c1(torch.cat([pred.float(), m.float()], 1)))).to(pred.dtype) * m
n = 0
for name, m in list(unet.named_modules()):
    for cn, c in list(m.named_children()):
        full = f"{name}.{cn}" if name else cn
        if isinstance(c, nn.Linear) and (cn in ("to_q", "to_k", "to_v") or full.endswith("to_out.0")): setattr(m, cn, LoRALinear(c, R_LORA).to(device=dev, dtype=torch.float32)); n += 1
head = MouthHead().to(device=dev, dtype=torch.float32); unet.enable_gradient_checkpointing()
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
                fr.append(cv2.cvtColor(cv2.resize(x, (SZ, SZ)), cv2.COLOR_BGR2RGB))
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
        keep = F.interpolate(mk, size=(LAT, LAT), mode="nearest")[:, None].expand(1, 1, 16, LAT, LAT).to(bf)   # UNet mask channel = KEEP mask (1 = keep), same as LatentSync prepare_mask_latents
        ml = 1 - keep                                                                                    # 1 = region to generate (head gate + loss weight)
    t = torch.randint(0, 1000, (1,), device=dev); eps = torch.randn_like(z); zt = sched.add_noise(z.float(), eps.float(), t).to(bf)
    x = torch.cat([zt, keep, zm, zr], 1); 
    with torch.autocast('cuda', dtype=torch.float16): out = unet(x, t, encoder_hidden_states=a.to(dev, bf)).sample; out = head(out, ml)
    w = 1 + MW * ml.float(); loss = (w * (out.float() - eps.float()) ** 2).mean()
    scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
    log.append(dict(step=step, loss=float(loss), t=round(time.time() - t0, 1))); print(log[-1], "peak_gb", round(torch.cuda.max_memory_allocated()/2**30,2), flush=True)
    if (step + 1) %% 500 == 0 or step + 1 == STEPS:
        torch.save({k: v.cpu() for k, v in unet.state_dict().items() if (".A." in k or ".B." in k)} | {"head." + k: v.cpu() for k, v in head.state_dict().items()}, f"{W}/lora_head.pt")
json.dump(log, open(f"{W}/ft_log.json", "w"))
''') % (STEPS, R_LORA, LR, MW, SEED, DRY))

import re
SZS = [int(x) for x in os.environ.get("SZS", "512,384,256").split(",")]
for sz in SZS:   # probe the largest resolution that fits: 3 steps
    r = sh(f"cd {R} && SZ={sz} STEPS_OVERRIDE=3 {PY} ft_train.py 2>&1 | tail -15", check=False)
    if "peak_gb" in r.stdout and "OutOfMemory" not in r.stdout: print("RES_OK", sz, flush=True); break
else: raise SystemExit("no resolution fits")
sh(f"cd {R} && SZ={sz} {PY} ft_train.py 2>&1 | tail -40", check=False)
json.dump(dict(sz=sz), open(f"{W}/ft_res.json", "w"))
shutil.rmtree(f"{W}/venv", ignore_errors=True); shutil.rmtree(f"{R}/checkpoints", ignore_errors=True)
