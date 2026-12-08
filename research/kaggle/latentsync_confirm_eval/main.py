# Confirmation eval: base vs lora_lowlr / lora_sa_all (latest TPU-sweep-2 checkpoints) on 8 held-out HDTF clips + demo1-3, 3 seeds (11,12,13), 20 steps, CFG 1.5. LSE-C in summary_cases.csv.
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
req = [("mediapipe==0.10.21" if l.strip().startswith("mediapipe") else l.strip()) for l in open(f"{R}/requirements.txt") if l.strip() and not l.startswith(("torch", "--extra", "gradio"))]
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

# runner: forces fp16, measures latency + peak VRAM in a fresh process
open(f"{R}/bench_run.py", "w").write(textwrap.dedent('''
import sys, json, time, torch, argparse
from omegaconf import OmegaConf
from diffusers import AutoencoderKL, DDIMScheduler
from latentsync.models.unet import UNet3DConditionModel
from latentsync.pipelines.lipsync_pipeline import LipsyncPipeline
from accelerate.utils import set_seed
from latentsync.whisper.audio2feature import Audio2Feature
p = argparse.ArgumentParser()
p.add_argument("--video"); p.add_argument("--audio"); p.add_argument("--out")
p.add_argument("--steps", type=int, default=20); p.add_argument("--cfg", type=float, default=1.5)
p.add_argument("--deepcache", type=int, default=0); p.add_argument("--quant", default="none"); p.add_argument("--seed", type=int, default=1247); p.add_argument("--trunc", type=float, default=1.0); p.add_argument("--compile", type=int, default=0); p.add_argument("--repeat", type=int, default=1); p.add_argument("--vae", default="none"); p.add_argument("--crop", type=int, default=0); p.add_argument("--zoom", type=float, default=1.0)
a = p.parse_args()
import os; os.environ["CROP_S"] = str(a.crop); os.environ["ZOOM"] = str(a.zoom)
cfg = OmegaConf.load("configs/unet/stage2_512.yaml"); dt = torch.float16
sch = DDIMScheduler.from_pretrained("configs")
_cl = float(os.environ.get("LAT_CLAMP", "0"))   # candidate fix: clamp latents after every DDIM step
if _cl:
    _st = sch.step
    def _step(*x, **k):
        r = _st(*x, **k); r.prev_sample.clamp_(-_cl, _cl); return r
    sch.step = _step
ae = Audio2Feature(model_path="checkpoints/whisper/tiny.pt", device="cuda", num_frames=cfg.data.num_frames, audio_feat_length=cfg.data.audio_feat_length)
vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=dt); vae.config.scaling_factor = 0.18215; vae.config.shift_factor = 0
unet, _ = UNet3DConditionModel.from_pretrained(OmegaConf.to_container(cfg.model), os.environ.get("UNET_CKPT", "checkpoints/latentsync_unet.pt"), device="cpu")
nparam = sum(x.numel() for x in unet.parameters())
unet = unet.to(dtype=dt)
qinfo = a.quant
import torch.nn as nn, torch.nn.functional as F
def qwrap(m, bits, g):
    w = m.weight.data.float(); shp = w.shape; w2 = w.reshape(shp[0], -1); nc = w2.shape[1]
    gg = nc if g == 0 else g; pad = (-nc) % gg
    if pad: w2 = torch.cat([w2, torch.zeros(shp[0], pad, device=w2.device)], 1)
    wg = w2.reshape(shp[0], -1, gg); qmax = 2 ** (bits - 1) - 1
    sc = wg.abs().amax(-1, keepdim=True).clamp(min=1e-8) / qmax
    q = (wg / sc).round().clamp(-qmax, qmax)
    if bits == 4:
        u = (q + 8).to(torch.uint8).reshape(shp[0], -1)
        if u.shape[1] % 2: u = torch.cat([u, torch.full((shp[0], 1), 8, dtype=torch.uint8)], 1)
        q = (u[:, 0::2] | (u[:, 1::2] << 4))
    else: q = q.to(torch.int8)
    m.register_buffer("q", q); m.register_buffer("sc", sc.half()); m._qm = (shp, nc, gg, bits)
    m._parameters["weight"] = None
    def pre(mod, inp):
        shp, nc, gg, bits = mod._qm; q = mod.q
        if bits == 4:
            lo = (q & 15).to(torch.int8) - 8; hi = (q >> 4).to(torch.int8) - 8
            q = torch.stack([lo, hi], -1).reshape(q.shape[0], -1)
        wq = (q[:, : mod.sc.shape[1] * gg].reshape(shp[0], -1, gg).to(mod.sc.dtype) * mod.sc).reshape(shp[0], -1)[:, :nc].reshape(shp)
        mod._parameters["weight"] = wq
    def post(mod, inp, out): mod._parameters["weight"] = None
    m.register_forward_pre_hook(pre); m.register_forward_hook(post)
if a.quant != "none":
    bits, g = {"w8all": (8, 0), "w4g128": (4, 128), "w4g64": (4, 64)}[a.quant]
    for n_, m in list(unet.named_modules()):
        if isinstance(m, (nn.Linear, nn.Conv2d, nn.Conv3d)) and m.weight is not None: qwrap(m, bits, g)
size_mb = sum(x.numel() * x.element_size() for x in list(unet.parameters()) + list(unet.buffers())) / 2**20
pipe = LipsyncPipeline(vae=vae, audio_encoder=ae, unet=unet, scheduler=sch).to("cuda")
if os.environ.get("VAE32") == "1":   # candidate fix: decode in fp32 (fp16 VAE overflow -> white blobs?)
    from einops import rearrange as _rr
    _vd = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=torch.float32).to("cuda").eval()   # encode stays fp16; decode runs in fp32
    pipe.decode_latents = lambda l: torch.cat([_vd.decode(c_).sample for c_ in _rr(l.float() / 0.18215, "b c f h w -> (b f) c h w").split(4)])
if a.deepcache:
    from DeepCache import DeepCacheSDHelper
    h = DeepCacheSDHelper(pipe=pipe); h.set_params(cache_interval=a.deepcache, cache_branch_id=0); h.enable()
import os; os.environ["CFG_TRUNC"] = str(a.trunc)
if a.vae == "cl":
    pipe.vae = pipe.vae.to(memory_format=torch.channels_last); torch.backends.cudnn.benchmark = True
if a.vae == "taesd":
    from diffusers import AutoencoderTiny
    from einops import rearrange
    tv = AutoencoderTiny.from_pretrained("madebyollin/taesd", torch_dtype=dt).to("cuda")
    pipe.decode_latents = lambda lat: tv.decode(rearrange(lat, "b c f h w -> (b f) c h w")).sample
if a.compile == 2:
    import torch._dynamo; torch._dynamo.config.suppress_errors = True
if a.compile: pipe.unet = torch.compile(pipe.unet, dynamic=False)
T = {"affine": 0.0, "unet": 0.0, "decode": 0.0, "restore": 0.0}
def timed(obj, name, key):
    f = getattr(obj, name)
    def w(*x, **k):
        torch.cuda.synchronize(); t0 = time.time(); r = f(*x, **k); torch.cuda.synchronize(); T[key] += time.time() - t0; return r
    setattr(obj, name, w)
timed(pipe, "affine_transform_video", "affine"); timed(pipe, "decode_latents", "decode"); timed(pipe, "restore_video", "restore")
_u = pipe.unet; _f = _u.forward
def uw(*x, **k):
    torch.cuda.synchronize(); t0 = time.time(); r = _f(*x, **k); torch.cuda.synchronize(); T["unet"] += time.time() - t0; return r
if not a.compile: _u.forward = uw
secs = []
for _rep in range(a.repeat):
    for k_ in T: T[k_] = 0.0
    set_seed(a.seed); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t = time.time()
    pipe(video_path=a.video, audio_path=a.audio, video_out_path=a.out, num_frames=cfg.data.num_frames, num_inference_steps=a.steps,
         guidance_scale=a.cfg, weight_dtype=dt, width=cfg.data.resolution, height=cfg.data.resolution, mask_image_path=cfg.data.mask_image_path, temp_dir="temp")
    torch.cuda.synchronize()
    torch.cuda.synchronize(); secs.append(time.time() - t)
print("RESULT", json.dumps(dict(sec=secs[-1], sec_first=secs[0], size_mb=size_mb, t_affine=T["affine"], t_unet=T["unet"], t_decode=T["decode"], t_restore=T["restore"], peak_gb=torch.cuda.max_memory_allocated()/2**30, unet_params_m=nparam/1e6, quant=qinfo)))
'''))
CONFIGS = [  # name, steps, cfg, deepcache, quant, seed, trunc, compile, repeat, vae
    ("base_s20", 20, 1.5, 0, "none", 1247, 1.0, 0, 1, "none"), ("s10", 10, 1.5, 0, "none", 1247, 1.0, 0, 1, "none"),
    ("s10_w8all", 10, 1.5, 0, "w8all", 1247, 1.0, 0, 1, "none"), ("s10_w4g128", 10, 1.5, 0, "w4g128", 1247, 1.0, 0, 1, "none"),
    ("s10_w4g64", 10, 1.5, 0, "w4g64", 1247, 1.0, 0, 1, "none"), ("s6", 6, 1.5, 0, "none", 1247, 1.0, 0, 1, "none"),
    ("s6_w8all_vaecl", 6, 1.5, 0, "w8all", 1247, 1.0, 0, 1, "cl"), ("s6_w8all_taesd", 6, 1.5, 0, "w8all", 1247, 1.0, 0, 1, "taesd"),
]
open(f"{R}/metrics.py", "w").write(textwrap.dedent('''
import sys, json, cv2, numpy as np, torch, lpips
src, out, ref = sys.argv[1], sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != "-" else None)
def rd(p):
    c = cv2.VideoCapture(p); f = []
    while True:
        ok, x = c.read()
        if not ok: break
        f.append(x)
    return f
S, O = rd(src), rd(out); n = min(len(S), len(O)); S, O = S[:n], O[:n]
H, Wd = S[0].shape[:2]; O = [cv2.resize(x, (Wd, H)) for x in O]
R = None
if ref:
    R = rd(ref)[:n]; R = [cv2.resize(x, (Wd, H)) for x in R]
L = lpips.LPIPS(net="alex", verbose=False).cuda()
def t(x): return torch.from_numpy(cv2.cvtColor(x, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None].float().cuda() / 127.5 - 1
def psnr(a, b): m = ((a.astype(np.float32) - b.astype(np.float32)) ** 2).mean(); return 99.0 if m < 1e-9 else 10 * np.log10(255 ** 2 / m)
idx = list(range(0, n, 4)); res = dict(frames=n)
res["psnr_src"] = float(np.mean([psnr(O[i], S[i]) for i in idx]))
with torch.no_grad(): res["lpips_src"] = float(np.mean([L(t(O[i]), t(S[i])).item() for i in idx]))
if R is not None:
    res["psnr_ref"] = float(np.mean([psnr(O[i], R[i]) for i in idx]))
    with torch.no_grad(): res["lpips_ref"] = float(np.mean([L(t(O[i]), t(R[i])).item() for i in idx]))
    d = np.mean([np.abs(R[i].astype(np.float32) - S[i].astype(np.float32)).mean(2) for i in idx], 0)
    ys, xs = np.where(d > 8)
    if len(ys) > 200:
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        sl = lambda v: [cv2.cvtColor(x[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY) for x in v]
        o, s_ = sl(O), sl(S)
        lv = lambda g: float(np.mean([cv2.Laplacian(x, cv2.CV_64F).var() for x in g]))
        fl = lambda g: float(np.mean([np.abs(g[i].astype(np.float32) - g[i - 1].astype(np.float32)).mean() for i in range(1, len(g))]))
        lab = lambda v: np.mean([cv2.cvtColor(x[y0:y1, x0:x1], cv2.COLOR_BGR2LAB).reshape(-1, 3).mean(0) for x in v], 0)
        hs = lambda v: float(np.mean([cv2.cvtColor(x[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)[..., 1].mean() for x in v]))
        lo, ls_, lr = lab(O), lab(S), lab(R)
        res.update(dL_ref=float(lo[0]-lr[0]), da_ref=float(lo[1]-lr[1]), db_ref=float(lo[2]-lr[2]), sat_ratio_ref=hs(O)/max(hs(R),1e-6))
        res.update(mouth_bbox=[int(y0), int(y1), int(x0), int(x1)], sharp_ratio=lv(o) / max(lv(s_), 1e-6), flicker_ratio=fl(o) / max(fl(s_), 1e-6))
# whiteness artefact ("white mouth interior"): bbox of changed region vs the source; fraction of near-white pixels beyond the source's own teeth
d2 = np.mean([np.abs(O[i].astype(np.float32) - S[i].astype(np.float32)).mean(2) for i in idx], 0)
ys2, xs2 = np.where(d2 > 8)
if len(ys2) > 200:
    a0, a1, b0, b1 = ys2.min(), ys2.max() + 1, xs2.min(), xs2.max() + 1
    wf = lambda x: float((x[a0:a1, b0:b1].min(2) >= 235).mean())
    ex = np.array([wf(O[i]) - wf(S[i]) for i in range(n)])
    res.update(white_out=float(np.mean([wf(O[i]) for i in range(n)])), white_src=float(np.mean([wf(S[i]) for i in range(n)])), white_excess=float(np.maximum(ex, 0).mean()), white_p95=float(np.percentile(ex, 95)), white_frames=float((ex > 0.05).mean()))
    w = int(np.argmax(ex)); cv2.imwrite(out.replace(".mp4", "_worstwhite.png"), np.hstack([S[w][a0:a1, b0:b1], O[w][a0:a1, b0:b1]]))
# teeth-detail metric: edge energy inside bright, low-saturation (teeth) pixels, output vs source, per frame
if len(ys2) > 200:
    def teeth(x):
        h = cv2.cvtColor(x[a0:a1, b0:b1], cv2.COLOR_BGR2HSV); m = ((h[..., 2] >= 140) & (h[..., 1] <= 80)).astype(np.uint8)
        m = cv2.erode(m, np.ones((3, 3), np.uint8)); g = cv2.cvtColor(x[a0:a1, b0:b1], cv2.COLOR_BGR2GRAY).astype(np.float32)
        e = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)); return int(m.sum()), (float(e[m > 0].mean()) if m.sum() >= 50 else None)
    rt = []
    for i in range(n):
        (no, eo), (ns, es) = teeth(O[i]), teeth(S[i])
        if eo is not None and es is not None and es > 1e-3: rt.append((eo / es, i))
    if rt:
        rr = np.array([r for r, _ in rt]); res.update(teeth_detail_ratio=float(rr.mean()), teeth_detail_low=float((rr < 0.5).mean()), teeth_frames=len(rr))
        w2 = rt[int(np.argmin(rr))][1]; cv2.imwrite(out.replace(".mp4", "_lowdetail.png"), np.hstack([S[w2][a0:a1, b0:b1], O[w2][a0:a1, b0:b1]]))
print("METRICS", json.dumps(res))
'''))
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import glob as _g, re as _r2
_ALL = sorted(_g.glob("/kaggle/input/**/clips/*.mp4", recursive=True)); print("found clips", len(_ALL), flush=True)
_byid = {}
for _p in _ALL: _byid.setdefault(_r2.sub(r"_\d+_\d+$", "", os.path.basename(_p)[:-4]), []).append(_p)
_trainids = {_r2.sub(r"_\d+_\d+$", "", os.path.basename(_p)[:-4]) for _p in _ALL[:4000]}   # the TPU sweeps trained on the first 4000 sorted clips
_held = [i for i in sorted(_byid) if i not in _trainids]
_pool = _held if len(_held) >= 8 else sorted(_byid)[-8:]
print("identities", len(_byid), "in training", len(_trainids), "held out", len(_held), "(pool is held out)" if len(_held) >= 8 else "(WARNING: fewer than 8 held-out identities; clips may overlap training)", flush=True)
_stp = max(len(_pool) / 8, 1); _pick = [_pool[int(i * _stp)] for i in range(min(8, len(_pool)))]
HD = [(i, sorted(_byid[i])[len(_byid[i]) // 2]) for i in _pick]
json.dump([dict(id=i, path=p, held_out=i not in _trainids) for i, p in HD], open(f"{W}/selected_clips.json", "w"))
CLIPS = ["demo1", "demo2", "demo3"] + [i for i, _ in HD]
for c in ("demo1", "demo2", "demo3"):
    sh(f"cd {R}/assets && ffmpeg -y -loglevel error -i {c}_video.mp4 -t 6 -r 25 -c:v libx264 -an {c}_t6.mp4 && ffmpeg -y -loglevel error -i {c}_audio.wav -t 6 {c}_t6.wav", check=False)
for i, p in HD:   # pad 390 px face crops onto a 640 canvas so the face detector has context; audio to 16 kHz wav
    sh(f"cd {R}/assets && ffmpeg -y -loglevel error -i {p} -vf 'scale=390:390:force_original_aspect_ratio=decrease,pad=640:640:(ow-iw)/2:(oh-ih)/2:black,fps=25' -c:v libx264 -crf 12 -an {i}_t6.mp4 && ffmpeg -y -loglevel error -i {p} -ar 16000 -ac 1 {i}_t6.wav", check=False)
rows = []; T0 = time.time()
open(f"{R}/evald.py", "w").write(textwrap.dedent('''
import sys, os, shutil, json
from statistics import fmean
from eval.syncnet import SyncNetEval
from eval.syncnet_detect import SyncNetDetector
sn = SyncNetEval(device="cuda"); sn.loadParameters("checkpoints/auxiliary/syncnet_v2.model")
det = SyncNetDetector(device="cuda", detect_results_dir="detect_results")
for p in sys.argv[1:]:
    shutil.rmtree("detect_results", ignore_errors=True)
    try:
        det(video_path=p, min_track=50); cs = []; ds = []
        for v in os.listdir("detect_results/crop"):
            off, dist, conf = sn.evaluate(video_path=os.path.join("detect_results/crop", v), temp_dir="temp"); cs.append(conf); ds.append(dist)
        print("SYNC", json.dumps(dict(path=p, conf=fmean(cs), dist=fmean(ds))))
    except Exception as e: print("SYNC", json.dumps(dict(path=p, conf=None, dist=None, err=repr(e)[:150])))
'''))
def evalsync(path):
    r = sh(f"cd {R} && {PY} evald.py {path}", check=False)
    for l in r.stdout.splitlines():
        if l.startswith("SYNC"):
            d = json.loads(l[5:]); return d.get("conf"), d.get("dist")
    return None, None
# ---------------- driver ----------------
open(f"{R}/strips2.py", "w").write(textwrap.dedent("""
import sys, cv2, numpy as np, os
src, outdir, clip = sys.argv[1:4]; vids = sys.argv[4:]
def frame(p, i):
    c = cv2.VideoCapture(p); c.set(cv2.CAP_PROP_POS_FRAMES, i); ok, x = c.read(); return x
S = frame(src, 40); H, Wd = S.shape[:2]
ds = []
for i in range(0, 140, 10):
    a_, b_ = frame(src, i), frame(vids[0], i)
    if a_ is None or b_ is None: continue
    ds.append(np.abs(cv2.resize(b_, (Wd, H)).astype(np.float32) - a_.astype(np.float32)).mean(2))
d = np.mean(ds, 0); ys, xs = np.where(d > 8); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
pad = 40; y0, x0 = max(0, y0 - pad), max(0, x0 - pad); y1, x1 = min(H, y1 + pad), min(Wd, x1 + pad)
tiles = [cv2.resize(S[y0:y1, x0:x1], (256, 256), interpolation=cv2.INTER_CUBIC)]
for v in vids: tiles.append(cv2.resize(cv2.resize(frame(v, 40), (Wd, H))[y0:y1, x0:x1], (256, 256)))
os.makedirs(outdir, exist_ok=True); cv2.imwrite(f"{outdir}/gen_{clip}.png", np.hstack(tiles))
"""))
GEN = {"base20": (20, "none", 0, "none"), "combo": (10, "w8all", 16, "none"), "combo_taesd": (10, "w8all", 16, "taesd"), "base20_vae32": (20, "none", 0, "none"), "base20_clamp4": (20, "none", 0, "none"), "base20_cfg10": (20, "none", 0, "none"), "base20_cfg12": (20, "none", 0, "none"), "combo_vae32": (10, "w8all", 16, "none"), "combo_ft": (10, "w8all", 16, "none"), "combo_ft_nohead": (10, "w8all", 16, "none"), "base20_ft": (20, "none", 0, "none"), "w4": (10, "w4g128", 16, "none")}
NAME_ENV = {"base20_vae32": {"VAE32": "1"}, "base20_clamp4": {"LAT_CLAMP": "4"}, "base20_cfg10": {"CFG": "1.0"}, "base20_cfg12": {"CFG": "1.2"}, "combo_vae32": {"VAE32": "1"}, "combo_ft": {"UNET_CKPT": "checkpoints/latentsync_unet_ft.pt", "HEAD_PT": "/kaggle/working/lora_head.pt"}, "combo_ft_nohead": {"UNET_CKPT": "checkpoints/latentsync_unet_ft.pt"}, "base20_ft": {"UNET_CKPT": "checkpoints/latentsync_unet_ft.pt", "HEAD_PT": "/kaggle/working/lora_head.pt"}}
# ONE case per run: set CASE="seed:clip:config" (e.g. CASE="11:demo1:base20"). Appends one row to summary_cases.csv and prints it. Run base20 first for each (seed, clip).
METHODS = ["lora_lowlr", "lora_sa_all"]
CK = {}
for _m in METHODS:
    _p = sh(f"find /kaggle/input -regex '.*/{_m}_[0-9][0-9][0-9][0-9].pt' | sort | tail -1").stdout.strip()
    print("CKPT", _m, _p, flush=True)
    if _p: CK[_m] = _p; shutil.copy(_p, f"{W}/{_m}.pt")
open(f"{R}/merge_any.py", "w").write(textwrap.dedent('''
    import sys, torch
    ck = torch.load(sys.argv[1], map_location="cpu"); sd = torch.load(sys.argv[2], map_location="cpu"); sd = sd.get("state_dict", sd)
    nl = nb = 0
    for k in [k for k in ck if k.endswith(".A.weight")]:
        base = k[: -len(".A.weight")]; B = ck[base + ".B.weight"].float(); A = ck[k].float()
        tgt = base + ".weight"; assert tgt in sd, tgt
        sd[tgt] = (sd[tgt].float() + B @ A).to(sd[tgt].dtype); nl += 1
    for k, v in ck.items():
        if k.startswith("head.") or k.endswith((".A.weight", ".B.weight")): continue
        assert k in sd, k
        sd[k] = v.to(sd[k].dtype); nb += 1
    sd = {k: (v.half() if v.is_floating_point() else v) for k, v in sd.items()}; torch.save({"state_dict": sd}, sys.argv[3])
    print("MERGED lora", nl, "direct", nb, "head keys", sum(k.startswith("head.") for k in ck))
'''))
sh("df -h /kaggle/working", check=False)
import re as _re
_pp = f"{R}/latentsync/pipelines/lipsync_pipeline.py"; _s = open(_pp).read()
_m = _re.search(r"\n( +)noise_pred = self\.unet\(unet_input, t, encoder_hidden_states=audio_embeds\)\.sample\n", _s)
assert _m and "_HEAD" not in _s; _i = _m.group(1)
_blk = textwrap.indent(textwrap.dedent('''
if os.environ.get("HEAD_PT"):
    if "_HEAD" not in globals():
        import torch.nn as _nn, torch.nn.functional as _F
        class _MH(_nn.Module):
            def __init__(s):
                super().__init__(); s.c1 = _nn.Conv3d(5, 64, 3, padding=1); s.c2 = _nn.Conv3d(64, 4, 3, padding=1)
            def forward(s, p, m): return p + s.c2(_F.silu(s.c1(torch.cat([p.float(), m.float()], 1)))).to(p.dtype) * m
        _ck = torch.load(os.environ["HEAD_PT"], map_location="cpu"); _h = _MH()
        _h.load_state_dict({k[5:]: v.float() for k, v in _ck.items() if k.startswith("head.")}); globals()["_HEAD"] = _h.to(noise_pred.device).eval()
    noise_pred = globals()["_HEAD"](noise_pred, 1 - mask_latents)
'''), _i)
_s = _s[:_m.end()] + _blk + _s[_m.end():]; open(_pp, "w").write(_s); print("HEAD PATCHED", flush=True)

for _m in METHODS:
    GEN[_m] = (20, "none", 0, "none"); NAME_ENV[_m] = {"UNET_CKPT": f"checkpoints/unet_{_m}.pt", "HEAD_PT": f"/kaggle/working/{_m}.pt"}
CASES = [(_sd, _c, _n) for _n in ["base20"] + [m for m in METHODS if m in CK] for _sd in (11, 12, 13) for _c in CLIPS]   # method-major so each merged UNet (about 2.5 GB) exists only while used; /kaggle/working filled up when all three were merged up front
BODY = 'sd_, c, name = os.environ["CASE"].split(":"); sd = int(sd_); steps, qt, crop, vae_ = GEN[name]\nos.environ.update(NAME_ENV.get(name, {}))\nout = f"{W}/out_{name}_{sd}_{c}.mp4"; refp = f"{W}/out_base20_{sd}_{c}.mp4"; T0 = time.time()\nr = sh(f"cd {R} && {PY} bench_run.py --video assets/{c}_t6.mp4 --audio assets/{c}_t6.wav --out {out} --steps {steps} --cfg {os.environ.get("CFG", "1.5")} --quant {qt} --seed {sd} --crop {crop} --vae {vae_}", check=False)\nres = None\nfor l in r.stdout.splitlines():\n    if l.startswith("RESULT"): res = json.loads(l[7:])\nsync, sdist = evalsync(out) if res and os.path.exists(out) else (None, None)\nmet = {}\nif res and os.path.exists(out):\n    m = sh(f"cd {R} && {PY} metrics.py assets/{c}_t6.mp4 {out} {refp if (os.path.exists(refp) and name != \'base20\') else \'-\'}", check=False)\n    for l in m.stdout.splitlines():\n        if l.startswith("METRICS"): met = json.loads(l[8:])\nrow = dict(config=name, cfg=os.environ.get("CFG", "1.5"), fix=os.environ.get("FIX", ""), clip=c, seed=sd, steps=steps, quant_arg=qt, crop=crop, vae_arg=vae_, ok=res is not None, sync_conf=sync, lse_d=sdist, **{k: v for k, v in (res or {}).items() if k != "quant"}, **met, err="" if res else (r.stdout + r.stderr)[-400:].replace("\\n", " "))\nrow["elapsed_total_s"] = round(time.time() - T0); print("ROW", json.dumps(row), flush=True)\npth = f"{W}/summary_cases.csv"; new = not os.path.exists(pth)\nwith open(pth, "a", newline="") as f:\n    w = csv.DictWriter(f, list(row)); w.writeheader() if new else None; w.writerow(row)\nif name != "base20" and not os.environ.get("KEEP") and False: pass   # keep only base20 videos (needed as refs)'
BUDGET_S = float(os.environ.get('BUDGET_H', 9.0)) * 3600
for _sd, _c, _n in CASES:
    if time.time() - T0 > BUDGET_S: print('time budget reached', flush=True); break
    if _n in CK and not os.path.exists(f"{R}/checkpoints/unet_{_n}.pt"):
        for _o in METHODS: 
            if os.path.exists(f"{R}/checkpoints/unet_{_o}.pt"): os.remove(f"{R}/checkpoints/unet_{_o}.pt")
        sh(f"cd {R} && {PY} merge_any.py {W}/{_n}.pt checkpoints/latentsync_unet.pt checkpoints/unet_{_n}.pt")
    [os.environ.pop(_k, None) for _k in ('VAE32', 'LAT_CLAMP', 'CFG', 'SVD', 'UNET_CKPT', 'HEAD_PT')]; os.environ['CASE'] = f'{_sd}:{_c}:{_n}'; os.environ['KEEP'] = '1'
    try: exec(BODY)
    except Exception as e: print('CASE FAILED', _c, _n, e, flush=True)

sh(f"cd {W} && rm -rf LatentSync venv; rm -f *.mp4 *.pt *.png", check=False)
