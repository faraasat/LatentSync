# LatentSync LoRA v2 on a single CUDA GPU (Colab T4). Research use of HDTF clips (user-approved).
# v2 vs v1 (which destroyed lip sync): skip LoRA on audio K/V (in_features 384), time-aligned whisper windows,
# lower lr, rank 8, zero-init mouth head, checkpoint every 100 steps. Env: STEPS, SZ, FR, LR, R_LORA, OUT, CLIPS.
import os, glob, json, time, random, subprocess, numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
from omegaconf import OmegaConf
from diffusers import AutoencoderKL, DDIMScheduler
from latentsync.models.unet import UNet3DConditionModel
from latentsync.whisper.audio2feature import Audio2Feature

E = os.environ.get
STEPS, SZ, FR = int(E("STEPS", 600)), int(E("SZ", 512)), int(E("FR", 16))
LR, R_LORA, MW, SEED = float(E("LR", 2e-5)), int(E("R_LORA", 8)), 4.0, 1234
OUT, CLIPS = E("OUT", "/content/ft_out"), E("CLIPS", "/content/clips")
os.makedirs(OUT, exist_ok=True)
dev, hf = "cuda", torch.float16
random.seed(SEED); torch.manual_seed(SEED)
clips = sorted(glob.glob(f"{CLIPS}/**/*.mp4", recursive=True)); assert clips, "no clips found"
print("clips", len(clips), "SZ", SZ, "FR", FR, "STEPS", STEPS, "LR", LR, "R", R_LORA, flush=True)

cfg = OmegaConf.load("configs/unet/stage2_512.yaml")
unet, _ = UNet3DConditionModel.from_pretrained(OmegaConf.to_container(cfg.model), "checkpoints/latentsync_unet.pt", device="cpu")
unet = unet.to(hf).to(dev)
for p in unet.parameters(): p.requires_grad_(False)
vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=hf).to(dev).eval()
sched = DDIMScheduler.from_pretrained("configs")
aud = Audio2Feature(model_path="checkpoints/whisper/tiny.pt", device="cpu", num_frames=16)
mask_img = cv2.resize(cv2.imread("latentsync/utils/mask.png", 0), (SZ, SZ)).astype(np.float32) / 255.0   # 1 = keep (upper half)

class LoRALinear(nn.Module):
    def __init__(s, base, r):
        super().__init__(); s.base = base
        s.A = nn.Linear(base.in_features, r, bias=False); s.B = nn.Linear(r, base.out_features, bias=False)
        nn.init.kaiming_uniform_(s.A.weight, a=5 ** 0.5); nn.init.zeros_(s.B.weight)
    def forward(s, x): return s.base(x) + s.B(s.A(x.to(s.A.weight.dtype))).to(x.dtype)

class MouthHead(nn.Module):
    def __init__(s):
        super().__init__(); s.c1 = nn.Conv3d(5, 64, 3, padding=1); s.c2 = nn.Conv3d(64, 4, 3, padding=1)
        nn.init.zeros_(s.c2.weight); nn.init.zeros_(s.c2.bias)
    def forward(s, pred, m): return pred + (s.c2(F.silu(s.c1(torch.cat([pred, m], 1)))) * m).to(pred.dtype)

n = 0; skipped = 0
for name, m in list(unet.named_modules()):
    for cn, c in list(m.named_children()):
        full = f"{name}.{cn}" if name else cn
        if isinstance(c, nn.Linear) and (cn in ("to_q", "to_k", "to_v") or full.endswith("to_out.0")):
            if cn in ("to_k", "to_v") and c.in_features == 384: skipped += 1; continue   # audio cross-attn K/V: keep frozen
            setattr(m, cn, LoRALinear(c, R_LORA).to(device=dev, dtype=torch.float32)); n += 1
head = MouthHead().to(device=dev, dtype=torch.float32)
unet.enable_gradient_checkpointing()
params = [p for k, p in unet.named_parameters() if (".A." in k or ".B." in k)] + list(head.parameters())
for p in params: p.requires_grad_(True)
opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0); scaler = torch.cuda.amp.GradScaler()
print("lora layers", n, "audio K/V skipped", skipped, "trainable M", round(sum(p.numel() for p in params) / 1e6, 3), flush=True)

chunk_cache = {}
def chunks_for(f):
    if f not in chunk_cache:
        wav = "/tmp/ft_a.wav"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", f, "-ar", "16000", "-ac", "1", wav], check=True)
        chunk_cache[f] = aud.feature2chunks(feature_array=aud.audio2feat(wav), fps=25)
    return chunk_cache[f]

def load_sample():
    while True:
        try:
            f = random.choice(clips); cap = cv2.VideoCapture(f); vfps = cap.get(cv2.CAP_PROP_FPS) or 25.0; fr = []
            while True:
                ok, x = cap.read()
                if not ok: break
                fr.append(cv2.cvtColor(cv2.resize(x, (SZ, SZ)), cv2.COLOR_BGR2RGB))
            if len(fr) < 2 * FR: continue
            ch = chunks_for(f)
            s = random.randint(0, len(fr) - FR)
            idx = [min(int(round((s + i) * 25.0 / vfps)), len(ch) - 1) for i in range(FR)]   # time-aligned audio window per frame
            cand = [i for i in range(len(fr)) if abs(i - s) > FR] or [0]
            ref = fr[random.choice(cand)]
            tx = lambda a: torch.from_numpy(np.stack(a)).float().div(127.5).sub(1).permute(3, 0, 1, 2)   # C,T,H,W
            a = torch.stack([torch.as_tensor(ch[i]) for i in idx]).float()
            return tx(fr[s:s + FR]), tx([ref] * FR), a
        except Exception as e:
            print("skip", repr(e)[:120], flush=True)

mk = torch.from_numpy(mask_img)[None, None].to(dev)
LAT = SZ // 8
keep = F.interpolate(mk, size=(LAT, LAT), mode="nearest")[:, None].expand(1, 1, FR, LAT, LAT).to(hf)   # 1 = keep
ml = (1 - keep)                                                                                       # 1 = region to generate
log = []; t0 = time.time(); ema = None
enc = lambda x: vae.encode(x.permute(0, 2, 1, 3, 4).flatten(0, 1)).latent_dist.sample() * 0.18215
for step in range(STEPS):
    v, ref, a = load_sample(); v, ref = v[None].to(dev, hf), ref[None].to(dev, hf)
    with torch.no_grad():
        z = enc(v).unflatten(0, (1, FR)).permute(0, 2, 1, 3, 4)
        zm = enc(v * mk.to(hf)).unflatten(0, (1, FR)).permute(0, 2, 1, 3, 4)
        zr = enc(ref).unflatten(0, (1, FR)).permute(0, 2, 1, 3, 4)
    t = torch.randint(0, 1000, (1,), device=dev); eps = torch.randn_like(z)
    zt = sched.add_noise(z.float(), eps.float(), t).to(hf)
    x = torch.cat([zt, keep, zm, zr], 1)
    with torch.autocast("cuda", dtype=torch.float16):
        out = unet(x, t, encoder_hidden_states=a.to(dev, hf)).sample
        out = head(out, ml)
    w = 1 + MW * ml.float()
    loss = (w * (out.float() - eps.float()) ** 2).mean()
    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update()
    lv = float(loss); ema = lv if ema is None else 0.98 * ema + 0.02 * lv
    rec = dict(step=step + 1, loss=round(lv, 5), ema=round(ema, 5), sec=round(time.time() - t0, 1), peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
    log.append(rec); print("FTLOG", json.dumps(rec), flush=True)
    if (step + 1) % 100 == 0 or step + 1 == STEPS:
        sd = {k: v_.detach().cpu() for k, v_ in unet.state_dict().items() if (".A." in k or ".B." in k)}
        sd.update({"head." + k: v_.detach().cpu() for k, v_ in head.state_dict().items()})
        torch.save(sd, f"{OUT}/lora_head_{step + 1:04d}.pt"); json.dump(log, open(f"{OUT}/ft_log.json", "w"))
        print("SAVED", step + 1, flush=True)
print("TRAIN_DONE", flush=True)
