# LatentSync name-swap: regenerate mouth on retimed long-name video (20 steps, CFG 1.5). Output /kaggle/working/nameswap_out.mp4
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
# deps: Kaggle is Python 3.13; the repo pins py3.10-era wheels. Build a py3.10 venv with uv.
PY = f"{W}/venv/bin/python"
sh("pip install -q uv 2>&1 | tail -1", check=False)
sh(f"uv venv {W}/venv --python 3.10 2>&1 | tail -3")
req = [("mediapipe==0.10.21" if l.strip().startswith("mediapipe") else l.strip()) for l in open(f"{R}/requirements.txt") if l.strip() and not l.startswith(("torch", "--extra", "gradio"))]  # PyPI no longer serves mediapipe 0.10.11
open(f"{W}/req.txt", "w").write("\n".join(req))
sh(f"uv pip install --python {PY} torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121 2>&1 | tail -3")
sh(f"uv pip install --python {PY} -r {W}/req.txt 2>&1 | tail -15", check=False)
sh(f"uv pip install --python {PY} -q huggingface_hub 'protobuf<5' 2>&1 | tail -2", check=False)
sh(f"uv pip install --python {PY} -q torchao==0.7.0 2>&1 | tail -2", check=False)
sh(f"uv pip install --python {PY} -q eva-decord 2>&1 | tail -2", check=False)
sh(f"{PY} -c 'import torch;print(torch.__version__, torch.cuda.is_available())'", check=False)
sh("nvidia-smi --query-gpu=name,memory.total --format=csv; ffmpeg -version | head -1", check=False)
r = sh(f"cd {R} && {PY} -c 'import decord, mediapipe, DeepCache, diffusers; from latentsync.models.unet import UNet3DConditionModel; print(\"IMPORT_OK\")'", check=False)
if 'IMPORT_OK' not in r.stdout: raise SystemExit('import check failed; aborting before sweep')
sh(f"{PY} -c \"from huggingface_hub import snapshot_download as d; d('ByteDance/LatentSync-1.6', local_dir='{R}/checkpoints', allow_patterns=['whisper/tiny.pt','latentsync_unet.pt','auxiliary/*','*.json'])\"")
sh(f"cd {R} && find checkpoints -type f | xargs ls -la")
import glob
D = glob.glob("/kaggle/input/**/new_audio.wav", recursive=True)[0].rsplit("/", 1)[0]; print("INPUT", D, os.listdir(D))
# scripts/inference.py uses fp32 on compute capability 7.x (T4 is 7.5) -> OOM; force fp16 like the benchmark runs did
_ip = f"{R}/scripts/inference.py"; _t = open(_ip).read(); print("FP16 check line:", [l for l in _t.splitlines() if "get_device_capability" in l]); open(_ip, "w").write(_t.replace("get_device_capability()[0] > 7", "get_device_capability()[0] >= 7"))
# full 52 s video OOMs the VAE on a 15 GB T4 (all frames encoded at once): run 6 s segments, then concat and mux the full new audio
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
dur = float(subprocess.run(f"ffprobe -v error -show_entries format=duration -of csv=p=0 {D}/retimed_video.mp4", shell=True, capture_output=True, text=True).stdout)
SEG = 4.0; n = int(dur // SEG) + (1 if dur % SEG > 0.5 else 0); outs = []
for i in range(n):
    t0 = i * SEG; tl = SEG if i < n - 1 else dur - t0
    sh(f"ffmpeg -y -loglevel error -ss {t0} -t {tl} -i {D}/retimed_video.mp4 -c:v libx264 -crf 14 -an {W}/seg{i}.mp4 && ffmpeg -y -loglevel error -ss {t0} -t {tl} -i {D}/new_audio.wav -ar 16000 -ac 1 {W}/seg{i}.wav", check=False)
    r = sh(f"cd {R} && {PY} -m scripts.inference --unet_config_path configs/unet/stage2_512.yaml --inference_ckpt_path checkpoints/latentsync_unet.pt --inference_steps 20 --guidance_scale 1.5 --seed 1247 --video_path {W}/seg{i}.mp4 --audio_path {W}/seg{i}.wav --video_out_path {W}/out{i}.mp4", check=False)
    if os.path.exists(f"{W}/out{i}.mp4"): outs.append(f"{W}/out{i}.mp4")
    print("SEG_DONE", i, n, os.path.exists(f"{W}/out{i}.mp4"), flush=True)
open(f"{W}/list.txt", "w").write("".join(f"file '{o}'\n" for o in outs))
sh(f"ffmpeg -y -loglevel error -f concat -safe 0 -i {W}/list.txt -i {D}/new_audio.wav -map 0:v -map 1:a -c:v libx264 -crf 16 -c:a aac -shortest {W}/nameswap_out.mp4", check=False)
for i in range(n):
    for ext in ("mp4", "wav"): 
        for pre in ("seg", "out"):
            p = f"{W}/{pre}{i}.{ext}"
            if os.path.exists(p): os.remove(p)
sh(f"ls -la {W}; nvidia-smi --query-gpu=memory.used --format=csv", check=False)
shutil.rmtree(R, ignore_errors=True); shutil.rmtree(f"{W}/venv", ignore_errors=True)
