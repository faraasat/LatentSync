# Colab T4 launcher: set up LatentSync env, probe the largest (SZ, FR) that fits, then train LoRA v2 with checkpoints every 100 steps.
# Needs /content/ft_train_colab.py and /content/clips/*.mp4 (uploaded). Log: stdout; outputs in /content/ft_out.
import os, subprocess, glob
os.environ["MPLBACKEND"] = "Agg"   # Colab kernels set an inline backend the venv cannot import
W = "/kaggle/working"; R = f"{W}/LatentSync"; PY = f"{W}/venv/bin/python"
os.makedirs(W, exist_ok=True)
def sh(c, check=True, cwd=None, tail=2500):
    print("$", c, flush=True)
    r = subprocess.run(c, shell=True, cwd=cwd, text=True, capture_output=True)
    print((r.stdout + r.stderr)[-tail:], flush=True)
    if check and r.returncode: raise RuntimeError(f"failed: {c}")
    return r
if not os.path.isdir(R):
    sh(f"git clone --depth 1 https://github.com/bytedance/LatentSync {R}")
if not os.path.isdir(f"{W}/venv"):
    sh("pip install -q uv 2>&1 | tail -1", check=False)
    sh(f"uv venv {W}/venv --python 3.10 2>&1 | tail -3")
    req = [l.strip() for l in open(f"{R}/requirements.txt") if l.strip() and not l.startswith(("torch", "--extra", "gradio"))]
    open(f"{W}/req.txt", "w").write("\n".join(req))
    sh(f"uv pip install --python {PY} torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121 2>&1 | tail -3")
    sh(f"uv pip install --python {PY} -r {W}/req.txt 2>&1 | tail -15", check=False)
    sh(f"uv pip install --python {PY} -q eva-decord 2>&1 | tail -2", check=False)
r = sh(f"cd {R} && {PY} -c 'import decord, diffusers; from latentsync.models.unet import UNet3DConditionModel; print(\"IMPORT_OK\")'", check=False)
if "IMPORT_OK" not in r.stdout: raise SystemExit("import check failed")
if not os.path.exists(f"{R}/checkpoints/latentsync_unet.pt"):
    sh(f"{PY} -c \"from huggingface_hub import snapshot_download as d; d('ByteDance/LatentSync-1.6', local_dir='{R}/checkpoints', allow_patterns=['whisper/tiny.pt','latentsync_unet.pt','auxiliary/*','*.json'])\"")
sh("cp /content/ft_train_colab.py " + R + "/ft_train_colab.py")
sh("nvidia-smi --query-gpu=name,memory.total --format=csv", check=False)
# probe: first (SZ, FR) that completes 2 steps
chosen = None
for sz, fr in [(512, 16), (512, 8), (384, 8), (256, 16)]:
    r = sh(f"cd {R} && SZ={sz} FR={fr} STEPS=2 OUT=/content/ft_probe {PY} ft_train_colab.py 2>&1 | grep -E 'FTLOG|TRAIN_DONE|Error|out of memory' | tail -4", check=False, tail=800)
    if "TRAIN_DONE" in r.stdout: chosen = (sz, fr); print("CHOSEN", chosen, flush=True); break
if chosen is None: raise SystemExit("no configuration fit in memory")
steps = os.environ.get("STEPS", "600")
sh(f"cd {R} && SZ={chosen[0]} FR={chosen[1]} STEPS={steps} OUT=/content/ft_out {PY} -u ft_train_colab.py 2>&1 | grep --line-buffered -E 'FTLOG|SAVED|TRAIN_DONE|lora layers|clips|Traceback|Error|skip' > /content/ft_log.txt; tail -3 /content/ft_log.txt", check=False, tail=600)
print("ALL_DONE", flush=True)
