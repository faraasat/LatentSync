# Merge lora_head.pt into the LatentSync UNet for GPU eval: W += B@A (scale 1). MouthHead is applied after the UNet, so it is loaded separately in the eval patch.
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu"); sd = torch.load(sys.argv[2], map_location="cpu"); sd = sd.get("state_dict", sd)
n = 0
for k in [k for k in ck if k.endswith(".A.weight")]:
    base = k[: -len(".A.weight")]; B = ck[base + ".B.weight"].float(); A = ck[k].float()
    tgt = base + ".base.weight" if base + ".base.weight" in sd else base + ".weight"
    if tgt in sd: sd[tgt] = (sd[tgt].float() + B @ A).to(sd[tgt].dtype); n += 1
torch.save(sd, sys.argv[3]); print("merged", n, "layers; head keys:", [k for k in ck if k.startswith("head.")])
