# Patch LatentSync's pipeline so a trained MouthHead refines the UNet output at inference (env HEAD_PT=path to lora_head.pt). Run once in the LatentSync repo dir, after merge_lora.py.
# Matches training: head(noise_pred, region) with region = 1 - mask_latents (mask_latents = KEEP mask).
import sys
pp = "latentsync/pipelines/lipsync_pipeline.py"; s = open(pp).read()
old = "noise_pred = self.unet(unet_input, t, encoder_hidden_states=audio_embeds).sample\n"
assert old in s and "_HEAD" not in s
new = old + '''                    if os.environ.get("HEAD_PT"):
                        if "_HEAD" not in globals():
                            import torch.nn as _nn, torch.nn.functional as _F
                            class _MH(_nn.Module):
                                def __init__(s):
                                    super().__init__(); s.c1 = _nn.Conv3d(5, 64, 3, padding=1); s.c2 = _nn.Conv3d(64, 4, 3, padding=1)
                                def forward(s, p, m): return p + s.c2(_F.silu(s.c1(torch.cat([p, m], 1)))) * m
                            _ck = torch.load(os.environ["HEAD_PT"], map_location="cpu"); _h = _MH()
                            _h.load_state_dict({k[5:]: v for k, v in _ck.items() if k.startswith("head.")}); globals()["_HEAD"] = _h.to(noise_pred.device, noise_pred.dtype).eval()
                        noise_pred = globals()["_HEAD"](noise_pred, 1 - mask_latents)
'''
s = s.replace(old, new, 1)
if "\nimport os" not in s: s = "import os\n" + s
open(pp, "w").write(s); print("patched")
