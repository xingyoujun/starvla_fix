"""Smoke test: build QwenGR00T from the de-cotrained RoboTwin config, confirm the
gradient-checkpointing patch activates, and measure peak VRAM for a fwd+bwd step
with GC on vs off. No dataset required — uses fake examples.

Usage:
    .venv/bin/python scripts/smoke_test_gc.py [--gc {on,off}]
"""
import argparse
import numpy as np
import torch
from PIL import Image
from omegaconf import OmegaConf

from starVLA.model.framework.base_framework import build_framework
from starVLA.model.framework.share_tools import apply_config_compat

CFG = "examples/Robotwin/train_files/starvla_train_robotwin.yaml"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gc", choices=["on", "off"], default="on")
    args = ap.parse_args()

    cfg = OmegaConf.load(CFG)
    cfg.framework.qwenvl.enable_gradient_checkpointing = (args.gc == "on")
    cfg = apply_config_compat(cfg)
    cfg.config_yaml = CFG

    model = build_framework(cfg).cuda()
    model.train()  # GC only activates in training mode

    # Inspect GC state on the first text decoder layer
    try:
        text_model = model.qwen_vl_interface.model.model.language_model
        l0 = text_model.layers[0]
        print(f"[smoke] gc flag requested={args.gc}  "
              f"decoder_layer[0].gradient_checkpointing={getattr(l0, 'gradient_checkpointing', 'MISSING')}  "
              f"training={l0.training}", flush=True)
    except Exception as e:
        print(f"[smoke] could not inspect GC state: {e}", flush=True)

    # Fake batch matching RoboTwin dims: action_horizon=16, action_dim=14
    img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
    sample = {
        "action": np.random.uniform(-1, 1, size=(16, 14)).astype(np.float32),
        "image": [img, img, img],  # 3 camera views
        "lang": "pick up the bottle and place it on the plate",
    }
    batch = [dict(sample) for _ in range(4)]  # per_device_batch_size=4

    torch.cuda.reset_peak_memory_stats()
    out = model.forward(batch)
    loss = out["action_loss"]
    loss.backward()
    peak = torch.cuda.max_memory_allocated() / 1024**3
    print(f"[smoke] gc={args.gc}  action_loss={loss.item():.4f}  peak_VRAM={peak:.2f}GB", flush=True)


if __name__ == "__main__":
    main()
