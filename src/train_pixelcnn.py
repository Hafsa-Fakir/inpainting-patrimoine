"""Entraînement du PixelCNN conditionnel (étape 2, nécessite checkpoints/vqvae.pt).

    python -m src.train_pixelcnn --config configs/pixelcnn.yaml [--resume]

1. On encode une fois toutes les images d'entraînement (et leurs 8 symétries) en grilles de codes.
2. À chaque pas, on tire un masque pixel aléatoire, on le convertit en masque latent, et le
   PixelCNN apprend à prédire les codes cachés (entropie croisée sur les cases inconnues seulement).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .data import dihedral, load_image, read_split
from .masks import eval_mask, random_mask
from .models.pixelcnn import CondGatedPixelCNN, latent_mask
from .models.vqvae import VQVAE
from .train_common import CSVLogger, ckpt_dir, peak_vram_mb, results_dir
from .utils import (base_argparser, count_params, get_device, load_checkpoint, load_config,
                    save_checkpoint, seed_everything)


@torch.no_grad()
def encode_split(vq, files, size, dev, augment, bs=64):
    codes = []
    views = range(8) if augment else [0]
    for k in views:
        for i in range(0, len(files), bs):
            x = torch.stack([dihedral(load_image(f, size), k) for f in files[i:i + bs]]).to(dev)
            codes.append(vq.encode(x).cpu())
    return torch.cat(codes)


def masks_batch(n, size, rng, cfg, deterministic=False, offset=0):
    d = cfg["data"]
    if deterministic:
        ms = [eval_mask("irregular", 0.2, size, size, offset + i, cfg["seed"]) for i in range(n)]
    else:
        ms = [random_mask(size, size, rng, tuple(d["mask_types"]), tuple(d["train_ratio_range"]))
              for _ in range(n)]
    return torch.from_numpy(np.stack(ms)).float().unsqueeze(1)


def masked_ce(logits, target, lm):
    ce = F.cross_entropy(logits, target, reduction="none")  # (B,H,W)
    w = lm[:, 0]
    return (ce * w).sum() / w.sum().clamp_min(1)


def main():
    ap = base_argparser(__doc__, "configs/pixelcnn.yaml")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    seed_everything(cfg["seed"])
    dev = get_device(cfg["device"])
    t, size = cfg["train"], cfg["data"]["size"]
    ckd = ckpt_dir(cfg)

    vq_ck = load_checkpoint(ckd / "vqvae.pt", dev)
    vq = VQVAE(**vq_ck["model_args"]).to(dev).eval()
    vq.load_state_dict(vq_ck["model"])

    print("encodage des images en codes VQ ...")
    tr_codes = encode_split(vq, read_split(cfg["paths"]["splits"], "train"), size, dev, t["augment_dihedral"])
    va_codes = encode_split(vq, read_split(cfg["paths"]["splits"], "val"), size, dev, False)
    print(f"codes : train {tuple(tr_codes.shape)} | val {tuple(va_codes.shape)}")

    model_args = dict(num_codes=vq.num_codes, **cfg["model"])
    model = CondGatedPixelCNN(**model_args).to(dev)
    print(f"PixelCNN : {count_params(model)/1e6:.2f} M paramètres | {dev}")
    opt = torch.optim.Adam(model.parameters(), t["lr"])
    out = ckd / "pixelcnn.pt"
    start = 0
    if args.resume and out.exists():
        ck = load_checkpoint(out, dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        start = ck["epoch"] + 1

    log = CSVLogger(results_dir(cfg, "logs") / "pixelcnn_train.csv",
                    ["epoch", "step", "ce", "bits", "val_ce", "vram_mb"], resume=args.resume)
    rng = np.random.default_rng(cfg["seed"] + start)
    bs, n = t["batch_size"], len(tr_codes)
    steps_per_epoch = max(1, n // bs)
    step = start * steps_per_epoch

    for epoch in range(start, t["epochs"]):
        model.train()
        perm = torch.randperm(n)
        pbar = tqdm(range(steps_per_epoch), desc=f"PixelCNN {epoch+1}/{t['epochs']}", leave=False)
        for s in pbar:
            codes = tr_codes[perm[s * bs:(s + 1) * bs]].to(dev)
            lm = latent_mask(masks_batch(codes.size(0), size, rng, cfg).to(dev), vq.downsample,
                             t["latent_dilate"])
            loss = masked_ce(model(codes, lm), codes, lm)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step % t["log_every"] == 0:
                log.log(epoch=epoch, step=step, ce=loss.item(), bits=loss.item() / math.log(2))
                pbar.set_postfix(ce=f"{loss.item():.3f}")

        model.eval()
        tot, cnt = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(va_codes), bs):
                codes = va_codes[i:i + bs].to(dev)
                lm = latent_mask(masks_batch(codes.size(0), size, None, cfg, True, i).to(dev),
                                 vq.downsample, t["latent_dilate"])
                tot += masked_ce(model(codes, lm), codes, lm).item() * codes.size(0)
                cnt += codes.size(0)
        val_ce = tot / cnt
        log.log(epoch=epoch, step=step, val_ce=val_ce, vram_mb=peak_vram_mb())
        print(f"époque {epoch+1} : entropie croisée val = {val_ce:.3f} "
              f"({val_ce/math.log(2):.2f} bits/code) | VRAM max {peak_vram_mb():.0f} Mo")

        if (epoch + 1) % t["save_every"] == 0 or epoch + 1 == t["epochs"]:
            save_checkpoint(out, model=model.state_dict(), opt=opt.state_dict(), epoch=epoch,
                            model_args=model_args, latent_dilate=t["latent_dilate"], config=cfg)
    print(f"terminé → {out}")


if __name__ == "__main__":
    main()
