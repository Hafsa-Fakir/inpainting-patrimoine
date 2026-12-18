"""Entraînement du VQ-VAE (étape 1 de la méthode VQ-VAE + PixelCNN).

    python -m src.train_vqvae --config configs/vqvae.yaml [--resume]

Le VQ-VAE apprend seulement à reconstruire des images SAINES : aucun masque ici.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from tqdm import tqdm

from .models.vqvae import VQVAE
from .train_common import (CSVLogger, ckpt_dir, make_loaders, peak_vram_mb, psnr_batch,
                           results_dir, save_grid)
from .utils import (base_argparser, count_params, get_device, load_checkpoint, load_config,
                    save_checkpoint, seed_everything)


def main():
    ap = base_argparser(__doc__, "configs/vqvae.yaml")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    seed_everything(cfg["seed"])
    dev = get_device(cfg["device"])
    t, model_args = cfg["train"], dict(cfg["model"])

    model = VQVAE(**model_args).to(dev)
    print(f"VQ-VAE : {count_params(model)/1e6:.2f} M paramètres | grille "
          f"{cfg['data']['size']//model.downsample}×{cfg['data']['size']//model.downsample} | {dev}")
    opt = torch.optim.Adam(model.parameters(), t["lr"])
    out = ckpt_dir(cfg) / "vqvae.pt"
    start = 0
    if args.resume and out.exists():
        ck = load_checkpoint(out, dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        start = ck["epoch"] + 1

    tl, vl = make_loaders(cfg, t["batch_size"])
    log = CSVLogger(results_dir(cfg, "logs") / "vqvae_train.csv",
                    ["epoch", "step", "rec", "vq", "perplexity", "val_psnr", "val_perplexity", "vram_mb"],
                    resume=args.resume)
    fixed = next(iter(vl))[0][:8]
    step = start * len(tl)

    for epoch in range(start, t["epochs"]):
        model.train()
        pbar = tqdm(tl, desc=f"VQ-VAE {epoch+1}/{t['epochs']}", leave=False)
        for img, _ in pbar:
            img = img.to(dev, non_blocking=True)
            rec, vq_loss, _, ppl = model(img)
            rec_loss = F.mse_loss(rec, img)
            loss = rec_loss + vq_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step % t["log_every"] == 0:
                log.log(epoch=epoch, step=step, rec=rec_loss.item(), vq=vq_loss.item(), perplexity=ppl.item())
                pbar.set_postfix(rec=f"{rec_loss.item():.4f}", ppl=f"{ppl.item():.0f}")

        model.eval()
        psnrs, ppls = [], []
        with torch.no_grad():
            for img, _ in vl:
                img = img.to(dev)
                rec, _, _, ppl = model(img)
                psnrs.append(psnr_batch(rec, img)); ppls.append(ppl.item())
        val_psnr, val_ppl = sum(psnrs) / len(psnrs), sum(ppls) / len(ppls)
        log.log(epoch=epoch, step=step, val_psnr=val_psnr, val_perplexity=val_ppl, vram_mb=peak_vram_mb())
        print(f"époque {epoch+1} : PSNR reconstruction val = {val_psnr:.2f} dB | "
              f"perplexité {val_ppl:.0f}/{model.num_codes} | VRAM max {peak_vram_mb():.0f} Mo")

        if (epoch + 1) % t["sample_every"] == 0 or epoch + 1 == t["epochs"]:
            with torch.no_grad():
                rec = model(fixed.to(dev))[0]
            save_grid(results_dir(cfg, "train_samples") / f"vqvae_ep{epoch+1:03d}.png", [fixed, rec], nrow=8)
        if (epoch + 1) % t["save_every"] == 0 or epoch + 1 == t["epochs"]:
            save_checkpoint(out, model=model.state_dict(), opt=opt.state_dict(), epoch=epoch,
                            model_args=model_args, config=cfg)
    print(f"terminé → {out}")


if __name__ == "__main__":
    main()
