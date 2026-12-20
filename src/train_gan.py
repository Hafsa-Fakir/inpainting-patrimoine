"""Entraînement du GAN d'inpainting.

    python -m src.train_gan --config configs/gan.yaml [--resume] [--set train.epochs=5]

Pertes du générateur :
  * L1 pondérée (trou ×6, reste ×1) + perceptuelle VGG  → fidélité, sur la 1re proposition ;
  * adversariale (hinge, SN-PatchGAN)                    → réalisme, sur les 2 propositions ;
  * mode seeking entre 2 bruits z1, z2                   → diversité des propositions.
"""
from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from tqdm import tqdm

from .data import composite, masked_input
from .models.gan import Generator, PatchDiscriminator, VGGPerceptual, mode_seeking_loss, n_down_for
from .train_common import (CSVLogger, ckpt_dir, make_loaders, peak_vram_mb, psnr_batch,
                           results_dir, save_grid)
from .utils import (base_argparser, count_params, get_device, load_checkpoint, load_config,
                    save_checkpoint, seed_everything)


# À augmenter quand les pertes changent : un ancien checkpoint est alors mis de côté, pas repris.
LOSS_VERSION = 2


@torch.no_grad()
def ema_update(ema, model, decay):
    for pe, p in zip(ema.parameters(), model.parameters()):
        pe.lerp_(p, 1 - decay)


def main():
    ap = base_argparser(__doc__, "configs/gan.yaml")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    seed_everything(cfg["seed"])
    dev = get_device(cfg["device"])
    t, m = cfg["train"], cfg["model"]

    model_args = dict(base=m["base"], z_dim=m["z_dim"], n_down=n_down_for(cfg["data"]["size"]))
    G = Generator(**model_args).to(dev)
    D = PatchDiscriminator(m["disc_base"]).to(dev)
    G_ema = copy.deepcopy(G).eval()
    print(f"G : {count_params(G)/1e6:.2f} M paramètres | D : {count_params(D)/1e6:.2f} M | {dev}")
    opt_g = torch.optim.Adam(G.parameters(), t["lr_g"], betas=tuple(t["betas"]))
    opt_d = torch.optim.Adam(D.parameters(), t["lr_d"], betas=tuple(t["betas"]))
    perc = VGGPerceptual().to(dev) if t["w_perc"] > 0 else None

    out = ckpt_dir(cfg) / "gan.pt"
    log_path = results_dir(cfg, "logs") / "gan_train.csv"
    start = 0
    ck = load_checkpoint(out, dev) if args.resume and out.exists() else None
    if ck is not None and ck.get("loss_version", 1) != LOSS_VERSION:
        for p in (out, log_path):
            if p.exists():
                p.replace(p.with_name(f"{p.stem}.v{ck.get('loss_version', 1)}{p.suffix}"))
        print("ancien checkpoint GAN (pertes différentes) mis de côté : entraînement repris de zéro")
        ck = None
    if ck is not None:
        G.load_state_dict(ck["G"]); D.load_state_dict(ck["D"]); G_ema.load_state_dict(ck["G_ema"])
        opt_g.load_state_dict(ck["opt_g"]); opt_d.load_state_dict(ck["opt_d"])
        start = ck["epoch"] + 1
        print(f"reprise à l'époque {start}")

    tl, vl = make_loaders(cfg, t["batch_size"])
    log = CSVLogger(log_path,
                    ["epoch", "step", "d", "g", "hole", "valid", "adv", "perc", "ms", "val_psnr", "vram_mb"],
                    resume=args.resume)
    fixed = next(iter(vl))
    step = start * len(tl)

    for epoch in range(start, t["epochs"]):
        G.train(); D.train()
        pbar = tqdm(tl, desc=f"GAN {epoch+1}/{t['epochs']}", leave=False)
        for img, mask in pbar:
            img, mask = img.to(dev, non_blocking=True), mask.to(dev, non_blocking=True)
            x = masked_input(img, mask)
            z1 = torch.randn(img.size(0), G.z_dim, device=dev)
            z2 = torch.randn_like(z1)

            # ---- discriminateur (hinge)
            with torch.no_grad():
                fake = composite(G(x, mask, z1), img, mask)
            d_loss = F.relu(1 - D(img, mask)).mean() + F.relu(1 + D(fake, mask)).mean()
            opt_d.zero_grad(set_to_none=True)
            d_loss.backward()
            opt_d.step()

            # ---- générateur
            out1, out2 = G(x, mask, z1), G(x, mask, z2)
            c1, c2 = composite(out1, img, mask), composite(out2, img, mask)
            l_hole = (mask * (out1 - img).abs()).sum() / (mask.sum() * 3 + 1e-6)
            l_valid = ((1 - mask) * (out1 - img).abs()).sum() / ((1 - mask).sum() * 3 + 1e-6)
            l_adv = -(D(c1, mask).mean() + D(c2, mask).mean()) / 2
            l_perc = perc(c1, img) if perc is not None else torch.zeros((), device=dev)
            l_ms = mode_seeking_loss(out1, out2, mask, z1, z2, t["ms_margin"])
            g_loss = (t["w_hole"] * l_hole + t["w_valid"] * l_valid + t["w_adv"] * l_adv
                      + t["w_perc"] * l_perc + t["w_ms"] * l_ms)
            opt_g.zero_grad(set_to_none=True)
            g_loss.backward()
            opt_g.step()
            # décroissance progressive : au début, la moyenne ne doit pas garder les poids initiaux
            ema_update(G_ema, G, min(t["ema"], (1 + step) / (10 + step)))

            step += 1
            if step % t["log_every"] == 0:
                row = dict(epoch=epoch, step=step, d=d_loss.item(), g=g_loss.item(), hole=l_hole.item(),
                           valid=l_valid.item(), adv=l_adv.item(), perc=l_perc.item(), ms=l_ms.item())
                log.log(**row)
                pbar.set_postfix(d=f"{row['d']:.3f}", hole=f"{row['hole']:.3f}")

        # ---- validation (G_ema, z fixe)
        psnrs = []
        with torch.no_grad():
            for img, mask in vl:
                img, mask = img.to(dev), mask.to(dev)
                z = torch.zeros(img.size(0), G.z_dim, device=dev)
                psnrs.append(psnr_batch(composite(G_ema(masked_input(img, mask), mask, z), img, mask), img))
        val_psnr = sum(psnrs) / len(psnrs)
        log.log(epoch=epoch, step=step, val_psnr=val_psnr, vram_mb=peak_vram_mb())
        print(f"époque {epoch+1} : PSNR val = {val_psnr:.2f} dB | VRAM max {peak_vram_mb():.0f} Mo")

        if (epoch + 1) % t["sample_every"] == 0 or epoch + 1 == t["epochs"]:
            img, mask = fixed[0][:8].to(dev), fixed[1][:8].to(dev)
            with torch.no_grad():
                samples = [composite(G_ema(masked_input(img, mask), mask), img, mask) for _ in range(3)]
            save_grid(results_dir(cfg, "train_samples") / f"gan_ep{epoch+1:03d}.png",
                      [masked_input(img, mask)] + samples + [img], nrow=8)

        if (epoch + 1) % t["save_every"] == 0 or epoch + 1 == t["epochs"]:
            save_checkpoint(out, G=G.state_dict(), D=D.state_dict(), G_ema=G_ema.state_dict(),
                            opt_g=opt_g.state_dict(), opt_d=opt_d.state_dict(), epoch=epoch,
                            model_args=model_args, loss_version=LOSS_VERSION, config=cfg)
    print(f"terminé → {out}")


if __name__ == "__main__":
    main()
