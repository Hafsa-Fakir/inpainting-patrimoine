"""Évaluation de toutes les méthodes sur le split test.

    python -m src.evaluate --config configs/base.yaml [--set eval.max_images=50]

Pour chaque méthode × type de masque (carré, central, irrégulier) × taille (10, 20, 40 %) :
mêmes images, mêmes masques (déterministes) → comparaison équitable.

Produit dans results/ :
  metrics_raw.csv          une ligne par image × méthode × masque
  metrics_summary.csv/.md  moyennes ± erreur-type
  figures/metrics_vs_ratio.png     effet de la taille de la zone manquante
  figures/qualitative_<type>_<taille>.png   comparaison visuelle des méthodes
  figures/diversity_<méthode>.png  les 4 propositions des méthodes génératives
"""
from __future__ import annotations

import time

import matplotlib
import pandas as pd
import torch
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .data import InpaintDataset, masked_input, read_split  # noqa: E402
from .inpaint import build_methods  # noqa: E402
from .metrics import LPIPS, diversity, hole_l1, psnr, ssim  # noqa: E402
from .train_common import results_dir  # noqa: E402
from .utils import base_argparser, get_device, load_config, seed_everything, to_uint8  # noqa: E402

METRICS = ["psnr", "ssim", "lpips", "hole_l1", "lpips_best", "diversity"]
LABELS = {"psnr": "PSNR (dB) ↑", "ssim": "SSIM ↑", "lpips": "LPIPS ↓", "hole_l1": "L1 trou ↓",
          "lpips_best": "LPIPS meilleur-de-n ↓", "diversity": "Diversité (LPIPS) ↑"}


def run(cfg: dict) -> pd.DataFrame:
    seed_everything(cfg["seed"])
    dev = get_device(cfg["device"])
    e, size = cfg["eval"], cfg["data"]["size"]
    files = read_split(cfg["paths"]["splits"], "test")
    if e.get("max_images"):
        files = files[: e["max_images"]]
    methods = build_methods(cfg, dev)
    lp = LPIPS(dev)
    out_dir, fig_dir = results_dir(cfg), results_dir(cfg, "figures")
    print(f"{len(files)} images test | méthodes : {list(methods)} | {dev}")

    rows, examples = [], {}
    k_fig = e.get("n_figure_examples", 6)
    for kind in e["mask_types"]:
        for ratio in e["ratios"]:
            ds = InpaintDataset(files, size, "eval", eval_kind=kind, eval_ratio=ratio, seed=cfg["seed"])
            loader = DataLoader(ds, e["batch_size"], shuffle=False)
            for name, method in methods.items():
                n = e["n_samples"] if method.stochastic else 1
                idx0 = 0
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                for img, mask in loader:
                    t0 = time.perf_counter()
                    props = method(img, mask, n).cpu()           # (B,n,3,H,W)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    dt = (time.perf_counter() - t0) / img.size(0)
                    first = props[:, 0]
                    m = {"psnr": psnr(first, img), "ssim": ssim(first, img), "lpips": lp(first, img),
                         "hole_l1": hole_l1(first, img, mask),
                         "lpips_best": torch.stack([lp(props[:, j], img) for j in range(n)]).min(0).values,
                         "diversity": diversity(lp, props)}
                    for b in range(img.size(0)):
                        rows.append(dict(method=name, mask_type=kind, ratio=ratio, image=idx0 + b,
                                         coverage=float(mask[b].mean()), sec_per_image=dt,
                                         **{k: float(v[b]) for k, v in m.items()}))
                    if idx0 < k_fig:
                        ex = examples.setdefault((kind, ratio), {"img": img[:k_fig], "mask": mask[:k_fig]})
                        ex[name] = props[:k_fig]
                    idx0 += img.size(0)
                vram = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0
                for r in rows[-len(ds):]:
                    r["peak_vram_mb"] = vram
                last = pd.DataFrame(rows[-len(ds):])
                print(f"  {kind:9s} {int(ratio*100):2d}% {name:15s} PSNR {last.psnr.mean():5.2f} | "
                      f"SSIM {last.ssim.mean():.3f} | LPIPS {last.lpips.mean():.3f} | "
                      f"div {last.diversity.mean():.3f} | {last.sec_per_image.mean()*1000:.0f} ms/img")

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "metrics_raw.csv", index=False)
    write_summary(df, out_dir)
    plot_vs_ratio(df, fig_dir)
    plot_examples(examples, list(methods), fig_dir)
    plot_diversity(examples, [k for k, mth in methods.items() if mth.stochastic], fig_dir, e["n_samples"])
    print(f"résultats écrits dans {out_dir}")
    return df


def write_summary(df: pd.DataFrame, out_dir):
    agg = {k: ["mean", "sem"] for k in METRICS}
    agg.update(sec_per_image="mean", peak_vram_mb="max")
    by_ratio = df.groupby(["method", "ratio"]).agg(agg)
    by_all = df.groupby(["method", "mask_type", "ratio"]).agg(agg)
    by_all.to_csv(out_dir / "metrics_summary.csv")
    with open(out_dir / "metrics_summary.md", "w", encoding="utf-8") as f:
        for title, tab in [("Par méthode et taille de trou (moyenne sur les 3 types de masque)", by_ratio),
                           ("Détail par type de masque", by_all)]:
            f.write(f"## {title}\n\n")
            keys = list(tab.index.names)
            f.write("| " + " | ".join(keys + [LABELS[k] for k in METRICS] + ["ms/img", "VRAM (Mo)"]) + " |\n")
            f.write("|" + "---|" * (len(keys) + len(METRICS) + 2) + "\n")
            for idx, r in tab.iterrows():
                idx = idx if isinstance(idx, tuple) else (idx,)
                cells = [f"{int(v*100)} %" if isinstance(v, float) else str(v) for v in idx]
                cells += [f"{r[(k, 'mean')]:.3f} ± {r[(k, 'sem')]:.3f}" for k in METRICS]
                cells += [f"{r[('sec_per_image', 'mean')]*1000:.0f}", f"{r[('peak_vram_mb', 'max')]:.0f}"]
                f.write("| " + " | ".join(cells) + " |\n")
            f.write("\n")


def plot_vs_ratio(df, fig_dir):
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    g = df.groupby(["method", "ratio"])
    for ax, k in zip(axes, ["psnr", "ssim", "lpips", "diversity"]):
        mean, sem = g[k].mean().unstack(0), g[k].sem().unstack(0)
        for meth in mean.columns:
            ax.errorbar(mean.index * 100, mean[meth], yerr=sem[meth], marker="o", capsize=3, label=meth)
        ax.set_xlabel("taille de la zone manquante (%)")
        ax.set_title(LABELS[k])
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "metrics_vs_ratio.png", dpi=150)
    plt.close(fig)


def _show(ax, x, title=None):
    ax.imshow(to_uint8(x))
    ax.set_xticks([]); ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)


def plot_examples(examples, names, fig_dir):
    for (kind, ratio), ex in examples.items():
        k = ex["img"].size(0)
        cols = ["entrée abîmée"] + names + ["original"]
        fig, axes = plt.subplots(k, len(cols), figsize=(1.8 * len(cols), 1.8 * k), squeeze=False)
        for i in range(k):
            shown = masked_input(ex["img"][i], ex["mask"][i]) + ex["mask"][i]  # trou en blanc
            _show(axes[i, 0], shown, cols[0] if i == 0 else None)
            for j, nme in enumerate(names):
                _show(axes[i, j + 1], ex[nme][i, 0], nme if i == 0 else None)
            _show(axes[i, -1], ex["img"][i], cols[-1] if i == 0 else None)
        fig.suptitle(f"masque {kind}, {int(ratio*100)} %")
        fig.tight_layout()
        fig.savefig(fig_dir / f"qualitative_{kind}_{int(ratio*100)}.png", dpi=120)
        plt.close(fig)


def plot_diversity(examples, names, fig_dir, n):
    key = ("irregular", 0.4) if ("irregular", 0.4) in examples else next(iter(examples), None)
    if key is None:
        return
    ex = examples[key]
    for nme in names:
        k = min(4, ex["img"].size(0))
        fig, axes = plt.subplots(k, n + 2, figsize=(1.8 * (n + 2), 1.8 * k), squeeze=False)
        for i in range(k):
            _show(axes[i, 0], masked_input(ex["img"][i], ex["mask"][i]) + ex["mask"][i],
                  "entrée" if i == 0 else None)
            for j in range(n):
                _show(axes[i, j + 1], ex[nme][i, j], f"proposition {j+1}" if i == 0 else None)
            _show(axes[i, -1], ex["img"][i], "original" if i == 0 else None)
        fig.suptitle(f"{nme} : {n} propositions (masque {key[0]}, {int(key[1]*100)} %)")
        fig.tight_layout()
        fig.savefig(fig_dir / f"diversity_{nme}.png", dpi=120)
        plt.close(fig)


def main():
    args = base_argparser(__doc__, "configs/base.yaml").parse_args()
    run(load_config(args.config, args.set))


if __name__ == "__main__":
    main()
