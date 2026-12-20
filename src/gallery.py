"""Failure gallery from results/errors.csv."""
import csv
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

CAUSES = ["light", "angle", "background", "look_alike", "label_error", "other"]


def tile(ax, row, n):
    img = ImageOps.exif_transpose(Image.open(Path("data/test") / row["file"])).convert("RGB")
    img.thumbnail((300, 300))
    ax.imshow(img)
    ax.set_title(f"#{n} true {row['true']}\npred {row['pred']} ({float(row['confidence']):.2f})",
                 fontsize=7)
    ax.axis("off")


def main():
    rows = list(csv.DictReader(open("results/errors.csv", encoding="utf-8")))
    filled = [r for r in rows if r["cause"].strip()]
    if not filled:
        cols = 8
        nr = (len(rows) + cols - 1) // cols
        fig, axes = plt.subplots(nr, cols, figsize=(cols * 1.9, nr * 2.2))
        for i, ax in enumerate(axes.flat):
            if i < len(rows):
                tile(ax, rows[i], i + 1)   # #n = row n of errors.csv
            else:
                ax.axis("off")
        fig.tight_layout()
        fig.savefig("results/errors_unsorted.png", dpi=130)
        print(f"{len(rows)} errors -> results/errors_unsorted.png. Fill 'cause' in results/errors.csv.")
        return

    bad = [r["cause"] for r in filled if r["cause"] not in CAUSES]
    assert not bad, f"unknown causes {set(bad)}; use one of {CAUSES}"
    groups = {c: [r for r in filled if r["cause"] == c] for c in CAUSES}
    groups = {c: g for c, g in groups.items() if g}
    cols = max(min(len(g), 6) for g in groups.values())
    fig, axes = plt.subplots(len(groups), cols, figsize=(cols * 2.0, len(groups) * 2.4), squeeze=False)
    for r_i, (cause, g) in enumerate(groups.items()):
        for c_i in range(cols):
            ax = axes[r_i][c_i]
            if c_i < len(g):
                tile(ax, g[c_i], rows.index(g[c_i]) + 1)
            else:
                ax.axis("off")
        axes[r_i][0].text(-0.15, 0.5, f"{cause}\n({len(g)})", transform=axes[r_i][0].transAxes,
                          ha="right", va="center", fontsize=10, weight="bold")
    fig.tight_layout()
    fig.savefig("results/failure_gallery.png", dpi=130, bbox_inches="tight")
    print({c: len(g) for c, g in groups.items()}, "-> results/failure_gallery.png")


if __name__ == "__main__":
    main()
