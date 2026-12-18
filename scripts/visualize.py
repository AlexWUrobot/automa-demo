"""Show where each module looks during a closed-loop rollout.

    python scripts/visualize.py --ckpt results/automa_s0.pt --task place --seed 3 \
        --compare results/baseline_e2e_s0.pt --png docs/attention.png --gif docs/rollout.gif
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from automa.data import layout_for  # noqa: E402
from automa.design import design_modules  # noqa: E402
from automa.env import TableTop  # noqa: E402
from automa.model import ModularAttentionPolicy  # noqa: E402
from automa.train import rollout  # noqa: E402
from automa.vlm import GRID  # noqa: E402

IMAGE_MODULES = ("OBJECT", "DEST", "GRIPPER")


def load(path, design):
    m = ModularAttentionPolicy(design, layout_for(design))
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.eval()


def heat(ax, img, attn, title):
    ax.imshow(img, extent=(0, 1, 0, 1))
    h = attn[: GRID * GRID].reshape(GRID, GRID)
    shown = np.ma.masked_less(h, 0.05)        # hide patches with < 5% of the attention
    ax.imshow(shown, extent=(0, 1, 0, 1), cmap="cool", alpha=0.6, vmin=0, vmax=1,
              interpolation="nearest")
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def panel(frames, models, names, design, t_list, path):
    lay = layout_for(design)
    mods = [n for n in IMAGE_MODULES if n in lay.names]
    rows = len(models)
    cols = len(t_list) * len(mods)
    fig, axes = plt.subplots(rows, cols, figsize=(1.6 * cols, 1.9 * rows + 0.4), squeeze=False)
    for r, (fr, name) in enumerate(zip(frames, names)):
        for j, t in enumerate(t_list):
            t = min(t, len(fr) - 2)
            img, attn, instr = fr[t]
            for k, mod in enumerate(mods):
                heat(axes[r, j * len(mods) + k], img, attn[lay.names.index(mod)],
                     f"{name}\n{mod} t={t}")
    fig.suptitle(f'"{frames[0][0][2]}": attention of the image modules', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print("wrote", path)


def gif(fr, design, path):
    from PIL import Image

    lay = layout_for(design)
    mods = [n for n in IMAGE_MODULES if n in lay.names]
    imgs = []
    for img, attn, instr in fr:
        fig, axes = plt.subplots(1, len(mods) + 1, figsize=(2.2 * (len(mods) + 1), 2.6))
        axes[0].imshow(img, extent=(0, 1, 0, 1))
        axes[0].set_title("scene", fontsize=9)
        axes[0].axis("off")
        for k, mod in enumerate(mods):
            if attn is None:
                axes[k + 1].imshow(img, extent=(0, 1, 0, 1))
                axes[k + 1].set_title(mod, fontsize=9)
                axes[k + 1].axis("off")
            else:
                heat(axes[k + 1], img, attn[lay.names.index(mod)], mod)
        fig.suptitle(instr, fontsize=10)
        fig.tight_layout()
        fig.canvas.draw()
        imgs.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
        plt.close(fig)
    imgs[0].save(path, save_all=True, append_images=imgs[1:] + [imgs[-1]] * 6, duration=220, loop=0)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--compare", default=None, help="second checkpoint, e.g. the baseline")
    ap.add_argument("--design", default=None, help="design.json (defaults to the offline design)")
    ap.add_argument("--task", default="place")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--png", default="docs/attention.png")
    ap.add_argument("--gif", default=None)
    args = ap.parse_args()
    design = json.load(open(args.design)) if args.design else design_modules("offline")

    paths = [args.ckpt] + ([args.compare] if args.compare else [])
    names = [os.path.basename(p).rsplit("_s", 1)[0] for p in paths]
    frames = []
    for p in paths:
        ok, fr = rollout(load(p, design), TableTop(seed=args.seed), args.task, record=True)
        print(f"{os.path.basename(p)}: {'success' if ok else 'failure'} in {len(fr) - 1} steps")
        frames.append(fr)
    n = len(frames[0]) - 1
    os.makedirs(os.path.dirname(args.png) or ".", exist_ok=True)
    panel(frames, paths, names, design, [0, n // 2], args.png)
    if args.gif:
        gif(frames[0], design, args.gif)


if __name__ == "__main__":
    main()
