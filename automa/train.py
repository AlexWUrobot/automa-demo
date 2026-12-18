"""Training (with colour-swap augmentation) and closed-loop evaluation."""
from __future__ import annotations

import time

import numpy as np
import torch

from .data import VOCAB, layout_for, tokenize
from .env import COLORS, TASKS, TableTop, render
from .model import ModularAttentionPolicy, act_from_obs, losses

VARIANTS = {
    # name: (supervise attention, supervise module outputs)
    "automa": (True, True),
    "outputs_only": (False, True),
    "baseline_e2e": (False, False),
}


def to_torch(data, device):
    out = {}
    for k, v in data.items():
        t = torch.from_numpy(v)
        if k in ("prop", "act", "att_mask", "att_valid", "out", "out_valid"):
            t = t.float()
        out[k] = t.to(device)
    return out


_PALETTE = torch.tensor([[round(c * 255) for c in rgb] for rgb in COLORS.values()],
                        dtype=torch.uint8)
_COLOR_IDS = torch.tensor([VOCAB[c] for c in COLORS])


def augment_colors(b, g):
    """Swap object colours at random, the same way in the image and in the instruction.

    Objects are drawn in flat palette colours, so the swap is exact. Labels are positions
    and do not change. This stops a policy from memorising which colour sat where in the
    few training scenes, and makes it ground colour words in pixels."""
    img, lang = b["img"].clone(), b["lang"].clone()
    B, K = img.shape[0], len(_PALETTE)
    perm = torch.argsort(torch.rand(B, K, generator=g), dim=1)             # B, K
    pal = _PALETTE.to(img.device)
    masks = (img.unsqueeze(3) == pal.view(1, 1, 1, K, 3)).all(-1)            # B,H,W,K
    for k in range(K):
        new = pal[perm[:, k]].view(B, 1, 1, 3)
        img = torch.where(masks[..., k:k + 1], new, img)
        new_id = _COLOR_IDS.to(lang.device)[perm[:, k]].view(B, 1)
        lang = torch.where(b["lang"] == _COLOR_IDS[k], new_id, lang)
    return {**b, "img": img, "lang": lang}


def train(design, data, variant="automa", epochs=40, batch=64, lr=2e-3, seed=0,
          device="cpu", log_every=10, verbose=True, augment=True):
    torch.manual_seed(seed)
    use_att, use_out = VARIANTS[variant]
    lay = layout_for(design)
    model = ModularAttentionPolicy(design, lay).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n = len(data["img"])
    steps = epochs * ((n + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    D = to_torch(data, device)
    g = torch.Generator().manual_seed(seed)
    t0 = time.time()
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g)
        agg = {}
        for i in range(0, n, batch):
            idx = perm[i:i + batch].to(device)
            b = {k: v[idx] for k, v in D.items()}
            if augment:
                b = augment_colors(b, g)
            loss, logs = losses(model, b, use_att, use_out)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            for k, v in logs.items():
                agg[k] = agg.get(k, 0.0) + v * len(idx)
        if verbose and (ep % log_every == 0 or ep == epochs - 1):
            msg = "  ".join(f"{k}={v / n:.4f}" for k, v in agg.items())
            print(f"  [{variant}] epoch {ep:3d}  {msg}  ({time.time() - t0:.0f}s)", flush=True)
    model.eval()
    return model


def rollout(model, env: TableTop, task, record=False, device="cpu"):
    s = env.reset(task)
    lang = torch.from_numpy(tokenize(s.instruction)).to(device)
    frames, done = [], False
    while not done:
        img = torch.from_numpy((render(s) * 255).round().astype(np.uint8)).to(device)
        prop = torch.from_numpy(env.proprio()).to(device)
        a, attn = act_from_obs(model, img, lang, prop)
        if record:
            frames.append((render(s), attn, s.instruction))
        s, done = env.step(a)
    ok = env.success()
    if record:
        frames.append((render(s), None, s.instruction))
    return ok, frames


def evaluate(model, n_per_task=50, seed=10_000, device="cpu"):
    """Success rate per task on unseen scenes (seeds disjoint from training)."""
    res = {}
    for ti, task in enumerate(TASKS):
        ok = 0
        for i in range(n_per_task):
            env = TableTop(seed=seed + 1000 * ti + i)
            ok += rollout(model, env, task, device=device)[0]
        res[task] = ok / n_per_task
    res["mean"] = float(np.mean([res[t] for t in TASKS]))
    return res


@torch.no_grad()
def probe(model, data, device="cpu", n=2000):
    """Offline checks on held-out frames: attention on the labelled keys, and output error."""
    D = to_torch({k: v[:n] for k, v in data.items()}, device)
    _, outs, attn = model(D["img"], D["lang"], D["prop"])
    mass = (attn * D["att_mask"]).sum(-1)
    v = D["att_valid"]
    res = {}
    for m, name in enumerate(model.lay.names):
        row = {"attn_on_target": float((mass[:, m] * v[:, m]).sum() / v[:, m].sum().clamp(min=1))}
        if model.out_kind[m] in ("xy", "offset"):
            ov = D["out_valid"][:, m]
            err = (outs[m] - D["out"][:, m]).norm(dim=-1)
            row["out_err"] = float((err * ov).sum() / ov.sum().clamp(min=1))
        res[name] = row
    return res
