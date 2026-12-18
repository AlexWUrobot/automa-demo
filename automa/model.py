"""Step 3 of AutoMA: a modular-attention policy built from the design.

Every module in the design gets one learnable query ("slot") token. Modules run in design
order. Module m builds its query from its slot plus the outputs of its `inputs`, then
attends (one head) over

    [image patches | instruction words | proprio | outputs of earlier modules]

Later modules are masked out, so information flows through the hierarchy the LLM wrote.
The module's output token goes to its head (xy / offset / action) and to later modules.

The same network is used for the baseline. The baseline is trained only on the action
(end-to-end behaviour cloning, like ModAttn without the rich context). AutoMA adds

    supervised attention  L_att = -sum_k t_k log a_k,  t = uniform over the labelled keys
    module outputs        L_out = SmoothL1(head_m(h_m), VLM label)

ModAttn's own attention loss, (1 - sum_{k in target} a_k)^2 (its Eq. 2), is available as
att_loss="mse". In this demo it trained much more slowly. When attention starts out uniform
over ~80 keys its gradient is tiny, and it lets the LANG module satisfy its label by
attending to "cube" alone, which drops the colour word.

Two small inductive biases help with the little data used here. Image-patch keys carry
content only, with position in the values. The xy heads add a spatial soft-argmax (the
attention-weighted patch centre). Both variants get the same network.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import HORIZON, MAX_WORDS, N_PATCH, VOCAB, Layout
from .env import MAX_STEP
from .vlm import GRID


class ModularAttentionPolicy(nn.Module):
    def __init__(self, design: dict, lay: Layout, d: int = 64):
        super().__init__()
        self.design, self.lay, self.d = design, lay, d
        mods = design["modules"]
        self.inputs = [[lay.names.index(u) for u in m["inputs"]] for m in mods]
        self.out_kind = [(m["output"] or "none").split(":")[0] for m in mods]

        # base tokens
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, d, kernel_size=48 // GRID, stride=48 // GRID), nn.ReLU(),
        )
        self.patch_pos = nn.Parameter(torch.randn(1, N_PATCH, d) * 0.1)
        self.patch_proj = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d))
        self.word = nn.Sequential(nn.Embedding(len(VOCAB), d), nn.LayerNorm(d))
        self.word_pos = nn.Parameter(torch.randn(1, MAX_WORDS, d) * 0.1)
        self.prop = nn.Sequential(nn.Linear(3, d), nn.ReLU(), nn.Linear(d, d), nn.LayerNorm(d))

        # modules
        M = lay.n_mod
        self.slot = nn.Parameter(torch.randn(M, d) * 0.1)
        self.in_proj = nn.ModuleList([nn.Linear(d, d) for _ in range(M)])
        self.q = nn.ModuleList([nn.Linear(d, d) for _ in range(M)])
        self.k = nn.ModuleList([nn.Linear(d, d) for _ in range(M)])
        self.v = nn.ModuleList([nn.Linear(d, d) for _ in range(M)])
        self.norm1 = nn.ModuleList([nn.LayerNorm(d) for _ in range(M)])
        self.norm2 = nn.ModuleList([nn.LayerNorm(d) for _ in range(M)])
        self.mlp = nn.ModuleList([nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
                                  for _ in range(M)])
        # patch centres in table coordinates, for the soft-argmax prior of the xy heads
        c = (torch.arange(GRID, dtype=torch.float32) + 0.5) / GRID
        cy, cx = torch.meshgrid(1.0 - c, c, indexing="ij")     # image row 0 = top of table
        self.register_buffer("centres", torch.stack([cx, cy], -1).view(-1, 2))
        self.heads = nn.ModuleList()
        for kind in self.out_kind:
            if kind == "action":
                self.heads.append(nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(),
                                                nn.Linear(2 * d, HORIZON * 3)))
            elif kind in ("xy", "offset"):
                self.heads.append(nn.Linear(d, 2))
            else:
                self.heads.append(nn.Identity())

    def base_tokens(self, img, lang, prop):
        """Returns (keys, values, pad). Image-patch keys carry content only; their position
        goes into the values. Grounding "the red cube" then has to match what a patch looks
        like, not where things were in the training scenes."""
        x = self.cnn(img.permute(0, 3, 1, 2))                    # B, d, 8, 8
        patches = self.patch_proj(x.flatten(2).transpose(1, 2))
        words = self.word(lang) + self.word_pos
        prop = self.prop(prop).unsqueeze(1)
        keys = torch.cat([patches, words, prop], 1)
        vals = torch.cat([patches + self.patch_pos.expand(len(img), -1, -1), words, prop], 1)
        return keys, vals, lang == 0

    def forward(self, img, lang, prop):
        """img uint8/float (B,48,48,3), lang (B,L), prop (B,3).
        Returns (action (B,H,3), module outputs list, attention (B,M,K))."""
        if img.dtype == torch.uint8:
            img = img.float() / 255.0
        B = img.shape[0]
        base_k, base_v, pad = self.base_tokens(img, lang, prop)
        lay = self.lay
        n_base = base_k.shape[1]
        hs, attns, outs = [], [], []
        key_pad = torch.cat([torch.zeros(B, N_PATCH, dtype=torch.bool, device=img.device), pad,
                             torch.zeros(B, 1, dtype=torch.bool, device=img.device)], 1)
        for m in range(lay.n_mod):
            q_in = self.slot[m].expand(B, -1)
            for u in self.inputs[m]:
                q_in = q_in + self.in_proj[m](hs[u])
            q_in = self.norm1[m](q_in)
            prev = [h.unsqueeze(1) for h in hs]                              # earlier modules only
            keys = torch.cat([base_k] + prev, 1)
            vals = torch.cat([base_v] + prev, 1)
            logits = torch.einsum("bd,bkd->bk", self.q[m](q_in), self.k[m](keys)) / self.d ** 0.5
            logits = logits.masked_fill(torch.cat([key_pad, torch.zeros(B, m, dtype=torch.bool,
                                                                         device=img.device)], 1),
                                        float("-inf"))
            a = logits.softmax(-1)
            ctx = torch.einsum("bk,bkd->bd", a, self.v[m](vals))
            h = self.norm2[m](q_in + ctx)
            h = h + self.mlp[m](h)
            hs.append(h)
            full = torch.zeros(B, lay.n_keys, device=img.device)
            full[:, : n_base + m] = a
            attns.append(full)
            o = self.heads[m](h)
            if self.out_kind[m] == "xy":
                # spatial soft-argmax: attention-weighted patch centre plus a learned correction
                o = o + a[:, :N_PATCH] @ self.centres
            outs.append(o)
        act = outs[-1].view(B, HORIZON, 3)
        return act, outs, torch.stack(attns, 1)


def losses(model, batch, use_attention: bool, use_outputs: bool, w_att=1.0, w_out=1.0,
           att_loss: str = "xent"):
    act, outs, attn = model(batch["img"], batch["lang"], batch["prop"])
    tgt = batch["act"]
    bc = F.mse_loss(act[..., :2], tgt[..., :2] / MAX_STEP) + \
        F.binary_cross_entropy_with_logits(act[..., 2], tgt[..., 2])
    logs = {"bc": bc.item()}
    total = bc
    if use_attention:
        mass = (attn * batch["att_mask"]).sum(-1)                        # B, M
        valid = batch["att_valid"]
        if att_loss == "mse":     # ModAttn Eq. 2: push the attention mass toward 1
            per = (1 - mass) ** 2
        elif att_loss == "nll":   # -log(mass): same optimum, larger gradient when mass ~ 0
            per = -torch.log(mass.clamp(min=1e-6))
        else:                     # cross-entropy to a uniform distribution over the labelled keys
            tgt = batch["att_mask"] / batch["att_mask"].sum(-1, keepdim=True).clamp(min=1)
            per = -(tgt * torch.log(attn.clamp(min=1e-6))).sum(-1)
        la = (per * valid).sum() / valid.sum().clamp(min=1)
        total = total + w_att * la
        logs["att"] = la.item()
    if use_outputs:
        lo, n = 0.0, 0
        for m, kind in enumerate(model.out_kind):
            if kind in ("xy", "offset"):
                v = batch["out_valid"][:, m]
                err = F.smooth_l1_loss(outs[m] * 1.0, batch["out"][:, m], reduction="none",
                                       beta=0.05).sum(-1)
                lo = lo + (err * v).sum() / v.sum().clamp(min=1)
                n += 1
        lo = lo * 10.0 / max(n, 1)
        total = total + w_out * lo
        logs["out"] = lo.item()
    return total, logs


@torch.no_grad()
def act_from_obs(model, img, lang, prop):
    a, _, attn = model(img[None], lang[None], prop[None])
    a = a[0, 0]
    out = torch.cat([a[:2] * MAX_STEP, (a[2:] > 0).float()])
    return out.cpu().numpy(), attn[0].cpu().numpy()
