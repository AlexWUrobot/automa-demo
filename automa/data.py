"""Demonstrations plus per-module supervision built from the design and the VLM.

Token layout (the keys every module query can attend to):

    [ 64 image patches | L instruction words | 1 proprio | M module outputs ]

For each frame and module this builds:
    att_mask[m]   (K,) 1 on the keys the module should attend to
    att_valid[m]  1 if that attention label exists for this frame
    out[m]        (2,) target for the module's output head (xy or offset)
    out_valid[m]  1 if that output label exists for this frame
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .design import fill, parse_instruction
from .env import COLORS, SHAPES, TASKS, TEMPLATES, TableTop, expert_action, render
from .vlm import GRID, MockVLM, box_center, box_to_patches

N_PATCH = GRID * GRID
MAX_WORDS = 8
HORIZON = 4  # action chunk length


def build_vocab():
    words = {"<pad>"}
    for t in TEMPLATES.values():
        words.update(t.replace("{obj}", "").split())
    words.update(COLORS)
    words.update(SHAPES)
    return {w: i for i, w in enumerate(sorted(words, key=lambda w: (w != "<pad>", w)))}


VOCAB = build_vocab()


def tokenize(instr: str) -> np.ndarray:
    ids = [VOCAB[w] for w in instr.split()][:MAX_WORDS]
    return np.array(ids + [0] * (MAX_WORDS - len(ids)), dtype=np.int64)


@dataclass
class Layout:
    n_mod: int
    names: list

    @property
    def lang0(self):
        return N_PATCH

    @property
    def proprio(self):
        return N_PATCH + MAX_WORDS

    @property
    def mod0(self):
        return N_PATCH + MAX_WORDS + 1

    @property
    def n_keys(self):
        return self.mod0 + self.n_mod


def layout_for(design) -> Layout:
    names = [m["name"] for m in design["modules"]]
    return Layout(len(names), names)


def label_frame(design, lay: Layout, s, instr, vlm: MockVLM):
    """Turn one frame into attention and output targets for every module."""
    ctx = parse_instruction(instr)
    words = instr.split()
    M, K = lay.n_mod, lay.n_keys
    att_mask = np.zeros((M, K), np.float32)
    att_valid = np.zeros(M, np.float32)
    out = np.zeros((M, 2), np.float32)
    out_valid = np.zeros(M, np.float32)
    boxes = {}

    def ground(query):
        if query not in boxes:
            boxes[query] = vlm.detect(s, query)
        return boxes[query]

    for mi, m in enumerate(design["modules"]):
        ok = True
        for a in m["attend"]:
            kind, _, arg = a.partition(":")
            if kind == "image":
                q = fill(arg, ctx)
                box = ground(q) if q else None
                if box is None:
                    ok = False
                    continue
                att_mask[mi, :N_PATCH] = np.maximum(att_mask[mi, :N_PATCH], box_to_patches(box))
            elif kind == "language":
                phrase = ctx.get(arg.strip("{}"))
                if not phrase:
                    ok = False
                    continue
                for w in phrase.split():
                    if w in words:
                        att_mask[mi, lay.lang0 + words.index(w)] = 1.0
            elif kind == "module":
                att_mask[mi, lay.mod0 + lay.names.index(arg)] = 1.0
            elif a == "proprio":
                att_mask[mi, lay.proprio] = 1.0
        # A perception module whose box or words are missing gets no attention label for
        # this frame. Module/proprio targets are always available (missing upstream outputs
        # are removed later by `drop_unavailable_module_targets`).
        att_valid[mi] = float(ok)
        o = m["output"]
        if o and o != "action":
            kind, _, arg = o.partition(":")
            if kind == "xy":
                q = fill(arg, ctx)
                box = ground(q) if q else None
                if box is not None:
                    out[mi], out_valid[mi] = box_center(box), 1.0
            else:  # offset
                a, b = arg.split("->")
                qa, qb = fill(a, ctx), fill(b, ctx)
                ba = ground(qa) if qa else None
                bb = ground(qb) if qb else None
                if ba is not None and bb is not None:
                    out[mi], out_valid[mi] = box_center(bb) - box_center(ba), 1.0
    return att_mask, att_valid, out, out_valid


def drop_unavailable_module_targets(design, lay, att_mask, out_valid):
    """If an upstream module has no label for this frame (e.g. DEST in a 'touch' task),
    do not force downstream modules to attend to it."""
    for mi, m in enumerate(design["modules"]):
        for a in m["attend"]:
            if a.startswith("module:"):
                ui = lay.names.index(a.split(":", 1)[1])
                if design["modules"][ui]["output"] not in (None, "action") and not out_valid[ui]:
                    att_mask[mi, lay.mod0 + ui] = 0.0


def finalize_valid(att_mask, att_valid):
    att_valid *= (att_mask.sum(-1) > 0)


def collect(design, n_per_task: int, seed: int = 0, vlm: MockVLM | None = None,
            tasks=TASKS, expert_noise: float = 0.004):
    """Roll out the expert and label every frame. Returns a dict of numpy arrays."""
    vlm = vlm or MockVLM(seed=seed + 999)
    lay = layout_for(design)
    rng = np.random.default_rng(seed)
    cols = {k: [] for k in ("img", "lang", "prop", "act", "att_mask", "att_valid",
                            "out", "out_valid", "task")}
    ep = 0
    for task in tasks:
        n_ok = 0
        while n_ok < n_per_task:
            env = TableTop(seed=seed * 100_003 + ep)
            ep += 1
            s = env.reset(task)
            frames, acts = [], []
            done = False
            while not done:
                a = expert_action(s, rng, expert_noise)
                frames.append((render(s), env.proprio(),
                               label_frame(design, lay, s, s.instruction, vlm)))
                acts.append(a)
                s, done = env.step(a)
            if not env.success():
                continue
            n_ok += 1
            acts = np.stack(acts)
            lang = tokenize(s.instruction)
            for t, (img, prop, (am, av, o, ov)) in enumerate(frames):
                idx = np.minimum(np.arange(t, t + HORIZON), len(acts) - 1)
                drop_unavailable_module_targets(design, lay, am, ov)
                finalize_valid(am, av)
                cols["img"].append((img * 255).round().astype(np.uint8))
                cols["lang"].append(lang)
                cols["prop"].append(prop)
                cols["act"].append(acts[idx])
                cols["att_mask"].append(am)
                cols["att_valid"].append(av)
                cols["out"].append(o)
                cols["out_valid"].append(ov)
                cols["task"].append(TASKS.index(task))
    return {k: np.stack(v) for k, v in cols.items()}
