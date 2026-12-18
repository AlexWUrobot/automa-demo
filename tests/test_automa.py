import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from automa.data import collect, layout_for  # noqa: E402
from automa.design import OFFLINE_DESIGN, design_modules, fill, parse_instruction, validate  # noqa: E402
from automa.env import TASKS, TableTop, expert_action  # noqa: E402
from automa.vlm import MockVLM, box_to_patches  # noqa: E402


@pytest.mark.parametrize("task", TASKS)
def test_expert_solves_every_task(task):
    for seed in range(30):
        env = TableTop(seed=seed)
        s = env.reset(task)
        done = False
        while not done:
            s, done = env.step(expert_action(s))
        assert env.success(), (task, seed)


def test_parse_and_fill():
    ctx = parse_instruction("put the red cube in the bowl")
    assert ctx == {"object": "red cube", "destination": "bowl"}
    assert fill("{object}", ctx) == "red cube"
    ctx = parse_instruction("touch the blue ball")
    assert ctx["destination"] is None and fill("{destination}", ctx) is None


def test_validate_rejects_bad_designs():
    validate(design_modules("offline"))
    bad = {"modules": [dict(m) for m in OFFLINE_DESIGN["modules"]]}
    bad["modules"][1]["inputs"] = ["CONTROL"]          # refers to a later module
    with pytest.raises(ValueError):
        validate(bad)
    bad = {"modules": [dict(m) for m in OFFLINE_DESIGN["modules"][:-1]]}   # no action module
    with pytest.raises(ValueError):
        validate(bad)


def test_box_to_patches_marks_the_right_cell():
    m = box_to_patches(np.array([0.01, 0.95, 0.05, 0.99])).reshape(8, 8)
    assert m[0, 0] == 1 and m.sum() == 1               # top-left of the table = image row 0


def test_perfect_vlm_labels_point_at_the_target():
    design = design_modules("offline")
    lay = layout_for(design)
    data = collect(design, 2, seed=1, vlm=MockVLM(jitter=0, miss=0, confuse=0), tasks=("place",))
    obj = lay.names.index("OBJECT")
    assert data["att_valid"][:, obj].all()
    # the OBJECT label sits on image patches only, and the xy label is inside the table
    assert data["att_mask"][:, obj, lay.lang0:].sum() == 0
    assert ((data["out"][:, obj] > 0) & (data["out"][:, obj] < 1)).all()
    # "place" has a destination, so DEST is supervised
    assert data["out_valid"][:, lay.names.index("DEST")].all()


def test_policy_forward_and_attention_shapes():
    torch = pytest.importorskip("torch")
    from automa.model import ModularAttentionPolicy, losses
    from automa.train import to_torch

    design = design_modules("offline")
    lay = layout_for(design)
    data = collect(design, 1, seed=2)
    b = to_torch({k: v[:16] for k, v in data.items()}, "cpu")
    model = ModularAttentionPolicy(design, lay)
    act, outs, attn = model(b["img"], b["lang"], b["prop"])
    assert act.shape == (16, 4, 3)
    assert attn.shape == (16, lay.n_mod, lay.n_keys)
    assert torch.allclose(attn.sum(-1), torch.ones(16, lay.n_mod), atol=1e-5)
    # a module never attends to itself or to later modules
    for m in range(lay.n_mod):
        assert attn[:, m, lay.mod0 + m:].abs().max() == 0
    loss, logs = losses(model, b, True, True)
    loss.backward()
    assert set(logs) == {"bc", "att", "out"}


def test_color_augmentation_is_consistent():
    torch = pytest.importorskip("torch")
    from automa.data import VOCAB, tokenize
    from automa.env import COLORS, render
    from automa.train import augment_colors

    env = TableTop(seed=4)
    s = env.reset("reach")
    img = torch.from_numpy((render(s) * 255).round().astype(np.uint8))[None]
    lang = torch.from_numpy(tokenize(s.instruction))[None]
    out = augment_colors({"img": img, "lang": lang}, torch.Generator().manual_seed(1))
    inv = {v: k for k, v in VOCAB.items()}
    new_color = inv[int(out["lang"][0, 2])]
    assert new_color in COLORS
    # the pixel at the target object now has the colour named in the new instruction
    p = s.objects[s.target].pos
    r, c = int((1 - p[1]) * 48), int(p[0] * 48)
    expect = np.array([round(x * 255) for x in COLORS[new_color]])
    assert (out["img"][0, r, c].numpy() == expect).all()
