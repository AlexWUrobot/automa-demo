"""Step 1 of AutoMA: a language model designs the module hierarchy.

The design is a small JSON program. Each module has:

    name         unique upper-case id
    description  what the module computes (free text, for humans)
    inputs       upstream modules whose outputs condition this module's query
    attend       where this module *should* look. Each entry is one of
                   "image:<query>"     image patches a VLM grounds for <query>
                   "language:<slot>"   the instruction words that fill <slot>
                   "module:<NAME>"     the output token of an upstream module
                   "proprio"           the robot-state token
    output       what the module predicts, used as an extra training signal
                   "xy:<query>"            centre of the VLM box for <query>
                   "offset:<from>-><to>"   centre(<to>) - centre(<from>)
                   "action"                the action chunk (exactly one module)
                   null                    no output head

Queries may contain context slots, "{object}" and "{destination}". They are filled per
demonstration from the instruction (see `parse_instruction`), so one design covers every
task. A slot that is empty for a demonstration (e.g. no destination in "touch the red
cube") switches that supervision term off for that sample.

Two backends:
    offline  returns the design below, written the way the LLM is asked to write it. It is
             the default so the demo runs with no API key.
    claude   asks Claude (claude-opus-5-5) for a design given the task list, then checks it
             with `validate`. Needs `pip install anthropic` and an API key.
"""
from __future__ import annotations

import json
import re

from .env import COLORS, SHAPES, TEMPLATES

SLOTS = ("object", "destination")

OFFLINE_DESIGN = {
    "modules": [
        {"name": "LANG", "description": "Find the words naming the object to manipulate.",
         "inputs": [], "attend": ["language:{object}"], "output": None},
        {"name": "OBJECT", "description": "Locate the instructed object in the image.",
         "inputs": ["LANG"], "attend": ["image:{object}"], "output": "xy:{object}"},
        {"name": "DEST", "description": "Locate the destination (the bowl) in the image.",
         "inputs": [], "attend": ["image:{destination}"], "output": "xy:{destination}"},
        {"name": "GRIPPER", "description": "Locate the robot gripper in the image.",
         "inputs": [], "attend": ["image:robot gripper"], "output": "xy:robot gripper"},
        {"name": "OBJ_OFFSET", "description": "Vector from the gripper to the object.",
         "inputs": ["OBJECT", "GRIPPER"], "attend": ["module:OBJECT", "module:GRIPPER"],
         "output": "offset:robot gripper->{object}"},
        {"name": "DEST_OFFSET", "description": "Vector from the gripper to the destination.",
         "inputs": ["DEST", "GRIPPER"], "attend": ["module:DEST", "module:GRIPPER"],
         "output": "offset:robot gripper->{destination}"},
        {"name": "CONTROL", "description": "Choose the next motions and gripper command from "
                                           "the task words, both offsets and the gripper state.",
         "inputs": ["LANG", "OBJ_OFFSET", "DEST_OFFSET"],
         "attend": ["module:LANG", "module:OBJ_OFFSET", "module:DEST_OFFSET", "proprio"],
         "output": "action"},
    ]
}


# ------------------------------------------------------------------ context parsing
_OBJ_RE = re.compile(r"the (" + "|".join(COLORS) + r") (" + "|".join(SHAPES) + r")")


def parse_instruction(instr: str) -> dict:
    """Fill the context slots for one instruction.

    In the paper this context comes from the foundation models. The instructions here are
    templated, so a regular expression does the same job offline.
    """
    m = _OBJ_RE.search(instr)
    ctx = {"object": f"{m.group(1)} {m.group(2)}" if m else None,
           "destination": "bowl" if "bowl" in instr else None}
    return ctx


def fill(query: str, ctx: dict) -> str | None:
    """Replace {slot}s in `query`; None if any slot is empty for this context."""
    out = query
    for k in SLOTS:
        if "{" + k + "}" in out:
            if not ctx.get(k):
                return None
            out = out.replace("{" + k + "}", ctx[k])
    return out


# ------------------------------------------------------------------ validation
def validate(design: dict) -> dict:
    """Check that a design is executable. Raises ValueError with a readable reason."""
    mods = design.get("modules")
    if not isinstance(mods, list) or not mods:
        raise ValueError("design must have a non-empty 'modules' list")
    seen = []
    n_action = 0
    for m in mods:
        for key in ("name", "inputs", "attend", "output"):
            if key not in m:
                raise ValueError(f"module {m.get('name')} is missing '{key}'")
        name = m["name"]
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", name) or name in seen:
            raise ValueError(f"bad or duplicate module name {name!r}")
        for u in m["inputs"]:
            if u not in seen:
                raise ValueError(f"{name}: input {u!r} must be an earlier module")
        if not m["attend"]:
            raise ValueError(f"{name}: 'attend' is empty")
        for a in m["attend"]:
            kind, _, arg = a.partition(":")
            if kind == "module":
                if arg not in seen:
                    raise ValueError(f"{name}: attends to unknown/later module {arg!r}")
            elif kind == "language":
                if arg.strip("{}") not in SLOTS:
                    raise ValueError(f"{name}: language target must be a slot, got {arg!r}")
            elif kind == "image":
                if not arg:
                    raise ValueError(f"{name}: empty image query")
            elif a != "proprio":
                raise ValueError(f"{name}: unknown attend target {a!r}")
        out = m["output"]
        if out == "action":
            n_action += 1
        elif out is not None:
            kind, _, arg = out.partition(":")
            if kind == "offset":
                if "->" not in arg:
                    raise ValueError(f"{name}: offset output must look like 'offset:a->b'")
            elif kind != "xy":
                raise ValueError(f"{name}: unknown output {out!r}")
        seen.append(name)
    if n_action != 1 or mods[-1]["output"] != "action":
        raise ValueError("exactly one module, the last one, must output 'action'")
    return design


# ------------------------------------------------------------------ backends
PROMPT = """You design the module hierarchy of a modular-attention imitation-learning policy
for a 2-D tabletop robot. The policy reads image patches, the instruction words and one
robot-state token (gripper x, y, closed). Each module owns one query token that attends to
those tokens and to earlier modules' output tokens. We supervise each module's attention,
and optionally its output, with labels from a vision-language model, so every target must be
something a VLM can ground or the instruction contains.

Tasks the policy must solve:
{tasks}

Write the design as JSON with this exact form, and output only the JSON:
{{"modules": [{{"name": "UPPER_CASE", "description": "...", "inputs": ["EARLIER_MODULE", ...],
  "attend": [...], "output": ...}}, ...]}}

attend entries: "image:<query>" (patches a VLM grounds for <query>), "language:{{object}}" or
"language:{{destination}}" (instruction words that fill that slot), "module:<NAME>" (an
earlier module), "proprio" (the robot-state token).
output: "xy:<query>" (centre of the VLM box), "offset:<from query>-><to query>",
"action" (exactly one module, the last one), or null.
Queries can use the slots {{object}} and {{destination}}; the robot is "robot gripper".
Order modules so inputs and module attends always refer to earlier modules. Keep it small
(at most 8 modules)."""


def _claude_design(tasks: list[str], model: str = "claude-opus-5-5") -> dict:
    import anthropic

    client = anthropic.Anthropic()
    task_lines = "\n".join(f"- {t}" for t in tasks)
    resp = client.beta.messages.create(
        model=model,
        max_tokens=16000,
        output_config={"effort": "medium"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[{"role": "user", "content": PROMPT.format(tasks=task_lines)}],
    )
    if resp.stop_reason == "refusal":
        raise RuntimeError("the model declined to produce a design")
    text = "".join(b.text for b in resp.content if b.type == "text").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    return json.loads(text)


def design_modules(backend: str = "offline", tasks: list[str] | None = None) -> dict:
    tasks = tasks or [TEMPLATES[k].format(obj="<color> <shape>") for k in TEMPLATES]
    if backend == "offline":
        return validate(json.loads(json.dumps(OFFLINE_DESIGN)))
    if backend == "claude":
        return validate(_claude_design(tasks))
    raise ValueError(f"unknown backend {backend!r}")


def describe(design: dict) -> str:
    lines = []
    for m in design["modules"]:
        ins = ", ".join(m["inputs"]) or "-"
        lines.append(f"  {m['name']:<12} inputs[{ins}]  attend{m['attend']}  -> {m['output']}")
    return "\n".join(lines)
