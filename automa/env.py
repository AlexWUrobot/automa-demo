"""A tiny 2-D tabletop for language-conditioned manipulation.

The table is the unit square. It holds three coloured objects (cubes or balls), one grey
bowl and a point-like gripper. The policy sees a small RGB image, a language instruction
and the gripper's proprioception (x, y, closed).

Four task families, all with distractors:
    reach  "touch the red cube"
    pick   "pick up the red cube"            (grasp it)
    place  "put the red cube in the bowl"    (grasp, carry, release inside the bowl)
    push   "push the red cube to the bowl"   (gripper open, push it into the bowl)

A scripted expert gives demonstrations as (dx, dy, grip) actions.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

COLORS = {
    "red": (0.90, 0.15, 0.15),
    "green": (0.15, 0.75, 0.20),
    "blue": (0.15, 0.30, 0.95),
    "yellow": (0.95, 0.85, 0.10),
    "purple": (0.65, 0.20, 0.80),
}
SHAPES = ("cube", "ball")
TASKS = ("reach", "pick", "place", "push")
TEMPLATES = {
    "reach": "touch the {obj}",
    "pick": "pick up the {obj}",
    "place": "put the {obj} in the bowl",
    "push": "push the {obj} to the bowl",
}

IMG = 48             # image side in pixels
MAX_STEP = 0.05      # max gripper motion per step
GRASP_R = 0.045      # gripper-object distance needed to grasp / touch
PUSH_R = 0.06        # contact distance when pushing
BOWL_R = 0.08        # an object is "in the bowl" within this distance
OBJ_HALF = 0.035     # half size of an object in table units
GRIPPER_COLOR = (0.05, 0.05, 0.05)
BOWL_COLOR = (0.55, 0.55, 0.55)
TABLE_COLOR = (0.93, 0.90, 0.82)


@dataclass
class Obj:
    color: str
    shape: str
    pos: np.ndarray

    @property
    def name(self) -> str:
        return f"{self.color} {self.shape}"


@dataclass
class State:
    task: str
    instruction: str
    target: int                 # index of the referred object
    objects: list
    bowl: np.ndarray
    ee: np.ndarray
    closed: bool = False
    held: int | None = None
    t: int = 0
    info: dict = field(default_factory=dict)


class TableTop:
    def __init__(self, seed: int | None = None, max_steps: int = 60):
        self.rng = np.random.default_rng(seed)
        self.max_steps = max_steps
        self.s: State | None = None

    # ------------------------------------------------------------------ reset
    def _free_pos(self, taken, margin=0.16, lo=0.12, hi=0.88):
        for _ in range(500):
            p = self.rng.uniform(lo, hi, size=2)
            if all(np.linalg.norm(p - q) > margin for q in taken):
                return p
        raise RuntimeError("could not place objects")

    def reset(self, task: str | None = None) -> State:
        task = task or self.rng.choice(TASKS)
        colors = self.rng.choice(list(COLORS), size=3, replace=False)
        taken = []
        bowl = self._free_pos(taken, margin=0.0)
        taken.append(bowl)
        objects = []
        for c in colors:
            p = self._free_pos(taken, margin=0.18)
            taken.append(p)
            objects.append(Obj(str(c), str(self.rng.choice(SHAPES)), p))
        target = int(self.rng.integers(3))
        ee = self._free_pos(taken, margin=0.12)
        instr = TEMPLATES[task].format(obj=objects[target].name)
        self.s = State(task=str(task), instruction=instr, target=target,
                       objects=objects, bowl=bowl, ee=ee)
        return self.s

    # ------------------------------------------------------------------ step
    def step(self, action) -> tuple[State, bool]:
        s = self.s
        d = np.clip(np.asarray(action[:2], dtype=float), -MAX_STEP, MAX_STEP)
        want_closed = bool(action[2] > 0.5)
        new_ee = np.clip(s.ee + d, 0.02, 0.98)
        motion = new_ee - s.ee

        # grasp / release
        if want_closed and not s.closed:
            dists = [np.linalg.norm(o.pos - s.ee) for o in s.objects]
            k = int(np.argmin(dists))
            s.held = k if dists[k] < GRASP_R else None
        if not want_closed:
            s.held = None
        s.closed = want_closed

        s.ee = new_ee
        if s.held is not None:
            s.objects[s.held].pos = s.ee.copy()
        elif not s.closed:
            # open gripper pushes objects it runs into
            for o in s.objects:
                rel = o.pos - s.ee
                dist = np.linalg.norm(rel)
                if dist < PUSH_R and np.dot(rel, motion) > 0:
                    o.pos = np.clip(s.ee + rel / (dist + 1e-9) * PUSH_R, 0.02, 0.98)
        s.t += 1
        return s, self.success() or s.t >= self.max_steps

    def success(self) -> bool:
        s = self.s
        tgt = s.objects[s.target]
        if s.task == "reach":
            return np.linalg.norm(tgt.pos - s.ee) < GRASP_R
        if s.task == "pick":
            return s.held == s.target
        in_bowl = np.linalg.norm(tgt.pos - s.bowl) < BOWL_R
        if s.task == "place":
            return in_bowl and s.held is None
        if s.task == "push":
            return in_bowl and s.held is None and not s.closed
        raise ValueError(s.task)

    # ------------------------------------------------------------------ render
    def render(self) -> np.ndarray:
        return render(self.s)

    def proprio(self) -> np.ndarray:
        s = self.s
        return np.array([s.ee[0], s.ee[1], float(s.closed)], dtype=np.float32)


def _to_px(p):
    return p * IMG


def render(s: State) -> np.ndarray:
    """RGB float image in [0,1], shape (IMG, IMG, 3). y grows upwards on the table."""
    img = np.ones((IMG, IMG, 3), dtype=np.float32) * np.array(TABLE_COLOR, dtype=np.float32)
    yy, xx = np.mgrid[0:IMG, 0:IMG] + 0.5
    yy = IMG - yy  # image row 0 is the top of the table

    def disk(c, r):
        cx, cy = _to_px(c)
        return (xx - cx) ** 2 + (yy - cy) ** 2 <= (r * IMG) ** 2

    def square(c, h):
        cx, cy = _to_px(c)
        return (np.abs(xx - cx) <= h * IMG) & (np.abs(yy - cy) <= h * IMG)

    ring = disk(s.bowl, BOWL_R) & ~disk(s.bowl, BOWL_R - 0.022)
    img[ring] = BOWL_COLOR
    for o in s.objects:
        m = square(o.pos, OBJ_HALF) if o.shape == "cube" else disk(o.pos, OBJ_HALF * 1.15)
        img[m] = COLORS[o.color]
    # gripper: a dark cross (open) or a dark filled dot (closed)
    cx, cy = _to_px(s.ee)
    if s.closed:
        img[disk(s.ee, 0.022)] = GRIPPER_COLOR
    else:
        arm = 0.035 * IMG
        cross = ((np.abs(xx - cx) <= 0.8) & (np.abs(yy - cy) <= arm)) | \
                ((np.abs(yy - cy) <= 0.8) & (np.abs(xx - cx) <= arm))
        img[cross] = GRIPPER_COLOR
    return img


# ---------------------------------------------------------------------- expert
def expert_action(s: State, rng: np.random.Generator | None = None, noise: float = 0.0):
    """Scripted demonstrator. Returns (dx, dy, grip)."""
    tgt = s.objects[s.target].pos

    def toward(p, speed=MAX_STEP):
        d = p - s.ee
        n = np.linalg.norm(d)
        return d if n <= speed else d / n * speed

    if s.task == "reach":
        d, g = toward(tgt), 0.0
    elif s.task == "pick":
        if np.linalg.norm(tgt - s.ee) < GRASP_R * 0.6:
            d, g = np.zeros(2), 1.0
        else:
            d, g = toward(tgt), 0.0
    elif s.task == "place":
        if s.held != s.target:
            if np.linalg.norm(tgt - s.ee) < GRASP_R * 0.6:
                d, g = np.zeros(2), 1.0
            else:
                d, g = toward(tgt), 0.0
        elif np.linalg.norm(s.bowl - s.ee) < BOWL_R * 0.5:
            d, g = np.zeros(2), 0.0
        else:
            d, g = toward(s.bowl), 1.0
    elif s.task == "push":
        g = 0.0
        to_bowl = s.bowl - tgt
        u = to_bowl / (np.linalg.norm(to_bowl) + 1e-9)
        side = np.array([-u[1], u[0]])
        rel = s.ee - tgt
        along, lateral = float(np.dot(rel, u)), float(np.dot(rel, side))
        if np.linalg.norm(to_bowl) < BOWL_R * 0.5:
            d = np.zeros(2)                                   # done, stay still
        elif along < -0.6 * PUSH_R and abs(lateral) < 0.02:
            # lined up behind the object: push along u, correcting sideways drift
            d = toward(s.ee + u * MAX_STEP - side * lateral)
        elif along > -0.6 * PUSH_R and np.linalg.norm(rel) < PUSH_R + 0.035:
            # beside or in front of the object: step around it without touching it
            sgn = np.sign(lateral) if abs(lateral) > 1e-3 else 1.0
            d = toward(tgt + side * sgn * (PUSH_R + 0.045) - u * (PUSH_R + 0.02))
        else:
            d = toward(tgt - u * (PUSH_R + 0.012))           # go to the pre-push point
    else:
        raise ValueError(s.task)
    if rng is not None and noise > 0:
        d = d + rng.normal(0, noise, size=2)
    return np.array([d[0], d[1], g], dtype=np.float32)
