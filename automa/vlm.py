"""Step 2 of AutoMA: a vision-language model labels what each module should look at.

`MockVLM` acts as an open-vocabulary detector ("find the red cube in this image"). It reads the
simulator's ground truth and returns a bounding box. Real detectors make mistakes, so
it adds the error types a real model makes:

    jitter    the box centre is off by N(0, jitter) in table units
    miss      no box at all (that supervision term is skipped for the frame)
    confuse   the box lands on a different object of the same shape

To use a real model, replace `MockVLM.detect` with a call that takes the rendered image
and the query and returns a box. Nothing else in the pipeline reads the simulator state.
"""
from __future__ import annotations

import numpy as np

from .env import BOWL_R, OBJ_HALF, State

GRID = 8  # patches per side; the 48 px image is cut into 8 x 8 patches of 6 px


class MockVLM:
    def __init__(self, jitter=0.012, miss=0.05, confuse=0.03, seed=0):
        self.jitter, self.miss, self.confuse = jitter, miss, confuse
        self.rng = np.random.default_rng(seed)

    def _gt(self, s: State, query: str):
        q = query.lower()
        if q == "robot gripper":
            return s.ee.copy(), 0.03
        if q == "bowl":
            return s.bowl.copy(), BOWL_R
        for i, o in enumerate(s.objects):
            if o.name == q:
                if self.rng.random() < self.confuse:
                    others = [p for j, p in enumerate(s.objects) if j != i and p.shape == o.shape]
                    if others:
                        return others[0].pos.copy(), OBJ_HALF
                return o.pos.copy(), OBJ_HALF
        return None

    def detect(self, s: State, query: str):
        """Return (x0, y0, x1, y1) in table units, or None."""
        gt = self._gt(s, query)
        if gt is None or self.rng.random() < self.miss:
            return None
        c, half = gt
        c = c + self.rng.normal(0, self.jitter, size=2)
        return np.array([c[0] - half, c[1] - half, c[0] + half, c[1] + half])


def box_center(box):
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2], dtype=np.float32)


def box_to_patches(box) -> np.ndarray:
    """Binary mask over the GRID*GRID patch tokens (row-major from the image top)."""
    mask = np.zeros((GRID, GRID), dtype=np.float32)
    cell = 1.0 / GRID
    for r in range(GRID):
        y1 = 1.0 - r * cell          # image row 0 is the top of the table
        y0 = y1 - cell
        for c in range(GRID):
            x0, x1 = c * cell, (c + 1) * cell
            if x0 < box[2] and x1 > box[0] and y0 < box[3] and y1 > box[1]:
                mask[r, c] = 1.0
    return mask.reshape(-1)
