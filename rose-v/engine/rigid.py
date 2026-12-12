"""Rigid-body world. mass=0 makes a body static (floors, walls, ramps)."""
import ctypes as C
from pathlib import Path

import numpy as np

from rosev.native import build

# column layout matches `Body` in rigid.c
POS, QUAT, VEL, SPIN, HALF = slice(0, 3), slice(3, 7), slice(7, 10), slice(10, 13), slice(13, 16)


class RigidWorld:
    def __init__(self, gravity=(0, -9.81, 0)):
        self.gravity = np.array(gravity, np.float64)
        self.state = np.empty((0, 23))
        self.colors = []
        self._step = build((Path(__file__).parent / "rigid.c").read_text()).rigid_step
        self._step.argtypes = [C.c_int, C.c_void_p, C.c_void_p, C.c_double, C.c_int]

    def _add(self, shape, position, half, mass, inertia, velocity, axis, angle,
             color, restitution, friction):
        if mass < 0 or min(half) <= 0 or not np.isfinite([*position, *velocity, *axis, angle]).all():
            raise ValueError("need finite values, positive size and mass >= 0")
        row = np.zeros(23)
        unit = np.array(axis, float) / np.linalg.norm(axis)
        row[POS], row[VEL], row[HALF] = position, velocity, half
        row[QUAT] = [np.cos(angle / 2), *(unit * np.sin(angle / 2))]
        if mass:
            row[16], row[17:20] = 1 / mass, 1 / (mass * np.array(inertia))
        row[20:23] = restitution, friction, shape
        self.state = np.vstack([self.state, row])
        self.colors.append(color)
        return len(self.state) - 1

    def sphere(self, position, radius=0.25, mass=1.0, velocity=(0, 0, 0), axis=(0, 1, 0), angle=0,
               color=(80, 160, 255), restitution=0.3, friction=0.5):
        return self._add(0, position, (radius,) * 3, mass, (0.4 * radius ** 2,) * 3,
                         velocity, axis, angle, color, restitution, friction)

    def box(self, position, half=(0.25, 0.25, 0.25), mass=1.0, velocity=(0, 0, 0), axis=(0, 1, 0),
            angle=0, color=(220, 150, 60), restitution=0.1, friction=0.6):
        x, y, z = (h * h / 3 for h in half)
        return self._add(1, position, half, mass, (y + z, x + z, x + y),
                         velocity, axis, angle, color, restitution, friction)

    def step(self, frame=1 / 60, substeps=4, iterations=12):
        for _ in range(substeps):
            if self._step(len(self.state), self.state.ctypes.data, self.gravity.ctypes.data,
                          frame / substeps, iterations):
                raise MemoryError("rigid step")
