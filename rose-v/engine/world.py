"""Scene API: bodies, cloth, rope, obstacles, force fields, particle emitters."""
import ctypes as C
from pathlib import Path

import numpy as np

import rosev
from rosev.native import build


def spark(src, dst, dt, gravity, drag):
    vx = src[3] - src[3] * drag * dt
    vy = src[4] - (gravity + src[4] * drag) * dt
    vz = src[5] - src[5] * drag * dt
    py = src[1] + vy * dt
    hit = py < 0
    dst[0] = src[0] + vx * dt
    dst[1] = 0 if hit else py
    dst[2] = src[2] + vz * dt
    dst[3] = vx
    dst[4] = vy * -0.4 if hit else vy
    dst[5] = vz
    dst[6] = src[6] + dt
    dst[7] = src[7]


SPARK = rosev.compile_kernel(spark, stride=8)


class Emitter:
    def __init__(self, driver, position, count=2000, speed=4.0, spread=0.8, life=2.0,
                 color=(255, 170, 40), seed=0):
        self.position, self.speed, self.spread, self.life = position, speed, spread, life
        self.color, self.rng = color, np.random.default_rng(seed)
        data = np.zeros((count, 8), np.float32)
        data[:, 6] = self.rng.uniform(-life, 0, count)  # negative age: not born yet
        data[:, 7] = life
        self.sim = rosev.Simulation(driver, SPARK, data)
        self.data = data

    def step(self, dt):
        self.sim.step(dt=dt, gravity=9.81, drag=0.3)
        d = self.sim.read()
        old = self.data[:, 6]
        spawn = ((old < 0) & (d[:, 6] >= 0)) | (d[:, 6] >= d[:, 7])
        n = int(spawn.sum())
        d[spawn, 0:3] = self.position
        v = self.rng.normal(0, self.spread, (n, 3))
        v[:, 1] += self.speed
        d[spawn, 3:6] = v
        d[spawn, 6] = 0
        self.sim.write(d)
        self.data = d

    def alive(self):
        return self.data[self.data[:, 6] > 0, :3]


class World:
    def __init__(self, half=4.0, gravity=(0, -9.81, 0), wind=(0, 0, 0), drag=0.05,
                 bounce=0.5, friction=0.2, driver="native"):
        self.half, self.drag, self.bounce, self.friction = half, drag, bounce, friction
        self.gravity = np.array(gravity, np.float32)
        self.wind = np.array(wind, np.float32)
        self.pos = np.empty((0, 3), np.float32)
        self.prev = self.pos.copy()
        self.inv_mass = np.empty(0, np.float32)
        self.radius = np.empty(0, np.float32)
        self.color = np.empty((0, 3), np.uint8)
        self.links = np.empty((0, 2), np.int32)
        self.rest = np.empty(0, np.float32)
        self.stiffness = np.empty(0, np.float32)
        self.obstacles, self.fields, self.emitters = [], [], []
        self.driver = rosev.open_driver(driver)
        self._step = build((Path(__file__).parent / "physics.c").read_text()).step
        P, I, F = C.c_void_p, C.c_int, C.c_float
        self._step.argtypes = [I, P, P, P, P, I, P, P, P, I, P, I, P, P, P, F, F, F, F, F, I]

    def add(self, position, radius=0.1, mass=1.0, velocity=(0, 0, 0), color=(80, 160, 255),
            dt=1 / 480):
        """Add one sphere; mass=0 pins it. Returns its index."""
        if radius <= 0 or mass < 0 or not np.isfinite([*position, *velocity]).all():
            raise ValueError("need finite position/velocity, radius > 0, mass >= 0")
        p = np.array(position, np.float32)
        self.pos = np.vstack([self.pos, p])
        self.prev = np.vstack([self.prev, p - np.float32(velocity) * np.float32(dt)])
        self.inv_mass = np.append(self.inv_mass, np.float32(1 / mass if mass else 0))
        self.radius = np.append(self.radius, np.float32(radius))
        self.color = np.vstack([self.color, np.uint8(color)])
        return len(self.pos) - 1

    def link(self, i, j, stiffness=1.0):
        if not (0 <= i < len(self.pos) and 0 <= j < len(self.pos) and i != j):
            raise IndexError("bad particle index")
        self.links = np.vstack([self.links, np.int32([i, j])])
        self.rest = np.append(self.rest, np.float32(np.linalg.norm(self.pos[i] - self.pos[j])))
        self.stiffness = np.append(self.stiffness, np.float32(stiffness))

    def rope(self, start, end, segments=20, color=(230, 230, 230)):
        bead = min(0.04, 0.45 * np.linalg.norm(np.subtract(end, start)) / segments)
        ids = [self.add(p, bead, 0 if k == 0 else 0.2, color=color)
               for k, p in enumerate(np.linspace(start, end, segments + 1))]
        for a, b in zip(ids, ids[1:]):
            self.link(a, b)
        return ids

    def cloth(self, origin, width=20, height=20, spacing=0.12, pinned=(), color=(220, 60, 90)):
        ids = np.array([[self.add((origin[0] + x * spacing, origin[1], origin[2] + z * spacing),
                                  spacing * 0.45, 0 if (x, z) in pinned else 0.1, color=color)
                         for x in range(width)] for z in range(height)])
        for z in range(height):
            for x in range(width):
                for dx, dz, k in ((1, 0, 1.0), (0, 1, 1.0), (1, 1, 0.5), (-1, 1, 0.5)):
                    if 0 <= x + dx < width and z + dz < height:
                        self.link(ids[z, x], ids[z + dz, x + dx], k)
        return ids

    def obstacle(self, center, radius):
        self.obstacles.append((*center, radius))

    def attractor(self, center, strength):
        """Positive pulls, negative pushes."""
        self.fields.append((*center, strength))

    def emitter(self, position, **kw):
        self.emitters.append(Emitter(self.driver, position, **kw))
        return self.emitters[-1]

    def step(self, frame=1 / 60, substeps=8, iterations=2):
        dt = frame / substeps
        ptr = lambda a: a.ctypes.data
        obs = np.array(self.obstacles, np.float32).reshape(-1, 4)
        fields = np.array(self.fields, np.float32).reshape(-1, 4)
        for _ in range(substeps):
            if self._step(len(self.pos), ptr(self.pos), ptr(self.prev), ptr(self.inv_mass),
                          ptr(self.radius), len(self.links), ptr(self.links), ptr(self.rest),
                          ptr(self.stiffness), len(obs), ptr(obs), len(fields), ptr(fields),
                          ptr(self.gravity), ptr(self.wind), self.drag, self.half,
                          self.bounce, self.friction, dt, iterations):
                raise MemoryError("physics step")
        for e in self.emitters:
            e.step(frame)
