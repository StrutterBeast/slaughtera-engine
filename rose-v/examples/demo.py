"""Run: python -m examples.demo"""
import time

import numpy as np

from engine.render import render
from engine.world import World

world = World(wind=(0.15, 0, 0), drag=0.3)
rng = np.random.default_rng(0)
world.obstacle((-1.4, 0.8, 0), 0.8)
world.cloth((-2.54, 1.9, -1.14))
for k in range(200):  # spawn on a lattice so that nothing starts overlapping
    x, y, z = k % 5, k // 25, k // 5 % 5
    jitter = rng.uniform(-0.01, 0.01, 3)
    world.add(np.array((0.7 + x * 0.32, 0.3 + y * 0.32, -1 + z * 0.32)) + jitter,
              radius=0.14, color=rng.integers(70, 255, 3))
world.rope((-0.2, 3.2, 1), (1.2, 3.2, 1))
world.emitter((0, 0.05, 1.8), count=1500, speed=4.5, spread=0.5)

start = time.perf_counter()
for _ in range(150):
    world.step()
ms = (time.perf_counter() - start) / 150 * 1000
print(f"{len(world.pos)} bodies, {len(world.links)} links, {ms:.1f} ms per frame")
render(world, "demo.png")
