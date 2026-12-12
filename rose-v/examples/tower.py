"""A ball knocks over a box wall. Run: python -m examples.tower"""
from engine.render import render_rigid
from engine.rigid import RigidWorld

world = RigidWorld()
world.box((0, -0.5, 0), (5, 0.5, 5), mass=0, color=(70, 75, 85))
for row in range(6):
    for col in range(5):
        world.box((-1.2 + col * 0.6 + 0.15 * (row % 2), 0.2 + row * 0.4, 0), (0.29, 0.2, 0.25),
                  color=(220, 110 + row * 20, 60))
world.sphere((-3.5, 1.0, 2.0), 0.35, mass=20, velocity=(8, 2.5, -5), color=(90, 170, 255))
for _ in range(55):
    world.step()
render_rigid(world, "tower.png")
