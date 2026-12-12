"""Particles swirling around the vertical axis. Run: python -m examples.vortex"""
import numpy as np

import rosev


def vortex(src, dst, dt, gravity):
    x = src[0]
    z = src[2]
    vx = src[3] - (x * 2 + z * 3) * dt
    vy = src[4] - gravity * dt
    vz = src[5] - (z * 2 - x * 3) * dt
    py = src[1] + vy * dt
    hit = py < 0
    dst[0] = x + vx * dt
    dst[1] = 0 if hit else py
    dst[2] = z + vz * dt
    dst[3] = vx
    dst[4] = vy * -0.8 if hit else vy
    dst[5] = vz


PROGRAM = rosev.compile_kernel(vortex, stride=8)

if __name__ == "__main__":
    driver = rosev.open_driver()
    sim = rosev.Simulation(driver, PROGRAM, np.random.default_rng(0).random((10000, 8)))
    sim.step(30, dt=0.016, gravity=9.81)
    print(driver.name, "mean height:", sim.read()[:, 1].mean())
    driver.close()
