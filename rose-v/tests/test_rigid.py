import numpy as np

from engine.rigid import RigidWorld


def floor(**kw):
    w = RigidWorld()
    w.box((0, -0.5, 0), (20, 0.5, 20), mass=0, **kw)
    return w


def run(w, frames):
    for _ in range(frames):
        w.step()
    return w.state


def test_tilted_box_settles_flat():
    w = floor()
    w.box((0, 1.5, 0), axis=(1, 0, 1), angle=0.7)
    s = run(w, 300)
    assert abs(s[1, 1] - 0.25) < 0.02 and np.linalg.norm(s[1, 7:13]) < 0.05


def test_stack_stays_up():
    w = floor()
    for i in range(6):
        w.box((0, 0.25 + 0.5 * i, 0))
    s = run(w, 300)
    np.testing.assert_allclose(s[1:, 1], 0.25 + 0.5 * np.arange(6), atol=0.05)
    assert np.abs(s[1:, [0, 2]]).max() < 0.05


def test_friction_stops_a_sliding_box():
    w = floor()
    w.box((0, 0.25, 0), velocity=(3, 0, 0))
    s = run(w, 180)
    assert abs(s[1, 7]) < 0.02 and 0.4 < s[1, 0] < 1.2  # v^2 / (2 mu g) = 0.76


def test_sliding_sphere_starts_rolling():
    w = floor()
    w.sphere((0, 0.25, 0), velocity=(3, 0, 0))
    s = run(w, 60)
    np.testing.assert_allclose(s[1, 12], -s[1, 7] / 0.25, rtol=0.05)


def test_collisions_conserve_momentum():
    w = RigidWorld(gravity=(0, 0, 0))
    w.box((-1, 0, 0), velocity=(2, 0, 0), axis=(1, 1, 0), angle=0.8)
    w.box((1, 0.1, 0), velocity=(-1, 0, 0), axis=(0, 1, 1), angle=0.6)
    s = run(w, 90)
    np.testing.assert_allclose(s[:, 7:10].sum(0), (1, 0, 0), atol=1e-9)
    assert s[0, 7] < 1.9  # they did hit
