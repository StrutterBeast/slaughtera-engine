import numpy as np

from engine.world import World


def test_head_on_collision_conserves_momentum():
    w = World(gravity=(0, 0, 0), drag=0)
    w.add((-0.5, 2, 0), velocity=(2, 0, 0))
    w.add((0.5, 2, 0), velocity=(-1, 0, 0))
    for _ in range(60):
        w.step()
    v = (w.pos - w.prev) * 480
    np.testing.assert_allclose(v[:, 0].sum(), 1.0, atol=0.02)
    assert np.linalg.norm(w.pos[0] - w.pos[1]) >= 0.199


def test_pile_stays_inside_box():
    w = World(half=1.0)
    for p in np.random.default_rng(0).uniform((-0.9, 0.2, -0.9), (0.9, 3, 0.9), (150, 3)):
        w.add(p)
    for _ in range(180):
        w.step()
    assert np.isfinite(w.pos).all()
    assert (w.pos[:, 1] >= 0.099).all() and (np.abs(w.pos[:, [0, 2]]) <= 0.901).all()


def test_rope_holds_its_length():
    w = World()
    ids = w.rope((0, 3, 0), (1, 3, 0), segments=30)
    for _ in range(120):
        w.step()
    lengths = np.linalg.norm(np.diff(w.pos[ids], axis=0), axis=1)
    np.testing.assert_allclose(lengths, 1 / 30, rtol=0.08)
    np.testing.assert_array_equal(w.pos[ids[0]], np.float32((0, 3, 0)))


def test_emitter_spawns_particles():
    w = World()
    e = w.emitter((0, 0.1, 0), count=200)
    for _ in range(90):
        w.step()
    assert len(e.alive()) > 100 and (e.alive()[:, 1] >= 0).all()
