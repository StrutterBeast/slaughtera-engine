import numpy as np
import pytest

import rosev
from examples.vortex import PROGRAM

DATA = np.random.default_rng(1).random((1001, 8), np.float32)


def run(name):
    try:
        driver = rosev.open_driver(name)
    except (OSError, RuntimeError) as e:
        pytest.skip(str(e))
    sim = rosev.Simulation(driver, rosev.unpack(rosev.pack(PROGRAM)), DATA)
    sim.step(100, dt=0.016, gravity=9.81)
    out = sim.read()
    driver.close()
    return out


@pytest.mark.parametrize("name", ["nvidia", "amd", "intel", "opencl", "native"])
def test_matches_cpu(name):
    np.testing.assert_allclose(run(name), run("cpu"), rtol=1e-5, atol=1e-5)


def test_physics():
    out = run("cpu")
    assert (out[:, 1] >= 0).all()
    np.testing.assert_array_equal(out[:, 6:], DATA[:, 6:])


def test_corruption_rejected():
    blob = bytearray(rosev.pack(PROGRAM))
    blob[-5] ^= 1
    with pytest.raises(ValueError):
        rosev.unpack(bytes(blob))


def test_injection_rejected():
    with pytest.raises(ValueError):
        rosev.pack(dict(PROGRAM, name="x(){} //"))


def test_loops_rejected():
    def bad(src, dst):
        for i in range(3):
            dst[0] = i
    with pytest.raises(rosev.CompileError):
        rosev.compile_kernel(bad, stride=8)
