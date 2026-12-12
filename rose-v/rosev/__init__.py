"""ROSe V public API."""
import numpy as np

from .compiler import CompileError, compile_kernel
from .drivers import DRIVERS
from .format import pack, unpack, validate

__all__ = ["CompileError", "compile_kernel", "pack", "unpack", "open_driver", "Simulation"]


def open_driver(name="auto"):
    """'nvidia', 'amd', 'intel', 'opencl', 'native', 'cpu', or 'auto'."""
    if name != "auto":
        return DRIVERS[name]()
    for candidate in ("nvidia", "amd", "intel", "native"):
        try:
            return DRIVERS[candidate]()
        except (OSError, RuntimeError):
            pass
    return DRIVERS["cpu"]()


class Simulation:
    """Ping-pong state living on the device. Fields a kernel never writes keep
    their initial value because both buffers start with the same data."""

    def __init__(self, driver, program, data):
        validate(program)
        data = np.ascontiguousarray(data, np.float32)
        if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] != program["stride"]:
            raise ValueError(f"data must have shape (count, {program['stride']})")
        self.driver, self.program, self.shape = driver, program, data.shape
        self.kernel = driver.load(program)
        self.src, self.dst = driver.alloc(data.nbytes), driver.alloc(data.nbytes)
        driver.write(self.src, data)
        driver.write(self.dst, data)

    def step(self, steps=1, **params):
        if set(params) != set(self.program["params"]):
            raise TypeError(f"kernel parameters are {self.program['params']}")
        values = [float(params[n]) for n in self.program["params"]]
        for _ in range(steps):
            self.driver.launch(self.kernel, self.src, self.dst, values, self.shape[0])
            self.src, self.dst = self.dst, self.src

    def write(self, data):
        data = np.ascontiguousarray(data, np.float32)
        if data.shape != self.shape:
            raise ValueError(f"data must have shape {self.shape}")
        self.driver.write(self.src, data)

    def read(self):
        out = np.empty(self.shape, np.float32)
        self.driver.read(self.src, out)
        return out
