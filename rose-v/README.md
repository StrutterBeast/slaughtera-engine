# ROSe V (version 0 draft)

A kernel language, binary format (`.rosev`), compiler and compute API.

    pip install numpy pytest
    python -m examples.vortex             # particle kernel on the best driver
    python -m pytest

| Driver | Generates | Loaded by |
|---|---|---|
| nvidia | PTX | libcuda (ships with the NVIDIA driver) |
| amd, intel | OpenCL C | the vendor's OpenCL runtime |
| cpu | nothing (NumPy) | reference for correctness |

Limits: compute only (no rendering yet), float32 only, no loops, one input and
one output buffer, each step waits for the device.

## CPU driver and engine

`native` compiles kernels to C (needs gcc or clang; Linux or macOS).

    python -m examples.demo     # writes demo.png
    python -m pytest -rs

`engine/` has spheres, cloth, rope, obstacles, wind, attractors and particle
emitters. Emitter kernels run on any ROSe V driver; collisions and links are C
on the CPU only, single threaded. No rigid-body rotation yet.

## Rigid bodies

`engine/rigid.py`: spheres and boxes with rotation, friction and bounce
(`python -m examples.tower` writes tower.png). CPU only, single threaded, checks
every pair, and does not yet interact with the cloth, rope or emitters.
