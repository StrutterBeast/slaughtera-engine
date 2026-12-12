"""Tiny software renderer: depth-sorted shaded discs to a PNG."""
import struct
import zlib

import numpy as np

EYE = np.array([0.0, 4.0, 8.5])
TARGET = np.array([0.0, 1.0, 0.0])


def render(world, path, width=960, height=640):
    forward = (TARGET - EYE) / np.linalg.norm(TARGET - EYE)
    right = np.cross(forward, [0, 1, 0])
    right /= np.linalg.norm(right)
    basis = np.array([right, np.cross(right, forward), forward])
    focal = width * 0.9
    items = [(p, r, c) for p, r, c in zip(world.pos, world.radius, world.color)]
    items += [(np.array(o[:3]), o[3], (120, 120, 130)) for o in world.obstacles]
    items += [(p, 0.02, e.color) for e in world.emitters for p in e.alive()]
    img = np.full((height, width, 3), 22, np.uint8)
    projected = sorted(((basis @ (p - EYE), r, c) for p, r, c in items), key=lambda t: -t[0][2])
    for (x, y, z), r, color in projected:
        if z < 0.1:
            continue
        cx, cy, pr = width / 2 + focal * x / z, height / 2 - focal * y / z, max(focal * r / z, 1)
        x0, x1 = max(int(cx - pr), 0), min(int(cx + pr) + 1, width)
        y0, y1 = max(int(cy - pr), 0), min(int(cy + pr) + 1, height)
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        nx, ny = (xx - cx) / pr, (yy - cy) / pr
        d2 = nx * nx + ny * ny
        light = 0.3 + 0.7 * np.clip(-0.4 * nx - 0.6 * ny + 0.7 * np.sqrt(np.clip(1 - d2, 0, 1)), 0, 1)
        mask = d2 <= 1
        img[y0:y1, x0:x1][mask] = (light[mask, None] * color).astype(np.uint8)

    save_png(img, path)


def save_png(img, path):
    height, width = img.shape[:2]

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    raw = b"".join(b"\0" + row.tobytes() for row in img)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def render_rigid(world, path, width=960, height=640):
    """Flat-shaded boxes and discs, painted far to near. Static slabs go first."""
    forward = (TARGET - EYE) / np.linalg.norm(TARGET - EYE)
    right = np.cross(forward, [0, 1, 0])
    right /= np.linalg.norm(right)
    basis = np.array([right, np.cross(right, forward), forward])
    img = np.full((height, width, 3), 22, np.uint8)
    yy, xx = np.mgrid[0:height, 0:width]

    def project(p):
        x, y, z = basis @ (p - EYE)
        return np.array([width / 2 + width * 0.9 * x / z, height / 2 - width * 0.9 * y / z]), z

    shapes = []
    for row, color in zip(world.state, world.colors):
        p, (w, x, y, z), h = row[0:3], row[3:7], row[13:16]
        if row[22] == 0:
            c, depth = project(p)
            shapes.append((depth, color, c, width * 0.9 * h[0] / depth))
            continue
        R = np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                      [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                      [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
        for axis in range(3):
            for sign in (-1, 1):
                n = R[:, axis] * sign
                centre = p + n * h[axis]
                if n @ (EYE - centre) <= 0:
                    continue
                u, v = (R[:, k] * h[k] for k in range(3) if k != axis)
                corners = [project(centre + a * u + b * v)[0] for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
                shade = 0.45 + 0.55 * max(n @ [0.3, 0.8, 0.5], 0)
                depth = 1e9 if row[16] == 0 else project(centre)[1]
                shapes.append((depth, np.clip(np.multiply(color, shade), 0, 255), corners, None))
    for _, color, geo, radius in sorted(shapes, key=lambda s: -s[0]):
        if radius is None:
            sides = [(b[0]-a[0])*(yy-a[1]) - (b[1]-a[1])*(xx-a[0]) for a, b in zip(geo, geo[1:] + geo[:1])]
            mask = np.all([s >= 0 for s in sides], 0) | np.all([s <= 0 for s in sides], 0)
        else:
            mask = (xx - geo[0]) ** 2 + (yy - geo[1]) ** 2 <= radius ** 2
        img[mask] = color
    save_png(img, path)
