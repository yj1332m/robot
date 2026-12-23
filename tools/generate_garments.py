#!/usr/bin/env python3
"""Generate flat 2D garment shell meshes (OBJ with UVs) for MuJoCo flexcomp.

All garments are axis-aligned rectangle unions living in garment-local (u, v)
coordinates in metres, centred at (0, 0), z = 0.  The structured grid is
subdivided so every garment keypoint lands exactly on a mesh vertex (required
by FoldingEnv's keypoint -> vertex mapping).  Faces are CCW (normal +z) and
each vertex has a normalized UV coordinate so MuJoCo can texture the cloth.

Existing tshirt.obj is kept geometry-identical and only gets UV coordinates
added.  Run from the project root:

    python3 tools/generate_garments.py
"""

from __future__ import annotations

import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MESH_DIR = ROOT / "meshes"
STEP = 0.02

# Garments as unions of axis-aligned rectangles (u0, u1, v0, v1), plus the
# 8 keypoints in the same order FoldingEnv uses.
GARMENTS = {
    "long_sleeve": {
        "rects": [
            (-0.10, 0.10, -0.10, 0.10),   # body
            (-0.10, 0.02, 0.10, 0.27),    # left sleeve
            (-0.10, 0.02, -0.27, -0.10),  # right sleeve
        ],
        "keypoints": [
            (-0.10, 0.10), (-0.10, -0.10),
            (0.10, 0.10), (0.10, -0.10),
            (-0.10, 0.27), (0.02, 0.27),
            (-0.10, -0.27), (0.02, -0.27),
        ],
    },
    "sweatshirt": {
        "rects": [
            (-0.10, 0.10, -0.12, 0.12),
            (-0.10, 0.02, 0.12, 0.25),
            (-0.10, 0.02, -0.25, -0.12),
        ],
        "keypoints": [
            (-0.10, 0.12), (-0.10, -0.12),
            (0.10, 0.12), (0.10, -0.12),
            (-0.10, 0.25), (0.02, 0.25),
            (-0.10, -0.25), (0.02, -0.25),
        ],
    },
    "towel": {
        "rects": [
            (-0.10, 0.10, -0.20, 0.20),
        ],
        "keypoints": [
            (-0.10, 0.20), (-0.10, -0.20),
            (0.10, 0.20), (0.10, -0.20),
            (-0.05, 0.20), (0.05, 0.20),
            (-0.05, -0.20), (0.05, -0.20),
        ],
    },
    "pants": {
        "rects": [
            (-0.10, -0.02, -0.18, 0.18),   # waist / hip
            (-0.02, 0.08, 0.025, 0.18),    # left leg
            (-0.02, 0.08, -0.18, -0.025),  # right leg
        ],
        "keypoints": [
            (-0.10, 0.18), (-0.10, -0.18),
            (0.08, 0.18), (0.08, -0.18),
            (0.08, 0.025), (0.08, -0.025),
            (-0.02, 0.025), (-0.02, -0.025),
        ],
    },
    "small_tshirt": {
        "rects": [
            (-0.08, 0.08, -0.08, 0.08),
            (-0.08, 0.00, 0.08, 0.15),
            (-0.08, 0.00, -0.15, -0.08),
        ],
        "keypoints": [
            (-0.08, 0.08), (-0.08, -0.08),
            (0.08, 0.08), (0.08, -0.08),
            (-0.08, 0.15), (0.00, 0.15),
            (-0.08, -0.15), (0.00, -0.15),
        ],
    },
}


def _subdivide(a: float, b: float, step: float) -> list[float]:
    if b <= a:
        return [round(a, 6)]
    n = max(1, int(math.ceil((b - a) / step - 1e-9)))
    return [round(a + (b - a) * k / n, 6) for k in range(n + 1)]


def _axis_breakpoints(rects, keypoints, axis: int, step: float) -> list[float]:
    raw = set()
    for r in rects:
        raw.add(round(r[axis], 6))
        raw.add(round(r[axis + 2], 6))
    for kp in keypoints:
        raw.add(round(kp[axis], 6))
    base = sorted(raw)
    out: list[float] = []
    for a, b in zip(base[:-1], base[1:]):
        part = _subdivide(a, b, step)
        if out:
            part = part[1:]
        out.extend(part)
    return out


def _in_rects(u: float, v: float, rects) -> bool:
    for u0, u1, v0, v1 in rects:
        if u0 < u < u1 and v0 < v < v1:
            return True
    return False


def generate_garment(name: str, spec: dict) -> tuple[int, int, tuple, tuple]:
    rects = spec["rects"]
    keypoints = spec["keypoints"]
    us = _axis_breakpoints(rects, keypoints, 0, STEP)
    vs = _axis_breakpoints(rects, keypoints, 1, STEP)

    # Vertices are grid corners used by at least one inside cell.
    vid: dict[tuple[int, int], int] = {}
    verts: list[tuple[float, float]] = []

    def get_vid(i: int, j: int) -> int:
        key = (i, j)
        if key not in vid:
            vid[key] = len(verts)
            verts.append((us[i], vs[j]))
        return vid[key]

    faces: list[tuple[int, int, int]] = []
    for i in range(len(us) - 1):
        for j in range(len(vs) - 1):
            uc = 0.5 * (us[i] + us[i + 1])
            vc = 0.5 * (vs[j] + vs[j + 1])
            if not _in_rects(uc, vc, rects):
                continue
            a = get_vid(i, j)
            b = get_vid(i + 1, j)
            c = get_vid(i + 1, j + 1)
            d = get_vid(i, j + 1)
            faces.append((a, b, c))
            faces.append((a, c, d))

    u0 = min(p[0] for p in verts)
    u1 = max(p[0] for p in verts)
    v0 = min(p[1] for p in verts)
    v1 = max(p[1] for p in verts)
    uv = [((u - u0) / (u1 - u0), (v - v0) / (v1 - v0)) for u, v in verts]

    obj_path = MESH_DIR / f"{name}.obj"
    with open(obj_path, "w", encoding="utf-8") as f:
        f.write(f"# Flat 2D garment shell mesh for MuJoCo flexcomp ({name})\n")
        f.write(f"# {len(verts)} vertices, {len(faces)} triangles, z=0, metres\n")
        for u, v in verts:
            f.write(f"v {u:.6f} {v:.6f} 0.000000\n")
        for tu, tv in uv:
            f.write(f"vt {tu:.6f} {tv:.6f}\n")
        for a, b, c in faces:
            f.write(f"f {a + 1}/{a + 1} {b + 1}/{b + 1} {c + 1}/{c + 1}\n")
    return len(verts), len(faces), (u0, u1), (v0, v1)


def add_uv_to_existing_tshirt() -> tuple[int, int]:
    """Preserve tshirt.obj geometry/order exactly, add per-vertex UVs."""
    path = MESH_DIR / "tshirt.obj"
    verts: list[tuple[float, float, float]] = []
    faces: list[list[int]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "v":
            verts.append((float(p[1]), float(p[2]), float(p[3])))
        elif p[0] == "f":
            faces.append([int(x.split("/")[0]) for x in p[1:4]])
    u0 = min(v[0] for v in verts)
    u1 = max(v[0] for v in verts)
    v0 = min(v[1] for v in verts)
    v1 = max(v[1] for v in verts)
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Flat T-shirt cloth mesh for MuJoCo flexcomp (2D, z=0, metres)\n")
        f.write("# Body: x [-0.10, 0.10], y [-0.11, 0.11]; sleeves x [-0.10, 0.0], |y| [0.11, 0.19]\n")
        f.write(f"# {len(verts)} vertices, {len(faces)} triangles (with UVs)\n")
        for x, y, z in verts:
            f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for x, y, _z in verts:
            f.write(f"vt {(x - u0) / (u1 - u0):.6f} {(y - v0) / (v1 - v0):.6f}\n")
        for fc in faces:
            f.write("f " + " ".join(f"{i}/{i}" for i in fc) + "\n")
    return len(verts), len(faces)


def main() -> None:
    MESH_DIR.mkdir(exist_ok=True)
    nv, nf = add_uv_to_existing_tshirt()
    print(f"tshirt: {nv} verts, {nf} tris (UVs added)")
    for name, spec in GARMENTS.items():
        nv, nf, ub, vb = generate_garment(name, spec)
        print(f"{name}: {nv} verts, {nf} tris, u {ub}, v {vb}")


if __name__ == "__main__":
    main()
