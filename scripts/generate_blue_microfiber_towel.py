"""Generate the calibrated blue microfiber towel GLB with PBR textures."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
import trimesh

from src.simulation_config.asset_catalog import ASSETS_ROOT

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ASSETS_ROOT / "blue_microfiber_towel.glb"

# Episode-balanced median of visible hem extents on the registered tabletop,
# rounded to 5 mm. The two fully spread episodes were 00 and 02.
WIDTH_M = 0.275
LENGTH_M = 0.595
GRID_SPACING_M = 0.0075
NX = round(WIDTH_M / GRID_SPACING_M) + 1
NY = round(LENGTH_M / GRID_SPACING_M) + 1
BASE_SRGB = (62.0, 81.0, 155.0)


def _value_noise_2d(h, w, gh, gw, rng):
    """Smooth bilinearly upsampled 2D value noise in [0, 1]."""
    grid = rng.random((gh, gw), dtype=np.float32)
    img = Image.fromarray((grid * 255.0).astype(np.uint8), mode="L")
    up = img.resize((w, h), resample=Image.Resampling.BICUBIC)
    return np.asarray(up, dtype=np.float32) / 255.0


def build_microfiber_textures(
    base_srgb=BASE_SRGB,
    border_scale=0.64,
    tex_w=1024,
    tex_h=512,
    seed=42,
):
    """Create procedural coral-fleece / short-pile microfiber albedo and normal maps.

    Visual short-pile appearance lives purely in PBR maps (albedo mottling +
    tangent-space micro-bump normal + matte roughness) so the simulation shell
    stays a clean, fast 2D triangular mesh with zero hair-geometry overhead.
    """
    rng = np.random.default_rng(seed)

    # Multi-scale velvety short-pile microfiber nap variation (subtle directional brush + fine pile)
    n_broad = _value_noise_2d(tex_h, tex_w, 8, 16, rng)
    n_med = _value_noise_2d(tex_h, tex_w, 24, 48, rng)
    n_fine = _value_noise_2d(tex_h, tex_w, 112, 224, rng)
    n_pile = rng.normal(0.0, 1.0, (tex_h, tex_w)).astype(np.float32)
    pile_img = Image.fromarray(np.clip(n_pile * 45 + 128, 0, 255).astype(np.uint8), mode="L")
    n_pile = (
        np.asarray(
            pile_img.resize((tex_w // 2, tex_h // 2), Image.Resampling.BILINEAR).resize(
                (tex_w, tex_h), Image.Resampling.BICUBIC
            ),
            dtype=np.float32,
        )
        / 255.0
        - 0.5
    )

    # Gentle velvety shading without blotchy artifacts; draping adds macro fold contrast
    nap = (n_broad - 0.5) * 0.08 + (n_med - 0.5) * 0.08 + (n_fine - 0.5) * 0.09 + n_pile * 0.08
    shade = np.clip(1.0 + nap, 0.80, 1.20)

    # Physical coordinates on texture: U along the length, V across the width.
    # Overlock stitched border (~5 mm wide) around all four edges
    u_m = np.linspace(0.0, LENGTH_M, tex_w, dtype=np.float32)[None, :]
    v_m = np.linspace(0.0, WIDTH_M, tex_h, dtype=np.float32)[:, None]
    dist_edge = np.minimum(
        np.minimum(u_m, LENGTH_M - u_m),
        np.minimum(v_m, WIDTH_M - v_m),
    )
    border_width = 0.0050  # 5.0 mm overlock hem
    border_mask = np.clip((border_width - dist_edge) / 0.0024, 0.0, 1.0)
    # Subtle overlock thread periodicity (~2.5 mm stitch pitch along perimeter)
    stitch_u = 0.5 + 0.5 * np.sin(2.0 * np.pi * u_m / 0.0025)
    stitch_v = 0.5 + 0.5 * np.sin(2.0 * np.pi * v_m / 0.0025)
    along_u = (np.minimum(v_m, WIDTH_M - v_m) <= np.minimum(u_m, LENGTH_M - u_m)).astype(np.float32)
    stitch = along_u * stitch_u + (1.0 - along_u) * stitch_v
    border_factor = 1.0 - border_mask * (1.0 - border_scale + 0.06 * (stitch - 0.5))

    base = np.asarray(base_srgb, dtype=np.float32).reshape(1, 1, 3)
    rgb = np.clip(base * shade[:, :, None] * border_factor[:, :, None], 0.0, 255.0).astype(np.uint8)
    albedo_img = Image.fromarray(rgb, mode="RGB")

    # Tangent-space normal map for soft fine microfiber pile + slight hem bead
    height = (
        0.22 * n_med
        + 0.48 * n_fine
        + 0.40 * (n_pile + 0.5)
        + 0.25 * border_mask * (0.7 + 0.3 * stitch)
    ).astype(np.float32)
    gy, gx = np.gradient(height)
    strength = 1.6
    nx = -gx * strength
    ny = -gy * strength
    nz = np.ones_like(nx)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    normal_rgb = np.stack(
        [
            (nx / norm * 0.5 + 0.5) * 255.0,
            (ny / norm * 0.5 + 0.5) * 255.0,
            (nz / norm * 0.5 + 0.5) * 255.0,
        ],
        axis=-1,
    )
    normal_img = Image.fromarray(np.clip(normal_rgb, 0, 255).astype(np.uint8), mode="RGB")
    return albedo_img, normal_img


def generate_glb(path: Path, base_srgb=BASE_SRGB, roughness=0.94):
    """Generate a metric Y-up sheet with the width along local X."""
    xs = np.linspace(-WIDTH_M / 2.0, WIDTH_M / 2.0, NX)
    ys = np.linspace(-LENGTH_M / 2.0, LENGTH_M / 2.0, NY)
    u, v = np.meshgrid(xs, ys)  # shape (NY, NX)

    # Map texture U along LENGTH_M (v) and texture V along WIDTH_M (u)
    uv = np.column_stack((v.ravel() / LENGTH_M + 0.5, u.ravel() / WIDTH_M + 0.5))

    # glTF is Y-up; source_transform rotates +90 deg about X into Z-up: (x, y, z) -> (x, -z, y)
    points = np.column_stack((u.ravel(), np.zeros(u.size), -v.ravel()))

    ids = np.arange(u.size, dtype=np.int32).reshape(u.shape)
    a, b, c, d = ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]
    even = (np.indices(a.shape).sum(axis=0) % 2) == 0
    faces = np.concatenate(
        [
            np.stack([x[mask] for x in tri], axis=1)
            for mask, tri in [
                (even, (a, b, c)),
                (even, (a, c, d)),
                (~even, (a, b, d)),
                (~even, (b, c, d)),
            ]
        ]
    )

    albedo_img, normal_img = build_microfiber_textures(base_srgb=base_srgb)
    material = trimesh.visual.material.PBRMaterial(
        name="BlueMicrofiber",
        baseColorFactor=[1.0, 1.0, 1.0, 1.0],
        baseColorTexture=albedo_img,
        normalTexture=normal_img,
        roughnessFactor=roughness,
        metallicFactor=0.0,
        doubleSided=True,
    )
    mesh = trimesh.Trimesh(
        vertices=points,
        faces=faces,
        process=False,
        visual=trimesh.visual.TextureVisuals(uv=uv, material=material),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(path), file_type="glb")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(
        path=str(path),
        sha256=digest,
        vertices=len(points),
        faces=len(faces),
        width_m=WIDTH_M,
        length_m=LENGTH_M,
        area_m2=WIDTH_M * LENGTH_M,
        base_srgb=list(base_srgb),
        roughness=roughness,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--base-srgb", type=float, nargs=3, default=BASE_SRGB)
    p.add_argument("--roughness", type=float, default=0.94)
    args = p.parse_args()
    info = generate_glb(args.output, tuple(args.base_srgb), args.roughness)
    print(info)


if __name__ == "__main__":
    main()
