"""Generate 6 realistic 200x200 grayscale steel surface sample PNGs for NEU-DET classes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from src.preprocess import NEU_CLASSES


def _make_steel_substrate(seed: int, size: int = 200) -> np.ndarray:
    """Create a brushed/rolled steel texture with uneven industrial illumination."""
    rng = np.random.default_rng(seed)
    base_level = 128.0

    # Horizontal rolling mill micro-streaks
    row_noise = rng.normal(0.0, 9.0, size=(size, 1))
    streak_noise = rng.normal(0.0, 5.5, size=(size, size // 4))
    streaks = np.repeat(streak_noise, 4, axis=1)[:, :size]
    fine_grain = rng.normal(0.0, 5.0, size=(size, size))

    # Uneven overhead industrial lighting gradient (demonstrates CLAHE normalization)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    illumination = (
        -22.0 * ((xx - size * 0.35) / size)
        - 18.0 * ((yy - size * 0.40) / size)
        - 12.0 * (((xx - size * 0.45) ** 2 + (yy - size * 0.45) ** 2) / (size**2))
    )

    surface = base_level + row_noise + 0.55 * streaks + fine_grain + illumination
    return np.clip(surface, 15, 240).astype(np.float32)


def _generate_crazing(surface: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    img = Image.fromarray(surface.astype(np.uint8), mode="L")
    overlay = Image.new("L", img.size, 0)
    draw = ImageDraw.Draw(overlay)

    # Branching dendritic micro-cracks
    for _ in range(14):
        x = float(rng.integers(38, 162))
        y = float(rng.integers(35, 165))
        angle = float(rng.uniform(0, 2 * np.pi))
        pts = [(x, y)]
        for _step in range(rng.integers(10, 22)):
            angle += float(rng.normal(0, 0.55))
            step_len = float(rng.uniform(4.0, 9.0))
            x = float(np.clip(x + step_len * np.cos(angle), 18, 182))
            y = float(np.clip(y + step_len * np.sin(angle), 18, 182))
            pts.append((x, y))
        draw.line(pts, fill=int(rng.integers(85, 130)), width=1)

    blurred = overlay.filter(ImageFilter.GaussianBlur(radius=0.5))
    arr = surface - np.asarray(blurred, dtype=np.float32) * 0.85
    return np.clip(arr, 10, 245)


def _generate_inclusion(surface: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    img = Image.new("L", (surface.shape[1], surface.shape[0]), 0)
    rim = Image.new("L", (surface.shape[1], surface.shape[0]), 0)
    d_dark = ImageDraw.Draw(img)
    d_rim = ImageDraw.Draw(rim)

    centers = [(72, 68, 14, 34), (132, 128, 11, 28), (105, 42, 8, 18)]
    for cx, cy, rx, ry in centers:
        bbox = [cx - rx, cy - ry, cx + rx, cy + ry]
        d_rim.ellipse([bbox[0] - 2, bbox[1] - 2, bbox[2] + 2, bbox[3] + 2], fill=45)
        d_dark.ellipse(bbox, fill=int(rng.integers(90, 125)))

    dark_arr = np.asarray(img.filter(ImageFilter.GaussianBlur(radius=1.1)), dtype=np.float32)
    rim_arr = np.asarray(rim.filter(ImageFilter.GaussianBlur(radius=1.4)), dtype=np.float32)
    arr = surface + rim_arr * 0.5 - dark_arr * 0.95
    return np.clip(arr, 10, 245)


def _generate_patches(surface: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    size = surface.shape[0]
    noise_small = rng.normal(0.0, 1.0, size=(size // 8, size // 8)).astype(np.float32)
    blob = Image.fromarray(np.clip((noise_small * 45 + 128), 0, 255).astype(np.uint8), mode="L")
    blob = blob.resize((size, size), resample=Image.Resampling.BICUBIC)
    blob = blob.filter(ImageFilter.GaussianBlur(radius=3.5))
    blob_arr = np.asarray(blob, dtype=np.float32) - 128.0

    # Localize oxide patches into 2 organic zones
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    mask1 = np.exp(-(((xx - 72) ** 2) / (2 * 30**2) + ((yy - 82) ** 2) / (2 * 26**2)))
    mask2 = np.exp(-(((xx - 142) ** 2) / (2 * 24**2) + ((yy - 138) ** 2) / (2 * 22**2)))
    mask = np.clip(mask1 + mask2, 0.0, 1.0)

    patch_delta = (blob_arr * 1.35 - 32.0) * mask
    arr = surface + patch_delta
    return np.clip(arr, 10, 245)


def _generate_pitted_surface(surface: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    dark = Image.new("L", (surface.shape[1], surface.shape[0]), 0)
    bright = Image.new("L", (surface.shape[1], surface.shape[0]), 0)
    d_dark = ImageDraw.Draw(dark)
    d_bright = ImageDraw.Draw(bright)

    # Two clusters of corrosion pits
    clusters = [(78, 88, 28), (138, 128, 24)]
    for cx0, cy0, count in clusters:
        for _ in range(count):
            px = int(np.clip(rng.normal(cx0, 18), 16, 184))
            py = int(np.clip(rng.normal(cy0, 18), 16, 184))
            r = int(rng.integers(2, 5))
            d_bright.ellipse([px - r - 1, py - r - 1, px + r + 1, py + r + 1], fill=35)
            d_dark.ellipse([px - r, py - r, px + r, py + r], fill=int(rng.integers(75, 115)))

    dark_arr = np.asarray(dark.filter(ImageFilter.GaussianBlur(radius=0.7)), dtype=np.float32)
    bright_arr = np.asarray(bright.filter(ImageFilter.GaussianBlur(radius=0.8)), dtype=np.float32)
    arr = surface + bright_arr * 0.55 - dark_arr * 0.9
    return np.clip(arr, 10, 245)


def _generate_rolled_in_scale(surface: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    dark = Image.new("L", (surface.shape[1], surface.shape[0]), 0)
    draw = ImageDraw.Draw(dark)

    bands = [(42, 48, 125, 76), (86, 98, 165, 122), (35, 138, 112, 162)]
    for x1, y1, x2, y2 in bands:
        for _ in range(10):
            ox1 = x1 + int(rng.integers(-6, 8))
            oy1 = y1 + int(rng.integers(-4, 6))
            ox2 = x2 + int(rng.integers(-8, 6))
            oy2 = y2 + int(rng.integers(-5, 5))
            draw.polygon(
                [
                    (ox1, oy1 + int(rng.integers(0, 5))),
                    ((ox1 + ox2) // 2, oy1),
                    (ox2, oy1 + int(rng.integers(2, 8))),
                    (ox2 - int(rng.integers(4, 14)), oy2),
                    (ox1 + int(rng.integers(4, 14)), oy2),
                ],
                fill=int(rng.integers(40, 85)),
            )

    scale_arr = np.asarray(dark.filter(ImageFilter.GaussianBlur(radius=1.0)), dtype=np.float32)
    arr = surface - scale_arr * 0.85
    return np.clip(arr, 10, 245)


def _generate_scratches(surface: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    bright = Image.new("L", (surface.shape[1], surface.shape[0]), 0)
    dark = Image.new("L", (surface.shape[1], surface.shape[0]), 0)
    d_b = ImageDraw.Draw(bright)
    d_d = ImageDraw.Draw(dark)

    lines = [
        ((24, 38), (176, 152)),
        ((42, 164), (168, 44)),
        ((95, 22), (108, 178)),
    ]
    for (x1, y1), (x2, y2) in lines:
        d_d.line([(x1, y1), (x2, y2)], fill=90, width=2)
        d_b.line([(x1 + 1, y1 - 1), (x2 + 1, y2 - 1)], fill=85, width=1)

    b_arr = np.asarray(bright.filter(ImageFilter.GaussianBlur(radius=0.4)), dtype=np.float32)
    d_arr = np.asarray(dark.filter(ImageFilter.GaussianBlur(radius=0.4)), dtype=np.float32)
    arr = surface + b_arr * 0.9 - d_arr * 0.85
    return np.clip(arr, 10, 245)


_GENERATORS = {
    "crazing": _generate_crazing,
    "inclusion": _generate_inclusion,
    "patches": _generate_patches,
    "pitted_surface": _generate_pitted_surface,
    "rolled-in_scale": _generate_rolled_in_scale,
    "scratches": _generate_scratches,
}


def generate_samples(output_dir: Path = Path("assets/samples"), size: int = 200) -> list[Path]:
    """Generate one 200x200 grayscale steel sample PNG for each of the 6 NEU-DET defect classes."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    for idx, cls_name in enumerate(NEU_CLASSES):
        seed = 1000 + idx * 77
        rng = np.random.default_rng(seed)
        substrate = _make_steel_substrate(seed=seed, size=size)
        defect_img = _GENERATORS[cls_name](substrate, rng)
        out_path = output_dir / f"{cls_name}.png"
        Image.fromarray(defect_img.astype(np.uint8), mode="L").save(out_path)
        generated.append(out_path)

    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic NEU-DET steel surface sample PNGs.")
    parser.add_argument("--output-dir", type=Path, default=Path("assets/samples"))
    parser.add_argument("--size", type=int, default=200)
    args = parser.parse_args()
    paths = generate_samples(output_dir=args.output_dir, size=args.size)
    for path in paths:
        print(f"Generated {path}")


if __name__ == "__main__":
    main()
