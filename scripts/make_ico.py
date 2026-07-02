"""Generate the app icons under assets/ (dev-only).

Two icons come out of the ForgeVision brand art:

* ``forgestation.ico`` — the full rounded-square *badge* (from
  ``forgestation_app_icon.png``). Used for the packaged .exe and the About
  dialog. Its black corners are clipped to transparent.
* ``forgestation_tab.ico`` — the *mark only* (from ``forgestation_mark_only.png``)
  with the dark-blue fill stripped out, leaving just the orange hexagon + target
  on transparency. Used for the window title-bar / taskbar icon, where the dark
  badge would otherwise blend into a dark title bar.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw

SIZES = (16, 32, 48, 64, 256)

# The badge artwork is a rounded square whose four corners are painted opaque
# black. Clip to that same corner radius (~44/256 of the width) so the corners
# become transparent and the icon has clean rounded edges at every size.
CORNER_RATIO = 44 / 256

# Below DARK_LO the pixel is treated as background (fully transparent); above
# DARK_HI it is kept as-is. Between, alpha ramps so anti-aliased orange/white
# edges stay smooth. Tuned to drop the dark-blue badge fill (max channel ~45)
# and black, while keeping the orange (~230) and white ticks (~210).
DARK_LO, DARK_HI = 64, 118


def crop_to_square_icon(image: Image.Image, *, bg_threshold: int = 24) -> Image.Image:
    """Trim letterboxed export padding, then pad to a centered square."""
    rgba = image.convert("RGBA")
    width, height = rgba.size
    pixels = rgba.load()

    min_x, min_y = width, height
    max_x, max_y = -1, -1
    for y in range(height):
        for x in range(width):
            red, green, blue, alpha = pixels[x, y]
            if alpha < 12:
                continue
            if red <= bg_threshold and green <= bg_threshold and blue <= bg_threshold:
                continue
            min_x = min(min_x, x)
            min_y = min(min_y, y)
            max_x = max(max_x, x)
            max_y = max(max_y, y)

    if max_x < min_x or max_y < min_y:
        return rgba

    cropped = rgba.crop((min_x, min_y, max_x + 1, max_y + 1))
    crop_w, crop_h = cropped.size
    side = max(crop_w, crop_h)
    square = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    offset = ((side - crop_w) // 2, (side - crop_h) // 2)
    square.paste(cropped, offset, cropped)
    return square


def round_corners(image: Image.Image, ratio: float = CORNER_RATIO, supersample: int = 4) -> Image.Image:
    """Drop the artwork's opaque black corners by clipping to a rounded rect.

    The mask is drawn at *supersample*x and shrunk back down so the rounded
    edge is anti-aliased, then multiplied into the existing alpha channel.
    """
    rgba = image.convert("RGBA")
    width, height = rgba.size
    scaled = (width * supersample, height * supersample)
    mask = Image.new("L", scaled, 0)
    radius = min(scaled) * ratio
    ImageDraw.Draw(mask).rounded_rectangle(
        (0, 0, scaled[0] - 1, scaled[1] - 1), radius=radius, fill=255
    )
    mask = mask.resize((width, height), Image.Resampling.LANCZOS)

    red, green, blue, alpha = rgba.split()
    alpha = ImageChops.multiply(alpha, mask)
    return Image.merge("RGBA", (red, green, blue, alpha))


def strip_dark_fill(image: Image.Image, lo: int = DARK_LO, hi: int = DARK_HI) -> Image.Image:
    """Make dark-blue/black pixels transparent, keeping the bright orange + white.

    Alpha is scaled by a ramp on each pixel's max RGB channel, so the dark badge
    fill drops out while anti-aliased edges of the mark stay soft.
    """
    rgba = np.array(image.convert("RGBA")).astype(np.float32)
    max_channel = rgba[..., :3].max(axis=2)
    ramp = np.clip((max_channel - lo) / (hi - lo), 0.0, 1.0)
    rgba[..., 3] *= ramp
    return Image.fromarray(rgba.astype("uint8"), "RGBA")


def write_ico(source: Path, destination: Path) -> None:
    """Full rounded-square badge icon (black corners clipped to transparent)."""
    square = crop_to_square_icon(Image.open(source))
    master = square.resize((SIZES[-1], SIZES[-1]), Image.Resampling.LANCZOS)
    master = round_corners(master)
    master.save(destination, format="ICO", sizes=[(s, s) for s in SIZES])


def write_mark_ico(source: Path, destination: Path) -> None:
    """Mark-only icon: orange hexagon + target on transparency, dark fill removed."""
    square = crop_to_square_icon(Image.open(source))
    master = square.resize((SIZES[-1], SIZES[-1]), Image.Resampling.LANCZOS)
    master = strip_dark_fill(master)
    master.save(destination, format="ICO", sizes=[(s, s) for s in SIZES])


def main() -> None:
    assets = Path(__file__).resolve().parents[1] / "assets"
    jobs = (
        ("forgestation_app_icon.png", "forgestation.ico", write_ico),
        ("forgestation_mark_only.png", "forgestation_tab.ico", write_mark_ico),
    )
    for src_name, dst_name, writer in jobs:
        src = assets / src_name
        dst = assets / dst_name
        if not src.is_file():
            raise SystemExit(f"Missing source icon: {src}")
        writer(src, dst)
        print(f"Wrote {dst} ({dst.stat().st_size // 1024} KiB, sizes {SIZES})")


if __name__ == "__main__":
    main()
