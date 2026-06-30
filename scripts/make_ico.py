"""Generate assets/forgestation.ico from assets/forgestation_app_icon.png (dev-only)."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

SIZES = (16, 32, 48, 64, 256)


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


def write_ico(source: Path, destination: Path) -> None:
    image = Image.open(source)
    square = crop_to_square_icon(image)
    master = square.resize((SIZES[-1], SIZES[-1]), Image.Resampling.LANCZOS)
    master.save(
        destination,
        format="ICO",
        sizes=[(size, size) for size in SIZES],
    )


def main() -> None:
    project_dir = Path(__file__).resolve().parents[1]
    src = project_dir / "assets" / "forgestation_app_icon.png"
    dst = project_dir / "assets" / "forgestation.ico"
    if not src.is_file():
        raise SystemExit(f"Missing source icon: {src}")

    write_ico(src, dst)
    print(f"Wrote {dst} ({dst.stat().st_size // 1024} KiB, sizes {SIZES})")


if __name__ == "__main__":
    main()
