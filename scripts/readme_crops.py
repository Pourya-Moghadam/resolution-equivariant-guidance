#!/usr/bin/env python
"""README figure: cascades against REG on one 4K prompt (the lake prompt a4k024, seed 24, the median-gap example already
used at the top of the README). Columns: hires fix with the re-tuned second stage (w = 16), HiFlow (our port, official stage
ratios), REG. Top: the full image downscaled; bottom: the same 440-px window of each image at 1:1 (orange box).
The window is fixed in image coordinates; the layouts differ between methods, so its content is not identical.

  REG_DATA=... python scripts/readme_crops.py        # writes assets/cascade_crops_4k.jpg  (needs Pillow and the images)
"""
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
D = Path(os.environ.get("REG_DATA", "/data1/moghadamp/reg_data")) / "outputs"
PID, WIN, CX, CY = "a4k024", 440, 0.50, 0.42
COLS = [("Hires fix, 4K stage re-tuned (w = 16)", D / "reg_4k_baselines2" / f"hires_s035_4096_w16_{PID}.png"),
        ("HiFlow (our port), official stage ratios", D / "reg_4k_hiflow" / f"hiflow_scaled_4096_{PID}.png"),
        ("REG, native weight (w = 4)", D / "lumina_4k_n100" / f"reg_pyr_s12_4096_w4_{PID}.png")]
T, GAP, HEAD = 528, 12, 34


def font(size):
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"):
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def main():
    W = len(COLS) * T + (len(COLS) - 1) * GAP
    sheet = Image.new("RGB", (W, HEAD + T + GAP + T), "white"); d = ImageDraw.Draw(sheet); f = font(17)
    for k, (label, path) in enumerate(COLS):
        im = Image.open(path).convert("RGB"); n = im.width; x0 = k * (T + GAP)
        l, t = int(CX * n - WIN / 2), int(CY * n - WIN / 2)
        small = im.resize((T, T), Image.LANCZOS); s = T / n
        ImageDraw.Draw(small).rectangle([l * s, t * s, (l + WIN) * s, (t + WIN) * s], outline=(235, 104, 52), width=3)
        d.text((x0 + T / 2, HEAD / 2), label, fill=(11, 11, 11), font=f, anchor="mm")
        sheet.paste(small, (x0, HEAD))
        sheet.paste(im.crop((l, t, l + WIN, t + WIN)).resize((T, T), Image.NEAREST), (x0, HEAD + T + GAP))
    out = ROOT / "assets" / "cascade_crops_4k.jpg"; sheet.save(out, quality=90, subsampling=0); print(out, sheet.size)


if __name__ == "__main__":
    main()
