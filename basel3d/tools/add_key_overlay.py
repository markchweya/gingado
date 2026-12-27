"""Overlay the pressed keys on frames from record_walk.py and encode an MP4."""
import json
import os
import subprocess
import sys

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
d = sys.argv[1]; out = sys.argv[2]
keys = json.load(open(os.path.join(d, "keys.json")))
try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
    small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
except OSError:
    font = small = ImageFont.load_default()
LAYOUT = {"FORWARD": (1, 0, "↑"), "LEFT": (0, 1, "←"), "BACK": (1, 1, "↓"), "RIGHT": (2, 1, "→")}
os.makedirs(os.path.join(d, "hud"), exist_ok=True)
for i, k in enumerate(keys):
    im = Image.open(os.path.join(d, f"f{i:04d}.png")).convert("RGB")
    dr = ImageDraw.Draw(im, "RGBA")
    W, H = im.size
    s, gap = 46, 6
    x0, y0 = W - 3 * (s + gap) - 24, H - 2 * (s + gap) - 24
    for name, (cx, cy, glyph) in LAYOUT.items():
        on = name in k
        x, y = x0 + cx * (s + gap), y0 + cy * (s + gap)
        dr.rounded_rectangle((x, y, x + s, y + s), 8, fill=(255, 255, 255, 230) if on else (20, 20, 20, 140),
                             outline=(255, 255, 255, 200), width=2)
        dr.text((x + s / 2, y + s / 2), glyph, font=font, anchor="mm", fill=(10, 10, 10) if on else (230, 230, 230))
    sx, sy = x0 - 112, y0 + s + gap
    on = "RUN" in k
    dr.rounded_rectangle((sx, sy, sx + 100, sy + s), 8, fill=(255, 255, 255, 230) if on else (20, 20, 20, 140),
                         outline=(255, 255, 255, 200), width=2)
    dr.text((sx + 50, sy + s / 2), "Shift", font=small, anchor="mm", fill=(10, 10, 10) if on else (230, 230, 230))
    dr.text((24, H - 40), "Basel-Stadt · live walk controller (arrow keys)", font=small, fill=(255, 255, 255))
    im.save(os.path.join(d, "hud", f"h{i:04d}.png"))
subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-framerate", "24", "-i", os.path.join(d, "hud", "h%04d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", out], check=True)
print("wrote", out)
