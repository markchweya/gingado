"""Colour-grade the frames from film.py and encode them: python grade_film.py out/film basel_film.mp4

Contrast curve, warm highlights and cool shadows, highlight bloom, vignette, fine grain, and
a short dip at each cut. Needs numpy, pillow and imageio-ffmpeg.
"""
import glob
import os
import subprocess
import sys

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageFilter

src, out = sys.argv[1], sys.argv[2]
FPS = 24
SHOTS = [4.5, 5.0, 6.0, 5.0, 5.5, 4.0]          # seconds, as in film.py
files = sorted(f for f in glob.glob(os.path.join(src, "f????.png")))
W, H = Image.open(files[0]).size
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
r2 = ((xx / W - .5) ** 2 + (yy / H - .5) ** 2) * 2
VIG = (1 - .30 * np.clip(r2 * 1.25 - .15, 0, 1))[..., None]
rng = np.random.default_rng(1)


def grade(im):
    a = np.asarray(im, np.float32) / 255
    hi = Image.fromarray((np.clip((a - .72) / .28, 0, 1) * 255).astype(np.uint8))
    bloom = np.asarray(hi.resize((W // 4, H // 4)).filter(ImageFilter.GaussianBlur(H / 90)).resize((W, H)), np.float32) / 255
    a = 1 - (1 - a) * (1 - .13 * bloom * np.array([1, .9, .75], np.float32))
    s = a * a * (3 - 2 * a)
    a = a + (s - a) * .50                                     # contrast
    y = (a @ np.array([.2126, .7152, .0722], np.float32))[..., None]
    a = y + (a - y) * 1.10                                    # saturation
    a = a + y * (1 - y) * 4 * (y * np.array([.050, .014, -.040], np.float32)
                              + (1 - y) * np.array([-.016, .002, .022], np.float32))
    a = a * VIG + rng.normal(0, .007, (H, W, 1)).astype(np.float32)
    return np.clip(a, 0, 1)


if __name__ == "__main__":
    n = len(files)
    enc = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-vf", "scale=1920:1080:flags=lanczos",
                            "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    starts = np.cumsum([0] + [round(s * FPS) for s in SHOTS])
    FADE = 5                                                  # frames of dip at each cut
    for i, f in enumerate(files):
        a = grade(Image.open(f).convert("RGB"))
        d = min(abs(i - s) if i >= s else abs(i - s) - 1 for s in starts[1:-1])
        a = a * min(1, .25 + .75 * d / FADE)
        a = a * min(1, i / 12, (n - 1 - i) / 14)              # fade in and out
        enc.stdin.write((a * 255 + .5).astype(np.uint8).tobytes())
    enc.stdin.close()
    sys.exit(enc.wait())
