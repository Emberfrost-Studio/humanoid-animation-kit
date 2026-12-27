"""Cuts a reference video into numbered sheets that an agent can read: every picture carries its time in seconds.

    python video_frames.py ref.mp4 out_folder [--start 12.0] [--end 14.5] [--fps 15] [--width 320] [--columns 6] [--rows 4] [--crop w:h:x:y] [--mirror]

Needs ffmpeg and ffprobe on the PATH (or in FFMPEG), and numpy. Order that works: 1. the whole clip at 2 fps, to find the move; 2. the move at 12-15 fps; 3. the quarter second round each contact at the
video's own rate, cropped and large. Only use footage you may study, and write your own motion from what you learn: do not trace somebody's animation frame by frame into your product."""
import argparse
import os
import shutil
import subprocess
import sys

import numpy as np

FONT = {c: r.split() for c, r in {"0": "111 101 101 101 111", "1": "010 110 010 010 111", "2": "111 001 111 100 111", "3": "111 001 111 001 111", "4": "101 101 111 001 001", "5": "111 100 111 001 111",
                                  "6": "111 100 111 101 111", "7": "111 001 001 010 010", "8": "111 101 111 101 111", "9": "111 101 111 001 111", ".": "000 000 000 000 010"}.items()}


def stamp(img, text, k):
    """Writes digits into the lower left corner, k pixels a dot."""
    w = (4 * len(text) + 1) * k
    img[-7 * k:, :w] = 0
    for i, c in enumerate(text):
        dots = np.array([[int(x) for x in row] for row in FONT[c]], np.uint8).repeat(k, 0).repeat(k, 1)[..., None] * 255
        y, x = img.shape[0] - 6 * k, (4 * i + 1) * k
        img[y:y + 5 * k, x:x + 3 * k] = dots


ap = argparse.ArgumentParser()
ap.add_argument("video"), ap.add_argument("out"), ap.add_argument("--start", type=float, default=0), ap.add_argument("--end", type=float), ap.add_argument("--fps", type=float, default=15)
ap.add_argument("--width", type=int, default=320), ap.add_argument("--columns", type=int, default=6), ap.add_argument("--rows", type=int, default=4), ap.add_argument("--crop"), ap.add_argument("--mirror", action="store_true")
args = ap.parse_args()
exe = os.environ.get("FFMPEG") or shutil.which("ffmpeg") or sys.exit("ffmpeg is not on the PATH")
probe = os.path.join(os.path.dirname(exe), "ffprobe" + os.path.splitext(exe)[1])
w, h = (int(x) for x in subprocess.run([probe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", args.video], capture_output=True, text=True, check=True).stdout.strip().split(",")[:2])
if args.crop:
    w, h = (int(x) for x in args.crop.split(":")[:2])
W, H = args.width // 2 * 2, round(args.width * h / w / 2) * 2
filters = [f"crop={args.crop}"] * bool(args.crop) + ["hflip"] * args.mirror + [f"fps={args.fps}", f"scale={W}:{H}"]
run = subprocess.run([exe, "-loglevel", "error", "-ss", str(args.start), "-i", args.video, *(["-t", str(args.end - args.start)] if args.end else []), "-vf", ",".join(filters), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True)
frames = np.frombuffer(run.stdout, np.uint8).reshape(-1, H, W, 3).copy()
for i, f in enumerate(frames):
    stamp(f, f"{args.start + i / args.fps:.2f}", max(2, W // 120))
os.makedirs(args.out, exist_ok=True)
per, gap = args.columns * args.rows, 4
for n in range(0, len(frames), per):
    part = frames[n:n + per]
    rows = -(-len(part) // args.columns)
    sheet = np.full((rows * (H + gap) - gap, args.columns * (W + gap) - gap, 3), 255, np.uint8)
    for i, f in enumerate(part):
        y, x = i // args.columns * (H + gap), i % args.columns * (W + gap)
        sheet[y:y + H, x:x + W] = f
    path = os.path.join(args.out, f"sheet_{n // per:02d}.png")
    subprocess.run([exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{sheet.shape[1]}x{sheet.shape[0]}", "-i", "-", "-frames:v", "1", path], input=sheet.tobytes(), check=True)
    print("wrote", path, f"{args.start + n / args.fps:.2f} to {args.start + (n + len(part) - 1) / args.fps:.2f} s")
