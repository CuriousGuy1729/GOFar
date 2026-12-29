#!/usr/bin/env python3
"""Render the village POV animation from the saved .blend and encode MP4.

Pipeline: load output/village_scene.blend -> Cycles-render PNG sequence
(output/frames/) -> x264 MP4 (output/village_pov_tour.mp4) via the static
ffmpeg bundled with imageio-ffmpeg. Also copies selected frames to output/stills/.

Settings are a deliberate quality/speed trade for this 2-core CPU sandbox:
640x360, 20 fps, <=10 adaptive samples + OpenImageDenoise. For full quality
re-render the same .blend at 1080p / 64+ samples on any Blender 4.2 machine.

Usage:
  LD_LIBRARY_PATH=../stublibs ../.venv/bin/python render_video.py [--samples N]
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import time

import bpy

ROOT = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", default=os.path.join(ROOT, "output", "village_scene.blend"))
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--threshold", type=float, default=0.16)
    ap.add_argument("--res", default="640x360")
    ap.add_argument("--skip-encode", action="store_true")
    args = ap.parse_args()

    outdir = os.path.join(ROOT, "output")
    frames_dir = os.path.join(outdir, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    stills_dir = os.path.join(outdir, "stills")
    os.makedirs(stills_dir, exist_ok=True)

    if not os.path.exists(args.blend):
        print(f"ERROR: blend not found: {args.blend} (run build_scene.py first)", flush=True)
        return 1
    bpy.ops.wm.open_mainfile(filepath=args.blend)
    sc = bpy.context.scene
    sc.cycles.samples = args.samples
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = args.threshold
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = 'OPENIMAGEDENOISE'
    try:
        sc.render.use_persistent_data = True
    except Exception:
        pass
    w, h = args.res.split("x")
    sc.render.resolution_x, sc.render.resolution_y = int(w), int(h)
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = 'PNG'
    sc.render.filepath = os.path.join(frames_dir, "frame_####")
    fps = sc.render.fps
    f0, f1 = sc.frame_start, sc.frame_end
    print(f"RENDER start: frames {f0}..{f1} @ {fps}fps, {w}x{h}, samples<={args.samples} "
          f"thr={args.threshold} -> {frames_dir}", flush=True)
    t0 = time.time()
    bpy.ops.render.render(animation=True)
    dt = time.time() - t0
    n = f1 - f0 + 1
    print(f"RENDER done: {n} frames in {dt:.0f}s ({dt/max(n,1):.1f}s/frame)", flush=True)

    for fr in (61, 121, 201, 271, 301, 341, 360):
        src = os.path.join(frames_dir, f"frame_{fr:04d}.png")
        if os.path.exists(src):
            shutil.copy(src, os.path.join(stills_dir, f"final_{fr:04d}.png"))

    if args.skip_encode:
        return 0
    from imageio_ffmpeg import get_ffmpeg_exe
    ffmpeg = get_ffmpeg_exe()
    mp4 = os.path.join(outdir, "village_pov_tour.mp4")
    cmd = [ffmpeg, "-y", "-framerate", str(fps),
           "-i", os.path.join(frames_dir, "frame_%04d.png"),
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17",
           "-preset", "medium", "-movflags", "+faststart", mp4]
    print("ENCODE:", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    tail = (r.stderr or "")[-1500:]
    print(tail, flush=True)
    if r.returncode != 0:
        print("ENCODE FAILED rc=", r.returncode, flush=True)
        return 2
    # verify duration
    r2 = subprocess.run([ffmpeg, "-i", mp4], capture_output=True, text=True)
    m = re.search(r"Duration: (\d+:\d+:\d+\.\d+)", r2.stderr or "")
    size_mb = os.path.getsize(mp4) / 1e6
    print(f"VIDEO OK: {mp4}  size={size_mb:.1f}MB duration={m.group(1) if m else '?'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
