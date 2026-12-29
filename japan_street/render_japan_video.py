#!/usr/bin/env python3
"""Render the Japan street POV walk from the saved blend -> PNG sequence -> MP4.
Usage: LD_LIBRARY_PATH=stublibs .venv/bin/python render_japan_video.py [--samples 12] [--threshold 0.18]
Resumable: frames already on disk are skipped.
"""
import os
import subprocess
import sys
import time

import bpy

ROOT = os.path.dirname(os.path.abspath(__file__))
BLEND = os.path.join(ROOT, "output", "japan_scene.blend")
FRAMES_DIR = os.path.join(ROOT, "output", "frames")
MP4 = os.path.join(ROOT, "output", "japan_street_pov.mp4")
FPS = 20


def main():
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    samples, threshold = 12, 0.18
    i = 0
    while i < len(args):
        if args[i] == "--samples":
            samples = int(args[i + 1]); i += 2
        elif args[i] == "--threshold":
            threshold = float(args[i + 1]); i += 2
        else:
            i += 1
    bpy.ops.wm.open_mainfile(filepath=BLEND)
    sc = bpy.context.scene
    sc.cycles.samples = samples
    sc.cycles.adaptive_threshold = threshold
    sc.cycles.use_persistent_data = True
    sc.render.resolution_x = 640
    sc.render.resolution_y = 360
    sc.render.fps = FPS
    os.makedirs(FRAMES_DIR, exist_ok=True)
    f0, f1 = sc.frame_start, sc.frame_end
    print(f"RENDER frames {f0}..{f1} samples={samples} threshold={threshold}", flush=True)
    done = 0
    t_start = time.time()
    for f in range(f0, f1 + 1):
        out = os.path.join(FRAMES_DIR, f"frame_{f:04d}.png")
        if os.path.exists(out):
            done += 1
            continue
        sc.frame_set(f)
        sc.render.filepath = out
        t0 = time.time()
        bpy.ops.render.render(write_still=True)
        done += 1
        if f % 10 == 0 or f == f1:
            el = time.time() - t_start
            eta = el / max(1, done) * (f1 - f0 + 1 - done)
            print(f"frame {f}/{f1} ({time.time()-t0:.1f}s) elapsed {el/60:.1f}min ETA {eta/60:.0f}min", flush=True)
    print(f"FRAMES DONE in {(time.time()-t_start)/60:.1f} min", flush=True)

    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ff, "-y", "-framerate", str(FPS), "-i", os.path.join(FRAMES_DIR, "frame_%04d.png"),
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17",
           "-movflags", "+faststart", MP4]
    print("ENCODING", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    probe = subprocess.run([ff, "-i", MP4], capture_output=True, text=True)
    dur = [ln.strip() for ln in probe.stderr.splitlines() if "Duration" in ln]
    print("VIDEO OK:", MP4, os.path.getsize(MP4) // 1024, "KB", dur[:1], flush=True)


if __name__ == "__main__":
    main()
