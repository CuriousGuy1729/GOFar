#!/usr/bin/env python3
"""Chunked render of the v3 blend -> PNG sequence -> MP4.
Usage: .venv/bin/python render_v3.py --res 1280x720 --samples 12 --threshold 0.15 --start 1 --end 100
Persistent-session animation render per chunk; existing frames are skipped only
when re-running the exact same chunk range (delete frames to force)."""
import os, subprocess, sys, time
import bpy
ROOT = os.path.dirname(os.path.abspath(__file__))
BLEND = os.path.join(ROOT, "output", "japan_scene.blend")
FRAMES_DIR = os.path.join(ROOT, "output", "frames")
MP4 = os.path.join(ROOT, "output", "japan_street_pov_v3.mp4")
FPS = 20

def main():
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    opt = dict(res="1280x720", samples="12", threshold="0.15", start="1", end="300", encode="0")
    i = 0
    while i < len(args):
        if args[i].startswith("--"):
            opt[args[i][2:]] = args[i + 1]; i += 2
        else:
            i += 1
    res = tuple(int(v) for v in opt["res"].split("x"))
    bpy.ops.wm.open_mainfile(filepath=BLEND)
    sc = bpy.context.scene
    sc.cycles.samples = int(opt["samples"])
    sc.cycles.adaptive_threshold = float(opt["threshold"])
    sc.cycles.use_persistent_data = True
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.fps = FPS
    os.makedirs(FRAMES_DIR, exist_ok=True)
    f0, f1 = int(opt["start"]), int(opt["end"])
    sc.frame_start, sc.frame_end = f0, f1
    sc.render.filepath = os.path.join(FRAMES_DIR, "frame_")
    sc.render.use_file_extension = True
    print(f"RENDER {f0}..{f1} res={res} samples={opt['samples']} thr={opt['threshold']}", flush=True)
    t = time.time()
    bpy.ops.render.render(animation=True)
    print(f"CHUNK DONE {f0}..{f1} in {(time.time()-t)/60:.1f} min", flush=True)
    if opt.get("encode") == "1":
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [ff, "-y", "-framerate", str(FPS), "-i", os.path.join(FRAMES_DIR, "frame_%04d.png"),
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16",
               "-movflags", "+faststart", MP4]
        subprocess.run(cmd, check=True)
        probe = subprocess.run([ff, "-i", MP4], capture_output=True, text=True)
        dur = [ln.strip() for ln in probe.stderr.splitlines() if "Duration" in ln]
        print("VIDEO OK:", MP4, os.path.getsize(MP4) // 1024, "KB", dur[:1], flush=True)

if __name__ == "__main__":
    main()
