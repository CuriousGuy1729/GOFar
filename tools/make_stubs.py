#!/usr/bin/env python3
"""Build minimal stub .so libraries for X11/GL/GPU-loader libs missing in
this sandbox, so the PyPI `bpy` wheel loads headless for Cycles CPU renders.

Rules learned the hard way:
- Never stub symbols the host CPython interpreter provides (Py*/_Py*).
- Never stub weak undefined symbols (_ITM_*, ZSTD_trace_*, ...).
- Each symbol is defined in exactly ONE stub (duplicates + version
  requirements make ld.so assert). Unattributed symbols go to one home.
"""
import os, re, subprocess, sys, glob, shutil

ROOT = "/home/user/GOFar"
BPY = os.path.join(ROOT, ".venv/lib/python3.11/site-packages/bpy")
SYS_DIRS = ["/usr/lib/x86_64-linux-gnu", "/lib/x86_64-linux-gnu", "/lib64"]

def run(args):
    return subprocess.run(args, capture_output=True, text=True, timeout=120).stdout

def needed_libs(path):
    return re.findall(r"\(NEEDED\).*\[([^\]]+)\]", run(["readelf", "-d", path]))

def parse_nm(path):
    """return (defined:set, global_undef:set) from nm -D output."""
    defined, undef = set(), set()
    for source_args in (["nm", "-D", "--defined-only", path], ["nm", "-D", "-u", path]):
        out = run(source_args)
        target = defined if source_args[2] == "--defined-only" else undef
        for line in out.splitlines():
            toks = line.split()
            if len(toks) < 2:
                continue
            sym = toks[-1].split("@")[0]
            typ = toks[-2]
            if source_args[2] == "-u" and typ == "w":
                continue  # weak undefined: leave unresolved, ld.so gives 0
            if re.match(r"^[\w.$]+$", sym) and not sym.startswith("_GLOBAL"):
                target.add(sym)
    return defined, undef

bpy_files = [os.path.join(BPY, "__init__.so")] + glob.glob(os.path.join(BPY, "lib", "*.so*"))
bpy_files = [f for f in bpy_files if os.path.isfile(f) and not os.path.islink(f)]

present = {}
for d in SYS_DIRS + [os.path.join(BPY, "lib")]:
    if not os.path.isdir(d):
        continue
    for f in glob.glob(os.path.join(d, "lib*")):
        if os.path.isfile(f):
            present.setdefault(os.path.basename(f), f)

per_file_needed = {}
needed_all = set()
for f in bpy_files:
    nl = needed_libs(f)
    per_file_needed[f] = nl
    needed_all.update(nl)

missing_libs = sorted(n for n in needed_all
                      if n not in present and n != "ld-linux-x86-64.so.2")
print("MISSING LIBS:", missing_libs)

provided = set()
scan_provided = [present[n] for n in needed_all if n in present] + bpy_files
# host interpreter + dynamic loader also provide symbols
for cand in (glob.glob("/usr/lib/x86_64-linux-gnu/libpython3.11*.so*") +
             glob.glob(os.path.join(ROOT, ".venv/lib/libpython3.11*.so*")) +
             [os.path.realpath(sys.executable),
              "/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2"]):
    if os.path.isfile(cand):
        scan_provided.append(cand)
for f in set(scan_provided):
    try:
        provided |= parse_nm(f)[0]
    except Exception as e:
        print("warn:", f, e)

# symbol -> missing libs needed by files that reference it (fallback attribution)
sym_to_libs = {}
undefined_all = set()
for f in bpy_files:
    _, undef = parse_nm(f)
    undefined_all |= undef
    mlibs = [n for n in per_file_needed[f] if n in missing_libs]
    for s in undef:
        sym_to_libs.setdefault(s, set()).update(mlibs)

missing_syms = sorted(s for s in (undefined_all - provided)
                      if not s.startswith(("__", "Py", "_Py", "_ITM_"))
                      and s not in ("_init", "_fini", "_edata", "__bss_start"))
print(f"missing global symbols to stub: {len(missing_syms)}")

PREFIX = [
    ("libXrender.so.1", ("XRender",)),
    ("libXi.so.6", ("Xi", "_Xi", "XOpenDevice", "XCloseDevice", "XListInputDevices",
                    "XFreeDeviceList", "XGetExtensionVersion", "XSelectExtensionEvent",
                    "XQueryDeviceState", "XFreeDeviceState")),
    ("libXfixes.so.3", ("XFixes",)),
    ("libXxf86vm.so.1", ("XF86VidMode",)),
    ("libXt.so.6", ("Xt", "_Xt", "XtApp", "applicationShell")),
    ("libSM.so.6", ("Sm", "IceAuth", "_Sm")),
    ("libICE.so.6", ("Ice", "_Ice")),
    ("libGL.so.1", ("gl", "egl")),        # single GL home: libGL.so.1 (duplicates assert in ld.so)
    ("libEGL.so.1", ("egl",)),
    ("libxkbcommon.so.0", ("xkb_",)),
    ("libcuda.so.1", ("cu", "_ZTH")),
    ("libze_loader.so.1", ("ze", "zes", "zel")),
    ("libamdhip64.so.6", ("hip", "__hip")),
]

assignment = {lib: set() for lib in missing_libs}
# Family pooling: consumers NEED one sibling (e.g. libGL.so.1) but reference
# symbols whose canonical home is another sibling (libGLX). X11/GL libs carry
# no symbol versions, so duplicating within the family is safe with ld.so.
FAMILIES = []  # pooling duplicates across sibling stubs trips ld.so version assertion; keep single-home
for s in missing_syms:
    homes = []
    for libs, prefs in FAMILIES:
        if s.startswith(prefs):
            homes = [l for l in libs if l in assignment]
            break
    if not homes:
        for lib, prefs in PREFIX:
            if lib in assignment and s.startswith(prefs):
                homes = [lib]
                break
    if not homes:
        cands = sorted(sym_to_libs.get(s, ()))
        homes = cands[:1] if cands else (missing_libs[:1] if missing_libs else [])
    for h in homes:
        assignment[h].add(s)

outdir = os.path.join(ROOT, "stublibs")
shutil.rmtree(outdir, ignore_errors=True)
os.makedirs(outdir)
# libxkbcommon symbols are referenced with a version requirement (V_0.5.0);
# unversioned definitions make ld.so assert in check_match. Emit @@V_0.5.0.
VERSIONED = {"libxkbcommon.so.0": "V_0.5.0"}
for lib in missing_libs:
    syms = sorted(s for s in assignment[lib] if re.match(r"^[A-Za-z_][\w]*$", s))
    src = os.path.join(outdir, lib + ".c")
    ver = VERSIONED.get(lib)
    with open(src, "w") as fh:
        for s in syms:
            if ver:
                fh.write(f"long {s}__impl(void){{return 0;}}\n")
                fh.write(f'__asm__(".symver {s}__impl,{s}@@{ver}");\n')
            else:
                fh.write(f"long {s}(void){{return 0;}}\n")
    out = os.path.join(outdir, lib)
    cmd = ["gcc", "-shared", "-fPIC", f"-Wl,-soname,{lib}", "-o", out, src]
    if ver:
        mapf = os.path.join(outdir, lib + ".map")
        with open(mapf, "w") as fh:
            fh.write(f"{ver} {{\n  global:\n")
            for s in syms:
                fh.write(f"    {s};\n")
            fh.write("  local:\n    *;\n};\n")
        cmd += [f"-Wl,--version-script,{mapf}"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(f"{lib}: {len(syms)} symbols rc={r.returncode} {r.stderr[:120]}")
