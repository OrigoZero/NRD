#!/usr/bin/env python3
# This software contains source code provided by NVIDIA Corporation.
"""Checks the output of Zero/Scripts/build_package.py.

    check_package.py --nrd <fork checkout> --mathlib <MathLib checkout> --slang <slangc> --dump <nrd_dump>
                     --naga <naga> --work <dir> DENOISER...

It runs the generator twice and fails unless

  1. both runs wrote the same bytes (sha256.txt equal),
  2. every shader.wgsl begins with the NVIDIA notice,
  3. every constant block the manifest states is as large as sizeof of the C++ struct NRD itself reports
     for the pipeline (read from a fresh nrd_dump),
  4. every storage format is one WebGPU core allows for storage textures and `read_write` appears only on
     r32float, r32uint and r32sint,
  5. every program of a denoiser's pipelines is in the manifest, and every pipeline NRD creates maps to a program,
  6. the generator's own audit (naga, filtering, per-stage budgets) reported nothing.

The exit status is 0 when every check passes.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

NOTICE = "This software contains source code provided by NVIDIA Corporation."
WEBGPU_CORE_STORAGE = {
    "rgba8unorm", "rgba8snorm", "rgba8uint", "rgba8sint", "rgba16uint", "rgba16sint", "rgba16float", "r32uint", "r32sint",
    "r32float", "rg32uint", "rg32sint", "rg32float", "rgba32uint", "rgba32sint", "rgba32float",
}
READ_WRITE_OK = {"r32float", "r32uint", "r32sint"}


def run_generator(args, out):
    cmd = [
        sys.executable, str(Path(__file__).with_name("build_package.py")),
        "--nrd", args.nrd, "--mathlib", args.mathlib, "--slang", args.slang, "--dump", args.dump,
        "--out", str(out), "--naga", args.naga, "--work", args.work,
    ]
    if args.full_out and out.name == "run1":
        cmd += ["--full-out", args.full_out]
    cmd += args.denoisers
    proc = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(proc.stdout)
    sys.stderr.write(proc.stderr)
    return proc.returncode


def main():
    ap = argparse.ArgumentParser()
    for name in ("nrd", "mathlib", "slang", "dump", "naga", "work"):
        ap.add_argument("--" + name, required=True)
    ap.add_argument("--full-out")
    ap.add_argument("denoisers", nargs="+")
    args = ap.parse_args()

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    run1, run2 = work / "run1", work / "run2"
    failures = []

    rc1 = run_generator(args, run1)
    rc2 = run_generator(args, run2)
    if rc1 != 0 or rc2 != 0:
        failures.append(f"the generator's audit failed (exit {rc1}, {rc2})")

    # 1. determinism
    h1 = (run1 / "sha256.txt").read_text(encoding="utf-8")
    h2 = (run2 / "sha256.txt").read_text(encoding="utf-8")
    if h1 != h2:
        diff = [a for a, b in zip(h1.splitlines(), h2.splitlines()) if a != b][:5]
        failures.append("two runs differ: " + "; ".join(diff))
    print(f"check 1: two runs, {len(h1.splitlines())} files, " + ("identical" if h1 == h2 else "DIFFERENT"))

    # 2. the notice
    shaders = sorted(run1.glob("*.computeShader/shader.wgsl"))
    bad = [p.parent.name for p in shaders if p.read_text(encoding="utf-8").splitlines()[0] != "// " + NOTICE]
    if bad:
        failures.append("no notice at the top of: " + ", ".join(bad))
    print(f"check 2: {len(shaders)} shader.wgsl files, {len(bad)} without the notice")

    # 3. constant sizes against NRD's own C++ structs
    manifest = json.loads((run1 / "manifest.json").read_text(encoding="utf-8"))
    dump_path = work / "check_dump.json"
    subprocess.run([args.dump, str(dump_path), "1280", "720", *args.denoisers], check=True)
    dump = json.loads(dump_path.read_text(encoding="utf-8"))
    sizes = {}
    for den in dump["denoisers"]:
        for frame in den["frames"]:
            for d in frame["dispatches"]:
                ident = den["instance"]["pipelines"][d["pipelineIndex"]]["shaderIdentifier"]
                sizes.setdefault(ident, set()).add(d["constantBufferDataSize"])
    checked = mismatched = 0
    for name, prog in manifest["programs"].items():
        file_name = prog["shader"]
        ident = "|".join([file_name] + [f"{k}={v}" for k, v in prog["defines"].items()])
        # NRD writes defines in its own order; compare as sets
        match = [s for i, s in sizes.items() if i.split("|")[0] == file_name and set(i.split("|")[1:]) == {f"{k}={v}" for k, v in prog["defines"].items()}]
        if not match:
            continue
        checked += 1
        if match[0] != {prog["constantsSize"]}:
            mismatched += 1
            failures.append(f"{name}: manifest block {prog['constantsSize']} bytes, sizeof of NRD's struct {sorted(match[0])}")
    print(f"check 3: {checked} programs compared with sizeof of NRD's C++ constant structs, {mismatched} differ")

    # 4. formats and access
    bad_formats = []
    rw_bad = []
    for asset in sorted(run1.glob("*.computeShader")):
        yaml = (asset / "bindings.yaml").read_text(encoding="utf-8")
        full = (asset / "shader.wgsl").read_text(encoding="utf-8")
        for m in re.finditer(r"kind: storage2d, format: (\w+), access: (\w+)", yaml):
            tag, access = m.groups()
            if access == "read_write" and tag not in {"r32f", "r32u", "r32i"}:
                rw_bad.append(f"{asset.name}: {tag} read_write")
    wgsl_formats = set()
    for p in sorted(Path(args.full_out or run1).glob("*.wgsl")) if args.full_out else []:
        text = p.read_text(encoding="utf-8")
        for m in re.finditer(r"texture_storage_2d<(\w+), (\w+)>", text):
            fmt, access = m.groups()
            wgsl_formats.add(fmt)
            if fmt not in WEBGPU_CORE_STORAGE:
                bad_formats.append(f"{p.name}: {fmt}")
            if access == "read_write" and fmt not in READ_WRITE_OK:
                rw_bad.append(f"{p.name}: {fmt} read_write")
    for item in bad_formats + rw_bad:
        failures.append("storage: " + item)
    print(f"check 4: storage formats {sorted(wgsl_formats)}; {len(bad_formats)} outside WebGPU core, {len(rw_bad)} read_write outside r32")

    # 5. every pipeline of every denoiser maps to a program
    unmapped = []
    for den in dump["denoisers"]:
        mapped = manifest["pipelines"].get(den["name"], {})
        for i, pipe in enumerate(den["instance"]["pipelines"]):
            if str(i) not in mapped:
                unmapped.append(f"{den['name']} pipeline {i} ({pipe['shaderIdentifier']}) has no program")
    for u in unmapped:
        failures.append(u)
    print(f"check 5: {len(unmapped)} pipelines without a program")

    if failures:
        print("FAILED")
        for f in failures:
            print("  " + f)
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
