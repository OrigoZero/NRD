#!/usr/bin/env python3
# This software contains source code provided by NVIDIA Corporation.
"""Runs the planner's command line natively and as a WebAssembly module (wasm32-wasip1, Node's WASI) on the same requests
and compares the answers byte for byte: the plans and the constant bytes NRD writes for synthetic frames.

    compare_wasm_native.py --native <nrd_plan_cli exe> --wasm <nrd_plan_cli wasm> --node-script <run_wasm.mjs>
"""

import argparse
import math
import subprocess
import sys


def perspective(fov, aspect, near, far):
    f = 1.0 / math.tan(fov * 0.5)
    m = [0.0] * 16
    m[0], m[5], m[10], m[11], m[14] = f / aspect, f, far / (far - near), 1.0, -near * far / (far - near)
    return m


def world_to_view(yaw, tx, ty, tz):
    c, s = math.cos(yaw), math.sin(yaw)
    m = [0.0] * 16
    m[0], m[2], m[5], m[8], m[10] = c, -s, 1.0, s, c
    m[12], m[13], m[14], m[15] = tx, ty, tz, 1.0
    return m


def frames(w, h, count=8):
    out = []
    prev = world_to_view(0, 0, 0, 0)
    prev_proj = perspective(1.0, w / h, 0.1, 1000.0)
    for k in range(count):
        proj = perspective(1.0 + 0.01 * (k // 4), w / h, 0.1, 1000.0)
        view = world_to_view(0.05 * k, 0.1 * k, 0.02 * k * k, 0.2 * k)
        jitter = [0.25 * ((k % 4) - 1.5) / 1.5, 0.25 * (((k + 1) % 4) - 1.5) / 1.5]
        jitter_prev = [0.25 * (((k - 1) % 4) - 1.5) / 1.5, 0.25 * ((k % 4) - 1.5) / 1.5]
        time = 16.6667 if k < 5 else 33.3333
        reset = 1.0 if k == 6 else 0.0
        out += proj + prev_proj + view + prev
        out += jitter + jitter_prev + [time, float(k), reset, float(w), float(h)]
        prev, prev_proj = view, proj
    return out


def run(cmd, stdin=None):
    proc = subprocess.run(cmd, input=stdin, capture_output=True, text=True)
    return proc.returncode, proc.stdout.replace("\r\n", "\n"), proc.stderr.replace("\r\n", "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--native", required=True)
    ap.add_argument("--wasm", required=True)
    ap.add_argument("--node-script", required=True)
    args = ap.parse_args()

    cases = [
        ("plan", "REBLUR_SPECULAR", 1280, 720, []),
        ("plan", "REBLUR_SPECULAR", 1920, 1080, ["maxAccumulatedFrameNum=20", "hitDistanceReconstructionMode=1"]),
        ("plan", "REBLUR_DIFFUSE", 960, 540, []),
        ("plan", "SIGMA_SHADOW", 1280, 720, []),
        ("reference", "REBLUR_SPECULAR", 1280, 720, []),
        ("reference", "REBLUR_SPECULAR", 1920, 1080, ["maxStabilizedFrameNum=0"]),
        ("reference", "REBLUR_DIFFUSE_SPECULAR", 1280, 720, []),
    ]
    failures = 0
    for mode, den, w, h, settings in cases:
        stdin = " ".join(repr(x) for x in frames(w, h)) if mode == "reference" else None
        tail = [mode, den, str(w), str(h), *settings]
        a = run([args.native, *tail], stdin)
        b = run(["node", "--no-warnings", args.node_script, args.wasm, *tail], stdin)
        same = a == b and a[0] == 0
        failures += 0 if same else 1
        constants = a[1].split("--constants--\n")[-1].strip()
        print(f"{'ok  ' if same else 'FAIL'} {mode} {den} {w}x{h} {' '.join(settings)}: {len(a[1])} chars, {len(constants) // 2} constant bytes")
        if not same:
            print("  native exit", a[0], "wasm exit", b[0], b[2][:300])
            for i, (x, y) in enumerate(zip(a[1], b[1])):
                if x != y:
                    print("  first difference at char", i, repr(a[1][max(0, i - 40): i + 40]), "|", repr(b[1][max(0, i - 40): i + 40]))
                    break
    print("all answers identical" if failures == 0 else f"{failures} cases differ")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
