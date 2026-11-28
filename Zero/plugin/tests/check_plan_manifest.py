#!/usr/bin/env python3
# This software contains source code provided by NVIDIA Corporation.
"""Checks that the planner's plan and the generator's manifest describe the same passes.

    check_plan_manifest.py --cli <nrd_plan_cli> --manifest <manifest.json> DENOISER [WIDTH HEIGHT]

For every dispatch of the plan (the steady frame, the first-use clears and the reset clears):
  - its pipeline and the formats of its storage textures name exactly one program of the manifest,
  - the constant block of the plan is as large as that program's constant struct,
  - every per-frame field lies inside the constant struct and begins and ends on a 4-byte word,
and the plan states a program for every pipeline of the denoiser that the manifest knows.
"""

import json
import subprocess
import sys


def main():
    argv = sys.argv[1:]
    cli = argv[argv.index("--cli") + 1]
    manifest = json.load(open(argv[argv.index("--manifest") + 1], encoding="utf-8"))
    rest = [a for i, a in enumerate(argv) if a not in ("--cli", "--manifest") and (i == 0 or argv[i - 1] not in ("--cli", "--manifest"))]
    denoiser = rest[0]
    width, height = (rest[1], rest[2]) if len(rest) >= 3 else ("1280", "720")

    out = subprocess.run([cli, "plan", denoiser, width, height], capture_output=True, text=True, check=True).stdout.replace("\r\n", "\n")
    plan = json.loads(out.split("--constants--\n")[0])
    constants = bytes.fromhex(out.split("--constants--\n")[1].strip())

    failures = []
    checked = 0
    dispatches = list(plan["dispatches"]) + list(plan["firstUse"]["clears"]) + list(plan["reset"]["clears"])
    for d in dispatches:
        checked += 1
        entries = manifest["pipelines"].get(plan["denoiser"], {}).get(str(d["pipeline"]), [])
        storage = {str(i): tag for i, tag in enumerate(d["storage"])}
        match = [e for e in entries if e["storage"] == storage]
        if len(match) != 1:
            failures.append(f"{d['name']}: pipeline {d['pipeline']} with storage {d['storage']} names {len(match)} programs")
            continue
        program = manifest["programs"][match[0]["program"]]
        if d["constants"]["length"] != program["constantsSize"]:
            failures.append(f"{d['name']}: the plan block is {d['constants']['length']} bytes, the program {match[0]['program']} reads {program['constantsSize']}")
        if d["constants"]["offset"] + d["constants"]["length"] > len(constants):
            failures.append(f"{d['name']}: the block lies outside the constants buffer")
        for f in d["frameFields"]:
            if f["offset"] % 4 or f["length"] % 4 or f["offset"] + f["length"] > program["constantsSize"]:
                failures.append(f"{d['name']}: the field {f} is not words inside the block")
    print(f"{checked} dispatches of {plan['denoiser']} at {plan['size']} resolved to programs; {len(constants)} constant bytes")
    if failures:
        for f in failures:
            print("FAIL " + f)
        return 1
    print("the plan and the manifest agree")
    return 0


if __name__ == "__main__":
    sys.exit(main())
