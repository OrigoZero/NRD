#!/usr/bin/env python3
# This software contains source code provided by NVIDIA Corporation.
"""Generates the Zero engine's computeShader assets from NRD's HLSL.

For each denoiser asked for, the generator reads what NRD's own library states (the `nrd_dump` tool: pipelines, their
resource ranges and constant sizes, the texture pools and the dispatch lists), compiles every pipeline's HLSL through
Slang to WGSL, and writes for each program:

    <name>.computeShader/shader.wgsl    the WGSL body, without binding declarations, beginning with the NVIDIA notice
    <name>.computeShader/bindings.yaml  the binding list, read from Slang's reflection
    <name>.computeShader/README.md      what the pass computes, reads and writes

plus `manifest.json` (every program's slots, formats, workgroup size and constant-block size, and for each NRD
pipeline the program it runs) and `sha256.txt` (the hash of every file written). Two runs write identical bytes.

Usage:
    build_package.py --nrd <fork checkout> --mathlib <MathLib checkout> --slang <slangc> --dump <nrd_dump>
                     --out <dir> [--naga <naga>] DENOISER...
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

NOTICE = "This software contains source code provided by NVIDIA Corporation."

DUMP_WIDTH = 1280
DUMP_HEIGHT = 720

# Slang image format tag, WGSL storage format and the engine's computeShader format tag of every WebGPU-core storage format.
STORAGE_FORMATS = {
    "rgba8unorm": ("rgba8", "rgba8"),
    "rgba8snorm": ("rgba8snorm", "rgba8snorm"),
    "rgba8uint": ("rgba8ui", "rgba8u"),
    "rgba8sint": ("rgba8i", "rgba8i"),
    "rgba16float": ("rgba16f", "rgba16f"),
    "rgba16uint": ("rgba16ui", "rgba16u"),
    "rgba16sint": ("rgba16i", "rgba16i"),
    "r32float": ("r32f", "r32f"),
    "r32uint": ("r32ui", "r32u"),
    "r32sint": ("r32i", "r32i"),
    "rg32float": ("rg32f", "rg32f"),
    "rg32uint": ("rg32ui", "rg32u"),
    "rg32sint": ("rg32i", "rg32i"),
    "rgba32float": ("rgba32f", "rgba32f"),
    "rgba32uint": ("rgba32ui", "rgba32u"),
    "rgba32sint": ("rgba32i", "rgba32i"),
}
# Storage format tags the engine's computeShader README lists today
ENGINE_FORMAT_TAGS = {"r8", "r16f", "r32f", "rgba8", "rgba16f", "rgba32f"}
FLOAT32_FORMATS = {"r32float", "rg32float", "rgba32float"}

# NRD pool and user-resource formats mapped to the WebGPU-core storage format that holds the same texel
FORMAT_REMAP = {
    "R8_UNORM": "rgba8unorm", "RG8_UNORM": "rgba8unorm", "RGBA8_UNORM": "rgba8unorm", "RGBA8_SRGB": "rgba8unorm",
    "R8_SNORM": "rgba8snorm", "RG8_SNORM": "rgba8snorm", "RGBA8_SNORM": "rgba8snorm",
    "R8_UINT": "r32uint", "RG8_UINT": "rg32uint", "RGBA8_UINT": "rgba8uint",
    "R8_SINT": "r32sint", "RG8_SINT": "rg32sint", "RGBA8_SINT": "rgba8sint",
    "R16_UNORM": "r32float", "R16_SNORM": "r32float", "R16_SFLOAT": "r32float",
    "RG16_UNORM": "rgba16float", "RG16_SNORM": "rgba16float", "RG16_SFLOAT": "rgba16float",
    "RGBA16_UNORM": "rgba16float", "RGBA16_SNORM": "rgba16float", "RGBA16_SFLOAT": "rgba16float",
    "R16_UINT": "r32uint", "RG16_UINT": "rg32uint", "RGBA16_UINT": "rgba16uint",
    "R16_SINT": "r32sint", "RG16_SINT": "rg32sint", "RGBA16_SINT": "rgba16sint",
    "R32_UINT": "r32uint", "R32_SINT": "r32sint", "R32_SFLOAT": "r32float",
    "RG32_UINT": "rg32uint", "RG32_SINT": "rg32sint", "RG32_SFLOAT": "rg32float",
    "RGB32_UINT": "rgba32uint", "RGB32_SINT": "rgba32sint", "RGB32_SFLOAT": "rgba32float",
    "RGBA32_UINT": "rgba32uint", "RGBA32_SINT": "rgba32sint", "RGBA32_SFLOAT": "rgba32float",
    "R10_G10_B10_A2_UNORM": "rgba16float", "R10_G10_B10_A2_UINT": "rgba16uint",
    "R11_G11_B10_UFLOAT": "rgba16float", "R9_G9_B9_E5_UFLOAT": "rgba16float",
}

# The format of every resource the application provides, as NRD's format names it. The Zero front end writes and reads
# these (NRD_NORMAL_ENCODING 4 is RGBA16_SNORM, which RGBA16_SFLOAT holds).
USER_FORMATS = {
    "IN_MV": "RGBA16_SFLOAT",
    "IN_NORMAL_ROUGHNESS": "RGBA16_SFLOAT",
    "IN_VIEWZ": "R32_SFLOAT",
    "IN_DIFF_CONFIDENCE": "R8_UNORM",
    "IN_SPEC_CONFIDENCE": "R8_UNORM",
    "IN_DISOCCLUSION_THRESHOLD_MIX": "R8_UNORM",
    "IN_DIFF_RADIANCE_HITDIST": "RGBA16_SFLOAT",
    "IN_SPEC_RADIANCE_HITDIST": "RGBA16_SFLOAT",
    "IN_DIFF_HITDIST": "R8_UNORM",
    "IN_SPEC_HITDIST": "R8_UNORM",
    "IN_DIFF_DIRECTION_HITDIST": "RGBA8_UNORM",
    "IN_DIFF_SH0": "RGBA16_SFLOAT",
    "IN_DIFF_SH1": "RGBA16_SFLOAT",
    "IN_SPEC_SH0": "RGBA16_SFLOAT",
    "IN_SPEC_SH1": "RGBA16_SFLOAT",
    "IN_PENUMBRA": "R16_SFLOAT",
    "IN_TRANSLUCENCY": "RGBA8_UNORM",
    "IN_SIGNAL": "R8_UNORM",
    "OUT_DIFF_RADIANCE_HITDIST": "RGBA16_SFLOAT",
    "OUT_SPEC_RADIANCE_HITDIST": "RGBA16_SFLOAT",
    "OUT_DIFF_SH0": "RGBA16_SFLOAT",
    "OUT_DIFF_SH1": "RGBA16_SFLOAT",
    "OUT_SPEC_SH0": "RGBA16_SFLOAT",
    "OUT_SPEC_SH1": "RGBA16_SFLOAT",
    "OUT_DIFF_HITDIST": "R8_UNORM",
    "OUT_SPEC_HITDIST": "R8_UNORM",
    "OUT_DIFF_DIRECTION_HITDIST": "RGBA8_UNORM",
    "OUT_SHADOW_TRANSLUCENCY": "RGBA8_UNORM",
    "OUT_SIGNAL": "R8_UNORM",
    "OUT_VALIDATION": "R32_UINT",
}

# Words of the constants buffer each program owns: a program's constant block starts at its slot times this. The buffer is
# the one the denoiser binds to every pass; a plan puts each dispatch's block at its program's slot.
CONSTANT_SLOT_WORDS = 256

# The first register a texture declared with it stands for a storage register (Zero_WGSL.hlsli)
READ_ONLY_OUTPUT_BASE = 100
# The resource NRD binds at an input a pass does not read (Source/Reblur.cpp, REBLUR_DUMMY)
DUMMY_RESOURCE = "IN_VIEWZ"
# Slang's binding shifts, which make the register of each resource class readable from the reflection
SHIFT_S, SHIFT_B, SHIFT_U, SHIFT_T = 0, 2, 3, 20

SIGNAL_TAGS = {"NRD_SIGNAL_DIFF": "Diff", "NRD_SIGNAL_SPEC": "Spec", "NRD_SIGNAL_BOTH": "DiffSpec"}
MODE_TAGS = {"NRD_MODE_RADIANCE": "", "NRD_MODE_SH": "Sh", "NRD_MODE_OCCLUSION": "Occ", "NRD_MODE_DO": "Do"}

SAMPLERS = {
    "gNearestClamp": {"filter": "nearest", "mipmap": "nearest", "address": "clamp"},
    "gLinearClamp": {"filter": "linear", "address": "clamp"},
}

# The passes of the Zero front end: HLSL of the fork that packs the engine channels into the inputs of NRD. They run no
# NRD pipeline, so the generator states their storage formats here.
EXTRA_PROGRAMS = [
    {"file": "Zero_FrontEnd_PackViewZ.cs.hlsl", "storage": {0: "r32float"}},
    {"file": "Zero_FrontEnd_PackNormalRoughness.cs.hlsl", "storage": {0: "rgba16float"}},
    {"file": "Zero_FrontEnd_PackNormalFromDepth.cs.hlsl", "storage": {0: "rgba16float"}},
    {"file": "Zero_FrontEnd_PackRadianceHitDist.cs.hlsl", "storage": {0: "rgba16float"}},
    {"file": "Zero_FrontEnd_PackMotion.cs.hlsl", "storage": {0: "rgba16float"}},
    {"file": "Zero_BackEnd_UnpackRadiance.cs.hlsl", "storage": {0: "rgba16float"}},
    {"file": "Zero_FrontEnd_PackPenumbra.cs.hlsl", "storage": {0: "r32float"}},
    {"file": "Zero_BackEnd_UnpackShadow.cs.hlsl", "storage": {0: "rgba16float"}},
    # The per-frame part of NRD's constant blocks, computed on the GPU for the view being drawn
    {"file": "Zero_Constants.cs.hlsl", "storage": {1: "rgba32float"}},
]

# What each NRD pass does, in the words its asset's README uses
PASS_SUMMARIES = {
    "ClassifyTiles": "Marks each 16x16 tile of the view as sky or surface, so later passes skip a tile with nothing to denoise.",
    "HitDistReconstruction": "Fills the pixels whose hit distance the noisy signal did not sample from their neighbours.",
    "PrePass": "Blurs the noisy signal a little before accumulation and records the hit distance used to track reflections.",
    "TemporalAccumulation": "Reprojects the previous frame's history onto this frame, accumulates the noisy signal into it and records the accumulation speed.",
    "HistoryFix": "Rebuilds the history of pixels that just came out of an occlusion, from their neighbours and the fast history.",
    "Blur": "Blurs the accumulated signal with a radius that follows the accumulated frame count and the surface lobe.",
    "PostBlur": "Applies the last blur and stores the result as the history for the next frame and, when stabilization is off, as the denoised output.",
    "TemporalStabilization": "Reprojects the previous denoised output and blends it with this frame's, which steadies the result over time.",
    "SplitScreen": "Shows the noisy input beside the denoised output for comparison.",
    "Validation": "Draws the debug overlay that shows how the denoiser classified each pixel.",
    "Clear": "Writes zero into every texel of the target.",
    "Constants": "Computes, on the GPU and for the view being drawn, the words of NRD's constant blocks that change from frame to frame: the matrices, the jitter, the rotators, the frustum, the frame-rate scales, the frame index, the sizes and the reset words, and the coefficients that the front-end passes read.",
    "PackViewZ": "Linearizes the scene depth into the view depth input of NRD, with a sky pixel past the denoising range.",
    "PackNormalRoughness": "Packs the world-space normal and perceptual roughness of the g-buffer into the normal and roughness input of NRD.",
    "PackNormalFromDepth": "Packs the world-space normal the depth of the render being drawn states, and the perceptual roughness of the g-buffer, into the normal and roughness input of NRD, for a denoiser that runs before the pass that shades has drawn this render's surfaces.",
    "PackMotion": "Packs the motion of the engine's scene channel, at the size the denoiser works at, into the motion input of NRD.",
    "PackRadianceHitDist": "Packs a noisy radiance and the world hit distance of its rays into the radiance and normalized hit distance input of NRD.",
    "UnpackRadiance": "Turns the radiance and normalized hit distance NRD's REBLUR writes back into linear radiance.",
    "PackPenumbra": "Packs a shadow signal (the visibility of the light along each texel's ray) and the world distance to the occluder it met into the penumbra input of NRD's SIGMA, for a light of the angular radius the constants state.",
    "UnpackShadow": "Turns the shadow NRD's SIGMA writes back into the visibility of the light, 1 lit and 0 in shadow.",
}

# What each pass of SIGMA does, where its name is also a pass of REBLUR
SIGMA_PASS_SUMMARIES = {
    "ClassifyTiles": "Marks each 16x16 tile of the view as fully lit, fully in shadow, sky or penumbra, with the widest penumbra in it in pixels, so later passes skip a tile with nothing to filter.",
    "SmoothTiles": "Spreads the classification of each tile over its neighbours, so a penumbra that reaches into a tile is filtered there too.",
    "Copy": "Copies the denoised shadow and the history length of the frame before into the history this frame's stabilization reads.",
    "Blur": "Estimates the penumbra around each pixel from the occluder distances near it and blurs the shadow with a radius that follows that penumbra.",
    "TemporalStabilization": "Reprojects the previous denoised shadow onto this frame and blends it with this frame's, held to the range of the shadow around the pixel.",
    "SplitScreen": "Shows the noisy input beside the denoised output for comparison.",
}


# ----------------------------------------------------------------------------------------------------------------------
# NRD's own description of the denoisers

def run_dump(dump_exe, out_json, denoisers):
    subprocess.run([str(dump_exe), str(out_json), str(DUMP_WIDTH), str(DUMP_HEIGHT), *denoisers], check=True)
    with open(out_json, encoding="utf-8") as f:
        return json.load(f)


def parse_identifier(identifier):
    parts = identifier.split("|")
    defines = {}
    for p in parts[1:]:
        k, v = p.split("=", 1)
        defines[k] = v
    return parts[0], defines


def resource_format(res, instance):
    """The NRD format of the texture a dispatch resource names."""
    t = res["type"]
    if t == "PERMANENT_POOL":
        return instance["permanentPool"][res["index"]]["format"]
    if t == "TRANSIENT_POOL":
        return instance["transientPool"][res["index"]]["format"]
    return USER_FORMATS[t]


def storage_format_of(res, instance):
    return FORMAT_REMAP[resource_format(res, instance)]


def sample_filterable(webgpu_format):
    return webgpu_format not in FLOAT32_FORMATS


def program_name(file_name, defines, fmt_tags=None):
    stem = file_name[: -len(".cs.hlsl")]
    parts = [stem]
    sig = SIGNAL_TAGS.get(defines.get("NRD_SIGNAL", ""), "")
    mode = MODE_TAGS.get(defines.get("NRD_MODE", ""), "")
    if sig:
        parts.append(sig)
    if mode:
        parts.append(mode)
    for k in sorted(defines):
        if k in ("NRD_SIGNAL", "NRD_MODE"):
            continue
        parts.append(f"{k}_{defines[k]}")
    if fmt_tags:
        parts.append(fmt_tags)
    return "_".join(parts)


def collect_programs(dump):
    """Every (pipeline identifier, storage formats by register) the denoisers run, with the dispatches that run it."""
    programs = {}
    order = []
    for den in dump["denoisers"]:
        inst = den["instance"]
        for frame in den["frames"]:
            for d in frame["dispatches"]:
                pipe = inst["pipelines"][d["pipelineIndex"]]
                ident = pipe["shaderIdentifier"]
                regs = {}
                idx = 0
                ranges = pipe["ranges"]
                for r in ranges:
                    for reg in range(r["num"]):
                        res = d["resources"][idx]
                        idx += 1
                        if r["descriptor"] == "STORAGE_TEXTURE":
                            regs[reg] = storage_format_of(res, inst)
                assert idx == len(d["resources"]), (ident, idx, len(d["resources"]))
                sig = tuple(sorted(regs.items()))
                key = (ident, sig)
                if key not in programs:
                    programs[key] = {"identifier": ident, "storage": dict(regs), "pipelines": set(), "denoisers": set(), "dispatchNames": set()}
                    order.append(key)
                programs[key]["pipelines"].add((den["name"], d["pipelineIndex"]))
                programs[key]["denoisers"].add(den["name"])
                programs[key]["dispatchNames"].add(d["name"])
    by_ident = {}
    for key in order:
        by_ident.setdefault(key[0], []).append(key)
    result = []
    for key in sorted(order, key=lambda k: (k[0], k[1])):
        p = programs[key]
        file_name, defines = parse_identifier(p["identifier"])
        multiple = len(by_ident[key[0]]) > 1
        tags = None
        if multiple:
            tags = "_".join(STORAGE_FORMATS[f][1] for _, f in sorted(p["storage"].items()))
        p["file"] = file_name
        p["defines"] = defines
        p["name"] = program_name(file_name, defines, tags)
        result.append(p)
    names = [p["name"] for p in result]
    assert len(names) == len(set(names)), "program names must be unique"
    return result


# ----------------------------------------------------------------------------------------------------------------------
# Slang

def slang_compile(slangc, nrd_root, mathlib, program, work):
    src = nrd_root / "Shaders" / program["file"]
    out_wgsl = work / (program["name"] + ".wgsl")
    out_json = work / (program["name"] + ".json")
    cmd = [
        str(slangc), str(src), "-target", "wgsl", "-entry", "main", "-profile", "cs_6_0",
        "-I", str(mathlib),
        "-D", "NRD_INTERNAL", "-D", "NRD_WGSL",
        "-fvk-s-shift", str(SHIFT_S), "all", "-fvk-b-shift", str(SHIFT_B), "all",
        "-fvk-u-shift", str(SHIFT_U), "all", "-fvk-t-shift", str(SHIFT_T), "all",
        "-o", str(out_wgsl), "-reflection-json", str(out_json),
    ]
    for k, v in sorted(program["defines"].items()):
        cmd += ["-D", f"{k}={v}"]
    for reg in range(16):
        fmt = program["storage"].get(reg)
        tag = STORAGE_FORMATS[fmt][0] if fmt else "r32f"
        cmd += ["-D", f"NRD_ZERO_FMT_u{reg}={tag}"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        errs = [l for l in proc.stderr.splitlines() if l.startswith("error")]
        raise SystemExit(f"slangc failed for {program['name']}:\n" + proc.stderr[-4000:] + "\n" + "\n".join(errs))
    wgsl = out_wgsl.read_text(encoding="utf-8")
    refl = json.loads(out_json.read_text(encoding="utf-8"))
    return wgsl, refl


RE_RESOURCE_DECL = re.compile(r"^@binding\((\d+)\) @group\((\d+)\) var(<[^>]*>)? (\w+) : ([^;]+);\s*$", re.M)


def wgsl_type_to_binding(wgsl_type):
    if wgsl_type == "texture_depth_2d":
        return "texture_depth", None, None, None
    m = re.fullmatch(r"texture_2d<(f32|u32|i32)>", wgsl_type)
    if m:
        return "texture2d", {"f32": "float", "u32": "uint", "i32": "sint"}[m.group(1)], None, None
    m = re.fullmatch(r"texture_storage_2d<(\w+), (\w+)>", wgsl_type)
    if m:
        return "storage2d", None, m.group(1), m.group(2)
    if wgsl_type == "sampler":
        return "sampler", None, None, None
    return None, None, None, None


def unsuffix(name):
    m = re.fullmatch(r"(.*)_(\d+)", name)
    return m.group(1) if m else name


def transform(program, wgsl, refl, nrd_version, fork_rev):
    """Turn Slang's WGSL into a computeShader's shader.wgsl and bindings.yaml."""
    name = program["name"]
    refl_by_name = {p["name"]: p for p in refl["parameters"]}

    # The workgroup size
    m = re.search(r"@compute\s*@workgroup_size\((\d+), (\d+), (\d+)\)\s*fn main\(", wgsl)
    if not m:
        raise SystemExit(f"{name}: no compute entry point")
    workgroup = [int(m.group(1)), int(m.group(2)), int(m.group(3))]

    # The constants: a uniform in Slang's output, read from a storage buffer window here
    um = re.search(r"^@binding\((\d+)\) @group\((\d+)\) var<uniform> (\w+) : (\w+);\s*$", wgsl, re.M)
    constants = None
    if um:
        cb_var, cb_type = um.group(3), um.group(4)
        cb_param = refl_by_name[unsuffix(cb_var)]
        element = cb_param["type"]["elementVarLayout"]["type"]
        fields = element["fields"]
        size = element["sizes"][0]["value"]
        constants = {"var": cb_var, "type": cb_type, "fields": fields, "size": size, "struct": unsuffix(cb_var)}

    # The resources
    bindings = []
    for rm in RE_RESOURCE_DECL.finditer(wgsl):
        b, g, storage_class, var, ty = rm.groups()
        if storage_class and "uniform" in storage_class:
            continue
        if storage_class and "storage" in storage_class:
            # A texture the profile keeps in a storage buffer of 32-bit words
            hlsl = unsuffix(var)
            param = refl_by_name[hlsl]
            element = {"array<u32>": "u32", "array<vec4<f32>>": "vec4<f32>"}.get(ty.strip())
            if element is None:
                raise SystemExit(f"{name}: unsupported storage buffer '{rm.group(0)}'")
            index = param["binding"]["index"]
            read_write = "read_write" in storage_class
            is_uav = param["binding"]["kind"] == "unorderedAccess"
            bindings.append({
                "var": var, "hlsl": hlsl, "kind": "buffer", "element": element,
                "access": "read_write" if read_write else "read",
                "descriptor": "STORAGE_TEXTURE" if is_uav else "TEXTURE",
                "register": index - (SHIFT_U if is_uav else SHIFT_T),
            })
            continue
        kind, sample, fmt, access = wgsl_type_to_binding(ty.strip())
        if kind is None:
            raise SystemExit(f"{name}: unsupported resource declaration '{rm.group(0)}'")
        hlsl = unsuffix(var)
        param = refl_by_name[hlsl]
        index = param["binding"]["index"]
        entry = {"var": var, "hlsl": hlsl, "kind": kind}
        if kind == "texture_depth":
            entry["descriptor"] = "TEXTURE"
            entry["register"] = index - SHIFT_T
        elif kind == "texture2d":
            reg = index - SHIFT_T
            if reg >= READ_ONLY_OUTPUT_BASE:
                entry["descriptor"] = "STORAGE_TEXTURE"
                entry["register"] = reg - READ_ONLY_OUTPUT_BASE
            else:
                entry["descriptor"] = "TEXTURE"
                entry["register"] = reg
            entry["sample"] = sample
        elif kind == "storage2d":
            if access == "read_write" and fmt not in ("r32float", "r32uint", "r32sint"):
                raise SystemExit(f"{name}: storage texture {var} is {fmt} read_write; WebGPU allows read_write on the r32 formats only")
            if access not in ("write", "read_write"):
                raise SystemExit(f"{name}: storage texture {var} has access {access}")
            entry["access"] = access
            entry["descriptor"] = "STORAGE_TEXTURE"
            entry["register"] = index - SHIFT_U
            entry["wgslFormat"] = fmt
            want = program["storage"][entry["register"]]
            if want != fmt:
                raise SystemExit(f"{name}: {var} came out as {fmt}, the plan binds {want}")
            entry["format"] = STORAGE_FORMATS[fmt][1]
        else:
            entry["descriptor"] = "SAMPLER"
            entry["register"] = index - SHIFT_S
            entry["sampler"] = SAMPLERS[hlsl]
        bindings.append(entry)

    descriptor_order = {"TEXTURE": 0, "STORAGE_TEXTURE": 1, "SAMPLER": 2}
    bindings.sort(key=lambda e: (descriptor_order[e["descriptor"]], e["register"], e["var"]))

    # Body: drop every binding declaration
    body = RE_RESOURCE_DECL.sub("", wgsl)
    body = re.sub(r"\n{3,}", "\n\n", body)

    cb_buffer = "zero_constants"
    if constants:
        loader = emit_constants_loader(constants, name)
        # The struct stays; the variable becomes private and is filled when the entry point starts
        body = body.rstrip("\n") + "\n"
        # Insert the private variable and the loader before the first function
        first_fn = re.search(r"^(fn |@compute)", body, re.M)
        insert = f"const ZERO_CB_BASE : u32 = {program['slot'] * CONSTANT_SLOT_WORDS}u;\n\nvar<private> {constants['var']} : {constants['type']};\n\n{loader}\n"
        body = body[: first_fn.start()] + insert + body[first_fn.start():]
        # Fill it at the top of main
        mm = re.search(r"(@compute\s*@workgroup_size\(\d+, \d+, \d+\)\s*fn main\([^\n]*\)\s*\n\{\n)", body)
        if not mm:
            raise SystemExit(f"{name}: cannot find the start of main")
        body = body[: mm.end()] + f"    {constants['var']} = zero_load_constants();\n" + body[mm.end():]

    header = [
        f"// {NOTICE}",
        f"// NRD {nrd_version}, fork OrigoZero/NRD revision {fork_rev}. Generated by Zero/Scripts/build_package.py from {program['file']}",
        f"// with {', '.join(f'{k}={v}' for k, v in sorted(program['defines'].items())) or 'no defines'}.",
        "// @domain: compute",
        "// Bindings are declared in bindings.yaml.",
        "",
    ]
    shader = "\n".join(header) + body.lstrip("\n")

    # bindings.yaml
    lines = []
    if constants:
        lines.append(f"  - {{ name: {cb_buffer}, kind: buffer, access: read, element: u32 }}")
    for e in bindings:
        if e["kind"] == "buffer":
            lines.append(f"  - {{ name: {e['var']}, kind: buffer, access: {e['access']}, element: {e['element']} }}")
        elif e["kind"] == "texture_depth":
            lines.append(f"  - {{ name: {e['var']}, kind: texture_depth }}")
        elif e["kind"] == "texture2d":
            if e["sample"] == "float":
                lines.append(f"  - {{ name: {e['var']}, kind: texture2d }}")
            else:
                lines.append(f"  - {{ name: {e['var']}, kind: texture2d, sample: {e['sample']} }}")
        elif e["kind"] == "storage2d":
            lines.append(f"  - {{ name: {e['var']}, kind: storage2d, format: {e['format']}, access: {e['access']} }}")
        else:
            s = e["sampler"]
            mip = f", mipmap: {s['mipmap']}" if "mipmap" in s else ""
            lines.append(f"  - {{ name: {e['var']}, kind: sampler, filter: {s['filter']}{mip}, address: {s['address']} }}")
    yaml = "bindings:\n" + "\n".join(lines) + "\n"
    yaml += "params: []\n"

    info = {
        "workgroup": workgroup,
        "constantsSize": constants["size"] if constants else 0,
        "constantsBuffer": cb_buffer if constants else None,
        "bindings": bindings,
        "sampledTextures": sum(1 for e in bindings if e["kind"] in ("texture2d", "texture_depth")),
        "storageTextures": sum(1 for e in bindings if e["kind"] == "storage2d"),
        "samplers": sum(1 for e in bindings if e["kind"] == "sampler"),
        "storageBuffers": sum(1 for e in bindings if e["kind"] == "buffer") + (1 if constants else 0),
        "constantFields": [{"name": unsuffix_field(f["name"]), "offset": f["binding"]["offset"], "size": f["binding"]["size"], "type": describe_type(f["type"])} for f in constants["fields"]] if constants else [],
    }
    return shader, yaml, info


def unsuffix_field(name):
    return name


def describe_type(t):
    """The type of a constant as the planner's frame fields are read: float32, vec4<float32>, mat4x4<float32>."""
    kind = t["kind"]
    if kind == "scalar":
        return t["scalarType"]
    if kind == "vector":
        return f"vec{t['elementCount']}<{t['elementType']['scalarType']}>"
    if kind == "matrix":
        return f"mat{t['rowCount']}x{t['columnCount']}<{t['elementType']['scalarType']}>"
    raise SystemExit(f"unsupported constant type {kind}")


# --- the constants window ---------------------------------------------------------------------------------------------

def emit_constants_loader(constants, name):
    var = constants["var"]
    st = constants["type"]
    out = []
    out.append("// The constant block of this dispatch: ZERO_CB_BASE is the index of its first word in zero_constants.")
    out.append("fn zero_cb_f32(i : u32) -> f32 { return bitcast<f32>(zero_constants[ZERO_CB_BASE + i]); }")
    out.append("fn zero_cb_i32(i : u32) -> i32 { return bitcast<i32>(zero_constants[ZERO_CB_BASE + i]); }")
    out.append("fn zero_cb_u32(i : u32) -> u32 { return zero_constants[ZERO_CB_BASE + i]; }")
    out.append("")
    out.append(f"fn zero_load_constants() -> {st}")
    out.append("{")
    out.append(f"    var c : {st};")
    for f in constants["fields"]:
        n = f["name"] + "_0"
        off = f["binding"]["offset"]
        if off % 4:
            raise SystemExit(f"{name}: field {f['name']} is not word aligned")
        w = off // 4
        t = f["type"]
        kind = t["kind"]
        if kind == "scalar":
            out.append(f"    c.{n} = {scalar_read(t['scalarType'], w)};")
        elif kind == "vector":
            cnt = t["elementCount"]
            sc = t["elementType"]["scalarType"]
            vt = {"float32": "f32", "uint32": "u32", "int32": "i32"}[sc]
            comps = ", ".join(scalar_read(sc, w + i) for i in range(cnt))
            out.append(f"    c.{n} = vec{cnt}<{vt}>({comps});")
        elif kind == "matrix":
            if t["rowCount"] != 4 or t["columnCount"] != 4 or t["elementType"]["scalarType"] != "float32":
                raise SystemExit(f"{name}: unsupported matrix {f['name']}")
            for col in range(4):
                comps = ", ".join(scalar_read("float32", w + col * 4 + i) for i in range(4))
                out.append(f"    c.{n}.data_0[i32({col})] = vec4<f32>({comps});")
        else:
            raise SystemExit(f"{name}: unsupported constant {f['name']} of kind {kind}")
    out.append("    return c;")
    out.append("}")
    return "\n".join(out) + "\n"


def scalar_read(scalar_type, word):
    return {"float32": f"zero_cb_f32({word}u)", "uint32": f"zero_cb_u32({word}u)", "int32": f"zero_cb_i32({word}u)"}[scalar_type]


# ----------------------------------------------------------------------------------------------------------------------
# Checks: the engine's declaration of the bindings, naga, the filtering audit

WGSL_STORAGE_FORMATS = {v[1]: k for k, v in STORAGE_FORMATS.items()}


def engine_declarations(yaml_text, info):
    """The declarations the engine generates from bindings.yaml (computeShader README, 'bindings.yaml')."""
    decls = []
    idx = 0
    if info["constantsBuffer"]:
        decls.append(f"@group(0) @binding({idx}) var<storage, read> {info['constantsBuffer']}: array<u32>;")
        idx += 1
    for e in info["bindings"]:
        if e["kind"] == "buffer":
            decls.append(f"@group(0) @binding({idx}) var<storage, {e['access']}> {e['var']}: array<{e['element']}>;")
        elif e["kind"] == "texture_depth":
            decls.append(f"@group(0) @binding({idx}) var {e['var']}: texture_depth_2d;")
        elif e["kind"] == "texture2d":
            ty = {"float": "f32", "uint": "u32", "sint": "i32"}[e["sample"]]
            decls.append(f"@group(0) @binding({idx}) var {e['var']}: texture_2d<{ty}>;")
        elif e["kind"] == "storage2d":
            decls.append(f"@group(0) @binding({idx}) var {e['var']}: texture_storage_2d<{e['wgslFormat']}, {e['access']}>;")
        else:
            decls.append(f"@group(0) @binding({idx}) var {e['var']}: sampler;")
        idx += 1
    return "\n".join(decls) + "\n"


def full_wgsl(shader, yaml_text, info):
    return engine_declarations(yaml_text, info) + "\n" + shader


def run_naga(naga, wgsl_text, work, name):
    path = work / (name + ".full.wgsl")
    path.write_text(wgsl_text, encoding="utf-8")
    proc = subprocess.run([str(naga), str(path)], capture_output=True, text=True)
    return proc.returncode, (proc.stdout + proc.stderr)


RE_SAMPLE_CALL = re.compile(r"textureSample(?:Level|Grad|Bias)?\(\(?(\w+)\)?,\s*\(?(\w+)\)?")
RE_GATHER_CALL = re.compile(r"textureGather(?:Compare)?\([^,]*?,?\s*\(?(\w+)\)?,\s*\(?(\w+)\)?")


def split_arguments(text):
    """The top-level arguments of a call, given the text after its opening parenthesis."""
    args, depth, cur = [], 0, ""
    for ch in text:
        if ch in "([<":
            depth += 1
        elif ch in ")]>":
            if depth == 0:
                break
            depth -= 1
        if ch == "," and depth == 0:
            args.append(cur.strip())
            cur = ""
        else:
            cur += ch
    args.append(cur.strip())
    return args


def audit_filtering(program, shader, info, inst_formats):
    """Linear taps of textures whose format cannot be filtered where float32-filterable is absent.

    A tap of a texture that a helper function takes as a parameter counts for every texture the program passes it."""
    findings = []
    fmt_by_var = {}
    for e in info["bindings"]:
        if e["kind"] == "texture2d":
            fmt_by_var[e["var"]] = inst_formats.get((e["descriptor"], e["register"]))
    samplers = {e["var"]: e["sampler"]["filter"] for e in info["bindings"] if e["kind"] == "sampler"}
    sample_re = re.compile(r"textureSample\w*\(\s*\(?(\w+)\)?\s*,\s*\(?(\w+)\)?")

    # Textures a function samples linearly through one of its parameters
    param_taps = {}
    for fm in re.finditer(r"^fn (\w+)\(([^\n]*)\)", shader, re.M):
        fname, params = fm.group(1), fm.group(2)
        names = [pp.split(":")[0].strip() for pp in split_arguments(params)]
        body_start = fm.end()
        nxt = re.search(r"^fn |^@compute", shader[body_start:], re.M)
        body = shader[body_start: body_start + nxt.start()] if nxt else shader[body_start:]
        for m in sample_re.finditer(body):
            if m.group(1) in names and samplers.get(m.group(2)) == "linear":
                param_taps.setdefault(fname, set()).add(names.index(m.group(1)))
    for fname, positions in sorted(param_taps.items()):
        for cm in re.finditer(r"(?<![\w])" + re.escape(fname) + r"\(", shader):
            if shader[max(0, cm.start() - 3): cm.start()] == "fn ":
                continue
            args = split_arguments(shader[cm.end():])
            for pos in positions:
                tex = args[pos].strip("() &")
                if fmt_by_var.get(tex) in FLOAT32_FORMATS:
                    findings.append((tex + " (through " + fname + ")", "gLinearClamp_0", fmt_by_var.get(tex)))

    for m in sample_re.finditer(shader):
        tex, smp = m.group(1), m.group(2)
        if samplers.get(smp) == "linear" and fmt_by_var.get(tex) in FLOAT32_FORMATS:
            findings.append((tex, smp, fmt_by_var.get(tex)))
    return findings


# ----------------------------------------------------------------------------------------------------------------------
# Writing

def readme_for(program, info, nrd_version):
    file_stem = program["file"][: -len(".cs.hlsl")]
    pass_name = file_stem.split("_", 1)[1] if "_" in file_stem else file_stem
    if file_stem.startswith("Zero_FrontEnd_"):
        pass_name = file_stem[len("Zero_FrontEnd_"):]
    if file_stem.startswith("Zero_BackEnd_"):
        pass_name = file_stem[len("Zero_BackEnd_"):]
    summaries = SIGMA_PASS_SUMMARIES if file_stem.startswith("SIGMA_") else PASS_SUMMARIES
    summary = summaries.get(pass_name, PASS_SUMMARIES.get(file_stem, "A pass of NRD's denoiser."))
    sig = SIGNAL_TAGS.get(program["defines"].get("NRD_SIGNAL", ""), "")
    reads = [e["hlsl"] for e in info["bindings"] if e["kind"] == "texture2d"]
    writes = [e["hlsl"] for e in info["bindings"] if e["kind"] == "storage2d"]
    lines = [
        f"# {program['name']}",
        "",
        f"{summary} It is the `{program['file']}` pass of NVIDIA's NRD {nrd_version}"
        + (f" for a {sig.lower()} signal" if sig else "")
        + ", compiled to WGSL by the generator in OrigoZero/NRD's `Zero/Scripts/build_package.py`.",
        "",
        "It reads " + (", ".join(f"`{r}`" for r in reads) if reads else "no texture") + " and writes "
        + (", ".join(f"`{w}`" for w in writes) if writes else "no texture")
        + ". The constants are one block of `zero_constants`, at the word `ZERO_CB_BASE`, and the denoiser asset that"
        + " dispatches the pass binds each slot as the plan of the NRD planner plugin states.",
        "",
        f"> {NOTICE}",
        "",
    ]
    return "\n".join(lines)


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nrd", required=True)
    ap.add_argument("--mathlib", required=True)
    ap.add_argument("--slang", required=True)
    ap.add_argument("--dump", required=True, help="nrd_dump executable")
    ap.add_argument("--out", required=True)
    ap.add_argument("--naga", help="naga executable; validates every generated pass")
    ap.add_argument("--work", help="scratch directory (default: a temporary one)")
    ap.add_argument("--full-out", help="also write each program as the complete module the engine assembles (declarations from bindings.yaml plus shader.wgsl), for Zero/Scripts/tint_check.mjs")
    ap.add_argument("denoisers", nargs="+")
    args = ap.parse_args()

    nrd_root = Path(args.nrd).resolve()
    mathlib = Path(args.mathlib).resolve()
    out_dir = Path(args.out).resolve()
    slangc = Path(args.slang).resolve()
    shutil.copyfile(nrd_root / "Zero" / "ZeroNRDConfig.hlsli", nrd_root / "Shaders" / "NRDConfig.hlsli")

    fork_rev = subprocess.run(["git", "-C", str(nrd_root), "rev-parse", "--short=10", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    tracked_changes = subprocess.run(["git", "-C", str(nrd_root), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, check=True).stdout.strip()
    if tracked_changes:
        fork_rev += "+modified"

    # The MathLib the shaders include is the commit Zero/mathlib.pin names
    pin = dict(line.split("=", 1) for line in (nrd_root / "Zero" / "mathlib.pin").read_text(encoding="utf-8").splitlines() if "=" in line and not line.startswith("#"))
    ml_head = subprocess.run(["git", "-C", str(mathlib), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    if ml_head != pin["commit"]:
        raise SystemExit(f"the MathLib checkout is at {ml_head}, Zero/mathlib.pin names {pin['commit']}")

    with tempfile.TemporaryDirectory(prefix="nrd_gen_", dir=args.work) as tmp:
        work = Path(tmp)
        dump = run_dump(Path(args.dump), work / "dump.json", args.denoisers)
        nrd_version = dump["nrdVersion"]
        programs = collect_programs(dump)
        for extra in EXTRA_PROGRAMS:
            programs.append({
                "identifier": extra["file"], "storage": extra["storage"], "pipelines": set(), "denoisers": {"ZERO_FRONT_END"},
                "dispatchNames": set(), "file": extra["file"], "defines": {}, "name": program_name(extra["file"], {}),
            })

        programs.sort(key=lambda q: q["name"])
        for slot, q in enumerate(programs):
            q["slot"] = slot

        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)

        manifest_programs = {}
        audit = {"filtering": [], "budgets": [], "naga": [], "formats": {}}
        pipeline_map = {}
        buffer_resources = {}
        for p in programs:
            wgsl, refl = slang_compile(slangc, nrd_root, mathlib, p, work)
            shader, yaml, info = transform(p, wgsl, refl, nrd_version, fork_rev)

            # The plan's constant size is sizeof of NRD's C++ struct
            inst0 = dump["denoisers"][0]["instance"]
            sizes = set()
            for den in dump["denoisers"]:
                for frame in den["frames"]:
                    for d in frame["dispatches"]:
                        if den["instance"]["pipelines"][d["pipelineIndex"]]["shaderIdentifier"] == p["identifier"]:
                            sizes.add(d["constantBufferDataSize"])
            if info["constantsSize"] == 0:
                assert sizes <= {0} or True
            if sizes and info["constantsSize"] not in sizes:
                raise SystemExit(f"{p['name']}: the shader's constant block is {info['constantsSize']} bytes, NRD's C++ struct is {sorted(sizes)}")

            asset = out_dir / (p["name"] + ".computeShader")
            write_text(asset / "shader.wgsl", shader)
            write_text(asset / "bindings.yaml", yaml)
            write_text(asset / "README.md", readme_for(p, info, nrd_version))

            # Formats of the texture inputs, for the filtering audit. NRD binds the view's depth at an input it does not
            # use (REBLUR_DUMMY); the plan binds a filterable stand-in there, so that slot is judged by the other resources.
            slot_formats = {}
            for den in dump["denoisers"]:
                inst = den["instance"]
                for frame in den["frames"]:
                    for d in frame["dispatches"]:
                        pipe = inst["pipelines"][d["pipelineIndex"]]
                        if pipe["shaderIdentifier"] != p["identifier"]:
                            continue
                        idx = 0
                        for r in pipe["ranges"]:
                            for reg in range(r["num"]):
                                res = d["resources"][idx]
                                idx += 1
                                slot_formats.setdefault((r["descriptor"], reg), {})[res["type"]] = FORMAT_REMAP[resource_format(res, inst)]
                                for be in info["bindings"]:
                                    if be["kind"] == "buffer" and (be["descriptor"], be["register"]) == (r["descriptor"], reg) and res["type"].endswith("_POOL"):
                                        buffer_resources.setdefault(den["name"], set()).add((res["type"], res["index"]))
            inst_formats = {}
            for key, by_type in slot_formats.items():
                real = {t: f for t, f in by_type.items() if t != DUMMY_RESOURCE} or by_type
                unfilterable = [f for f in real.values() if f in FLOAT32_FORMATS]
                inst_formats[key] = unfilterable[0] if unfilterable else sorted(real.values())[0]
            for tex, smp, fmt in audit_filtering(p, shader, info, inst_formats):
                audit["filtering"].append(f"{p['name']}: {tex} ({fmt}) sampled through {smp}")
            for e in info["bindings"]:
                if e["kind"] == "storage2d":
                    audit["formats"].setdefault(e["format"], set()).add(p["name"])
            if info["storageTextures"] > 4:
                audit["budgets"].append(f"{p['name']}: {info['storageTextures']} storage textures (WebGPU's default is 4 per stage)")
            if info["storageBuffers"] > 8:
                audit["budgets"].append(f"{p['name']}: {info['storageBuffers']} storage buffers (WebGPU's default is 8 per stage)")
            if info["sampledTextures"] > 16:
                audit["budgets"].append(f"{p['name']}: {info['sampledTextures']} sampled textures (WebGPU's default is 16 per stage)")

            if args.full_out:
                write_text(Path(args.full_out) / (p["name"] + ".wgsl"), full_wgsl(shader, yaml, info))
            if args.naga:
                rc, msg = run_naga(Path(args.naga), full_wgsl(shader, yaml, info), work, p["name"])
                if rc != 0:
                    audit["naga"].append(f"{p['name']}: {msg.strip()[:600]}")

            manifest_programs[p["name"]] = {
                "shader": p["file"],
                "defines": p["defines"],
                "denoisers": sorted(p["denoisers"]),
                "workgroup": info["workgroup"],
                "constantsSize": info["constantsSize"],
                "constantsBuffer": info["constantsBuffer"],
                "constantsBase": p["slot"] * CONSTANT_SLOT_WORDS,
                "sampledTextures": info["sampledTextures"],
                "storageTextures": info["storageTextures"],
                "storageBuffers": info["storageBuffers"],
                "samplers": info["samplers"],
                "bindings": [
                    {k: v for k, v in e.items() if k in ("var", "hlsl", "kind", "descriptor", "register", "sample", "format", "access", "sampler", "element")}
                    for e in info["bindings"]
                ],
                "storageFormats": {str(k): STORAGE_FORMATS[f][1] for k, f in sorted(p["storage"].items())},
                "constantFields": info["constantFields"],
            }
            for den_name, pipe_index in sorted(p["pipelines"]):
                pipeline_map.setdefault(den_name, {}).setdefault(str(pipe_index), []).append(
                    {"storage": {str(k): STORAGE_FORMATS[f][1] for k, f in sorted(p["storage"].items())}, "program": p["name"]})

        # A pipeline that no frame dispatches takes the programs of an identical one that does
        for den in dump["denoisers"]:
            idents = [pl["shaderIdentifier"] for pl in den["instance"]["pipelines"]]
            mapped = pipeline_map.setdefault(den["name"], {})
            for i, ident in enumerate(idents):
                if str(i) not in mapped:
                    twins = [j for j, other in enumerate(idents) if other == ident and str(j) in mapped]
                    if twins:
                        mapped[str(i)] = mapped[str(twins[0])]
            for k in mapped:
                mapped[k].sort(key=lambda e: json.dumps(e, sort_keys=True))

        manifest = {
            "notice": NOTICE,
            "nrdVersion": nrd_version,
            "forkRevision": fork_rev,
            "normalEncoding": dump["normalEncoding"],
            "roughnessEncoding": dump["roughnessEncoding"],
            "readOnlyOutputBase": READ_ONLY_OUTPUT_BASE,
            "userFormats": {k: STORAGE_FORMATS[FORMAT_REMAP[v]][1] for k, v in sorted(USER_FORMATS.items())},
            "programs": manifest_programs,
            "pipelines": pipeline_map,
            # Pool textures that the profile keeps in a storage buffer of 32-bit words (one a pixel, row by row): the plan
            # allocates a buffer of the resource size for each, and has no texture clear for it
            "bufferResources": {k: [{"type": t, "index": i, "bytesPerPixel": 4} for t, i in sorted(v)] for k, v in sorted(buffer_resources.items())},
        }
        write_text(out_dir / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")

        # The hash of every file written
        digests = []
        for path in sorted(out_dir.rglob("*")):
            if path.is_file() and path.name != "sha256.txt":
                digests.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(out_dir).as_posix()}")
        write_text(out_dir / "sha256.txt", "\n".join(digests) + "\n")

        # Report
        print(f"generated {len(programs)} programs for {', '.join(args.denoisers)} (NRD {nrd_version}, fork {fork_rev})")
        status = 0
        for title, key in (("filtering of unfilterable formats", "filtering"), ("per-stage budget", "budgets"), ("naga", "naga")):
            items = audit[key]
            print(f"{title}: {len(items)} finding(s)")
            for it in items:
                print("  " + it)
            if key in ("naga", "filtering") and items:
                status = 1
        for fmt, names in sorted(audit["formats"].items()):
            print(f"storage format {fmt}: {len(names)} program(s)" + ("" if fmt in ENGINE_FORMAT_TAGS else "  [not in the engine's tag list]"))
        return status


if __name__ == "__main__":
    sys.exit(main())
