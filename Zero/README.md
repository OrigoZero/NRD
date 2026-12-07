# Zero

This software contains source code provided by NVIDIA Corporation.

What the Zero fork of NRD (OrigoZero/NRD, branch `zero`) adds to the SDK. The SDK is distributed under the
[NVIDIA RTX SDKs LICENSE](../LICENSE.txt).

## Build and generate

| What | How |
|---|---|
| The library as a static archive and the `nrd_dump` tool | `cmake -S Zero -B <build dir> -G Ninja -DZERO_MATHLIB_DIR=<MathLib checkout>` and `cmake --build <build dir>` |
| The planner plugin (`nrd.plugin`) and its tests | `Zero/plugin/README.md` |
| The `computeShader` assets | `python Zero/Scripts/build_package.py --nrd . --mathlib <MathLib> --slang <slangc> --dump <nrd_dump> --out <dir> [--naga <naga>] REBLUR_SPECULAR [REBLUR_DIFFUSE] [SIGMA_SHADOW]` |
| The checks of the output | `python Zero/Scripts/check_package.py ...` (same arguments, plus `--work <dir>`), then `node Zero/Scripts/tint_check.mjs <dir of full modules>` |

The MathLib checkout is the commit `Zero/mathlib.pin` names. The shaders are compiled by Slang 2026.22.1.

## What the generator writes

For each pass NRD runs, a `<name>.computeShader/` folder with `shader.wgsl`, `bindings.yaml` and `README.md`, plus
`manifest.json` (every program's bindings, formats, workgroup size and constant-block size, and the program each NRD
pipeline runs) and `sha256.txt`. Every `shader.wgsl` begins with the NVIDIA notice, the NRD version and the fork
revision it was generated from.

- **Bindings.** `bindings.yaml` lists the constant buffer first, then the sampled textures by NRD register, the storage
  textures by NRD register and the samplers. The manifest names, for each binding, the NRD descriptor type
  (`TEXTURE` or `STORAGE_TEXTURE`) and register, which is how a dispatch's resources (in the order NRD states them)
  reach their slots.
- **Constants.** NRD's constant buffer is a window into one storage buffer of 32-bit words: the shader reads its block
  from `zero_constants` starting at the word `ZERO_CB_BASE`, a constant of the shader: the program's slot of
  `CONSTANT_SLOT_WORDS` (256) words in the buffer, which the manifest states as `constantsBase`.
- **Per-frame words.** `Zero_Constants` (`Shaders/Zero_Constants.cs.hlsl`) writes the words of each block that change from
  frame to frame, on the GPU, for each view; see `Zero/AUDIT.md`. Its binding names are the HLSL names with `_0`.
- **Formats.** Every storage texture is write-only and has the format of the resource NRD binds at that register,
  mapped onto a WebGPU-core storage format (`Zero/AUDIT.md` lists the mapping). `read_write` appears only on `r32uint`.
- **Profile.** The HLSL changes the WebGPU-core profile makes are guarded by `NRD_WGSL` and described in
  `Zero/Shaders/Zero_WGSL.hlsli`; the C++ library is unchanged by them.
