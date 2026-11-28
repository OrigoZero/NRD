# Zero audit

This software contains source code provided by NVIDIA Corporation.

What the generator and its checks found in NRD 4.18.0 (REBLUR_SPECULAR), and what the WebGPU-core profile does about
each. Reproduce with `Zero/Scripts/check_package.py` and `Zero/Scripts/tint_check.mjs` (see `Zero/README.md`).

Validated with: Slang 2026.22.1 (HLSL to WGSL), naga 30.0.1 built from OrigoZero/wgpu at the engine's pin `497780e3`,
and Tint through Dawn's node binding (`webgpu` 0.6.2, D3D12 adapter, default limits): every generated module compiles
and makes a compute pipeline.

## Filtering of formats that are not filterable

A linear tap of a `r32float` texture needs `float32-filterable`, which many phones lack. The generator reads each
program's WGSL, follows every linear `textureSample*` through helper functions to the textures passed to them, and
looks up the format of the resource NRD binds there. **Linear samples of unfilterable formats: 0.**

| Tap | Texture | Format after the remap | What the profile does |
|---|---|---|---|
| `TemporalAccumulation`, motion lookup of the view depth | `gIn_ViewZ` (user, R32_SFLOAT) | `r32float` | `NRD_SAMPLE_LINEAR`: four loads and the sampler's weights, clamp-to-edge |
| `TemporalAccumulation`, virtual motion | `gPrev_SpecHitDistForTracking` (R16_SFLOAT) | `r32float` | the same |
| `TemporalAccumulation`, history confidence | `gIn_SpecConfidence`, `gIn_DiffConfidence` (R8_UNORM) | `rgba8unorm` | the same (every single channel texture takes the manual tap) |
| bicubic history filter (`Common.hlsli`, five taps) | `gHistory_Spec`, `gHistory_SpecLumaStabilized` | `rgba16float`, `r32float` | the same for the single channel texture |
| the stochastic bilinear taps | `gIn_Normal_Roughness`, `gPrev_Normal_Roughness`, `gHistory_Spec` | `rgba16float` | none: filterable |

`textureGather` (7 in REBLUR_SPECULAR) goes through `gNearestClamp`, a non-filtering sampler, which any format allows.

NRD binds the view's depth (`IN_VIEWZ`) at an input a pass does not read (`REBLUR_DUMMY`, `Source/Reblur.cpp`). A shader
that taps such a slot linearly (the confidence inputs) needs a filterable stand-in there; the plan binds one.

## The per-stage budgets

WebGPU's defaults: 4 storage textures, 16 sampled textures, 8 storage buffers, 16 samplers a shader stage. The
manifest states every program's counts:

| Program | sampled textures | storage textures | storage buffers | samplers | constants (bytes) | workgroup |
|---|---|---|---|---|---|---|
| `Clear_FLOAT_0` | 0 | 1 | 1 | 0 | 32 | 16x16x1 |
| `Clear_FLOAT_1_r32f` | 0 | 1 | 1 | 0 | 32 | 16x16x1 |
| `Clear_FLOAT_1_rgba16f` | 0 | 1 | 1 | 0 | 32 | 16x16x1 |
| `Clear_FLOAT_1_rgba8` | 0 | 1 | 1 | 0 | 32 | 16x16x1 |
| `REBLUR_Blur_Spec` | 5 | 2 | 1 | 0 | 896 | 8x16x1 |
| `REBLUR_ClassifyTiles` | 1 | 1 | 1 | 0 | 896 | 8x4x1 |
| `REBLUR_HistoryFix_Spec` | 7 | 2 | 1 | 0 | 896 | 8x16x1 |
| `REBLUR_HitDistReconstruction_Spec_MODE_5X5_0` | 4 | 1 | 1 | 0 | 896 | 8x16x1 |
| `REBLUR_HitDistReconstruction_Spec_MODE_5X5_1` | 4 | 1 | 1 | 0 | 896 | 8x16x1 |
| `REBLUR_PostBlur_Spec_TEMPORAL_STABILIZATION_0` | 5 | 4 | 1 | 0 | 896 | 8x16x1 |
| `REBLUR_PostBlur_Spec_TEMPORAL_STABILIZATION_1` | 5 | 2 | 1 | 0 | 896 | 8x16x1 |
| `REBLUR_PrePass_Spec` | 4 | 2 | 1 | 0 | 896 | 16x16x1 |
| `REBLUR_SplitScreen_Spec` | 2 | 1 | 1 | 0 | 896 | 8x16x1 |
| `REBLUR_TemporalAccumulation_Spec` | 14 | 4 | 2 | 2 | 896 | 8x16x1 |
| `REBLUR_TemporalStabilization_Spec` | 8 | 3 | 2 | 1 | 896 | 8x16x1 |
| `REBLUR_Validation` | 6 | 1 | 2 | 0 | 912 | 16x16x1 |
| `Zero_FrontEnd_PackNormalRoughness` | 2 | 1 | 1 | 0 | 16 | 16x16x1 |
| `Zero_FrontEnd_PackRadianceHitDist` | 3 | 1 | 1 | 0 | 32 | 16x16x1 |
| `Zero_FrontEnd_PackViewZ` | 1 | 1 | 1 | 0 | 32 | 16x16x1 |

(The storage buffers include the constants buffer.)

**`TemporalAccumulation` of REBLUR_SPECULAR writes five textures in NRD's own HLSL** (`Data1`, `Spec`, `SpecFast`,
`SpecHitDistForTracking`, `Data2`), one more than a WebGPU shader stage allows. The profile keeps `Data2`, the 32-bit
word per pixel that only `TemporalStabilization` and `Validation` read, in a storage buffer of the resource's size (one
word a pixel, row by row, pitch = resource width) instead of a storage texture. The manifest's `bufferResources` names the
pool textures this applies to: the plan allocates a buffer for each, and issues no texture clear for it. REBLUR_DIFFUSE
(four outputs) needs no such change; a denoiser with more outputs (the diffuse and specular combination writes seven) needs
the same treatment for more resources.

## Storage formats

Every storage texture is write-only except the validation overlay, which accumulates in place and is therefore one
`r32uint` texel holding four 8-bit channels (the only `read_write` texture; WebGPU reads a storage texture back only
for the 32-bit single channel formats).

NRD's pool and user formats map onto the WebGPU-core storage formats as follows (`FORMAT_REMAP` in
`Zero/Scripts/build_package.py` holds every NRD format):

| NRD format | Storage format | Memory a texel |
|---|---|---|
| R8_UNORM, RG8_UNORM, RGBA8_UNORM | `rgba8unorm` | 4 bytes (R8: 1 byte in NRD) |
| R16_UNORM, R16_SNORM, R16_SFLOAT, R32_SFLOAT | `r32float` | 4 bytes (R16: 2 bytes in NRD) |
| R16_UINT, R32_UINT | `r32uint` | 4 bytes (R16: 2 bytes in NRD) |
| RGBA16_*, RG16_*, R10_G10_B10_A2_UNORM, R11_G11_B10_UFLOAT | `rgba16float` | 8 bytes |
| RGBA32_SFLOAT | `rgba32float` | 16 bytes |

Formats the REBLUR_SPECULAR programs write: `rgba16f`, `r32f`, `rgba8`, `r32u`. The engine's computeShader README lists
`r8`, `r16f`, `r32f`, `rgba8`, `rgba16f` and `rgba32f`; **`r32u` is the one tag it lacks** (the engine prerequisite E2).
The generator names the others it can emit (`rgba8snorm`, `rgba16u`, `rg32f`, `rg32u`, ...) with the same pattern and
lists them in `STORAGE_FORMATS` for the engine change to take or refuse.

## Other changes of the profile

- `REBLUR_TemporalStabilization` declared the motion vectors `gInOut_Mv` as a read-write storage texture and only reads
  them; the profile declares a sampled texture at the register `NRD_ZERO_READ_ONLY_OUTPUT_BASE` plus the storage register,
  which the manifest maps back to NRD's storage register 0 (descriptor `STORAGE_TEXTURE`). No `read_write` rgba texture
  remains.
- `REBLUR_ClassifyTiles` counts sky pixels of a tile with `InterlockedAdd` on a `groupshared int`; WGSL needs a typed
  atomic, so the profile declares `Atomic<int>`.
- The front-end passes (`Zero_FrontEnd_*`) read `@scene.depth` through a `texture_depth` binding and `@scene.material`
  through `sample: uint`. They take the engine's perceptual roughness as NRD's linear roughness without squaring it:
  `NRD_ROUGHNESS_ENCODING_LINEAR` stores `sqrt(alpha)`, which is the perceptual roughness.
