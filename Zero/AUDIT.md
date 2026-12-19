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
| `Zero_FrontEnd_PackNormalFromDepth` | 2 | 1 | 2 | 0 | 16 | 16x16x1 |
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

## The planner (REBLUR_SPECULAR, 1280x720; `Zero/plugin/shim/test_shim.cpp`)

- **Resolution independence.** The dispatch lists, resource roles and grid rules at 1280x720 and 1920x1080 are identical; only
  the constant bytes and the group counts differ. One plan per (denoiser, settings) serves every size.
- **Even and odd frames.** The two frames dispatch the same 7 passes. Two pairs of permanent textures swap (textures 5 and 6, the stabilized
  luminance, and 7 and 8, the hit distance NRD tracks, all `r32f`), and the odd frame is the even frame under that swap. Everything else reads and writes the same textures on every frame.
- **Reset.** A frame that restarts accumulation dispatches 17 clears (the same clears as the first frame) and then the
  same 7 passes, and **every pass changes only its constants**. The reset frame of the plan is therefore the steady frame with the clears in front, and nothing
  needs a zero-group grid.

  | Pass | A reset changes |
  |---|---|
  | Classify tiles, Pre-pass, Temporal accumulation, History fix, Blur, Post-blur, Temporal stabilization | constants only |

- **Per-frame fields.** 89 of the 224 words of each constant block change from frame to frame (the matrices and everything
  derived from them, jitter, the frame index and the rotators it drives, the time step and the frame-rate scales it drives,
  the sizes). A walk of 12 frames of a moving camera, a random jitter and a varying time step changes 3402 words; every one lies
  in a reported field, and every reported word changed in at least one of the nine perturbations that found the fields.
- **Same answer on WebAssembly.** The same sources built for wasm32 (MathLib on SIMD128 through SIMDe) answer the plans
  and the constant bytes of 8 synthetic frames byte for byte as the native build does (7 requests, `Zero/plugin/tests`).

## REBLUR_DIFFUSE

The generator, the planner and the constants pass take REBLUR_DIFFUSE as they take REBLUR_SPECULAR; the generator is run with both names and writes one
set of programs (32 for the two, 22 for either alone; a program's constant slot follows the order of the set, so a set holds the slots of its own list).

- **Programs.** Ten programs carry the `Diff` signal tag (Blur, HistoryFix, HitDistReconstruction in its two modes, PostBlur in its two permutations, PrePass,
  SplitScreen, TemporalAccumulation, TemporalStabilization); `REBLUR_ClassifyTiles`, `REBLUR_Validation`, the clears and the Zero programs serve both. Every
  program passes naga and Tint, every constant block is the size of NRD's C++ struct, and a second run writes the same bytes (`check_package.py`).
- **The plan** (1280x720; `test_shim REBLUR_DIFFUSE`, 62 checks). 7 steady dispatches (the specular plan's, less the hit distance NRD tracks), 14 clears at first
  use, one history pair (textures 5 and 6, the stabilized luminance, `r32f`) and 7 permanent and 5 transient textures (specular: 9 and 6). The odd frame is the
  even frame under the swap of that pair, a reset changes only constants in every pass, and 623 words of the 7 blocks are per-frame fields, covering every
  word that changed over the 12-frame walk.
- **The resources a caller gives.** `IN_MV`, `IN_NORMAL_ROUGHNESS`, `IN_VIEWZ` and `IN_DIFF_RADIANCE_HITDIST`; the result is `OUT_DIFF_RADIANCE_HITDIST`. The
  radiance pack writes the first of those from a signal and the world distance its light travelled; with `gDiffuse` set it normalizes that distance at roughness 1,
  the roughness REBLUR_DIFFUSE decodes it with, so the surface's own roughness does not move it.

## SIGMA_SHADOW

The generator, the planner and the constants pass take SIGMA_SHADOW, NRD's denoiser of the shadow of one light; the generator run with the three names
writes 41 programs (the seven SIGMA programs and the two Zero passes of the shadow join the 32 of REBLUR, and every slot follows the order of the set).

- **Programs.** `SIGMA_ClassifyTiles`, `SIGMA_SmoothTiles`, `SIGMA_Copy`, `SIGMA_Blur` in its first pass and its post-blur (one program serves both
  post-blurs: the output with and without the stabilization is an `rgba8` texture either way), `SIGMA_TemporalStabilization` and `SIGMA_SplitScreen`. Every
  program passes naga, every constant block is the size of NRD's C++ struct (560 bytes for the blurs, 544 for the others), and a second run writes the same bytes.
- **Atomics.** `SIGMA_ClassifyTiles` gathers a tile's mask with `InterlockedAdd` and its widest penumbra with `InterlockedMax` on `groupshared uint`; the
  profile declares both `Atomic<uint>`, as it does for REBLUR's tile count.
- **The plan** (1280x720; `test_shim SIGMA_SHADOW`). 6 steady dispatches (classify, smooth, copy, blur, post-blur, stabilization), 10 clears at first use,
  no history pair, one permanent texture (the history length, `r32u`) and 8 transient textures (the tiles at a sixteenth of the size). A reset changes only
  constants in every pass, and 396 words of the 6 blocks are per-frame fields, covering every word that changed over the 12-frame walk.
- **What carries from frame to frame.** The copy pass reads `OUT_SHADOW_TRANSLUCENCY` and the history length the frame before wrote; the stabilization
  writes both again. A caller holds both as history targets: the copy reads their previous side and the stabilization writes their current side.
- **The resources a caller gives.** `IN_MV`, `IN_NORMAL_ROUGHNESS`, `IN_VIEWZ` and `IN_PENUMBRA`; the result is `OUT_SHADOW_TRANSLUCENCY`.
  `Zero_FrontEnd_PackPenumbra` writes `IN_PENUMBRA` from a shadow signal (the visibility of the light along each texel's ray in red) and a texture of the
  world distance to the occluder the ray met, for a light whose angular radius has the tangent the block states: a texel whose ray reached the light is lit
  (`NRD_FP16_MAX`), any other holds `SIGMA_FrontEnd_PackPenumbra` of its distance, 0 at contact and where the surface faces away from the light.
  `Zero_BackEnd_UnpackShadow` turns the result back into the visibility (`SIGMA_BackEnd_UnpackShadow`) in r, g and b.
- **The settings.** `planeDistanceSensitivity` and `maxStabilizedFrameNum` reach `SigmaSettings` (both families name them; each request sets its own
  family's), `lightDirectionX`, `lightDirectionY`, `lightDirectionZ` and `checkerboardMode` are SIGMA's alone. The light direction feeds
  `gLightDirectionView`, which only the world-space sampling of the blur reads; `SIGMA_USE_SCREEN_SPACE_SAMPLING` is 1, so no program reads it.
  The plan's `constantsParams` for SIGMA state the stabilization strength, the split screen and the denoising range.

## The constants pass (`Zero_Constants`)

`Zero/Shaders/Zero_Constants.cs.hlsl` computes, for the view being drawn, the words of NRD's constant blocks that change
from frame to frame (the planner reports them as `frameFields`): the matrices camera-relative as NRD builds them (including
its left-handed conversion and the frustum), the jitter and the previous jitter, the Weyl rotators, the frame-rate scales and
NRD's smoothed time step, the frame index, the sizes, the reset words, and the depth coefficients the front-end passes read. It
reads the engine's `@frame.view`, `@frame.clock` and a history target's state buffer, keeps the smoothed time step and the
previous jitter in a one-texel `rgba32f` target of its own per view, and writes through a map of (destination word, source
word) pairs, so one pass fills every block of the plan. The source words are REBLUR's shared block (0 to 255), the words the
front-end passes read (256 to 259) and SIGMA's shared block (from 260): a plan of SIGMA maps a block's word `w` to the source word `260 + w`.

- **Budget of the pass:** 5 storage buffers (`@frame.view`, `@frame.clock`, the state buffer, the settings and the map, the
  constants), 1 depth texture, 1 sampled texture, 1 storage texture; 64 threads in one workgroup, 260 words of workgroup memory.
- **Which projections:** perspective projections of either handedness and either depth direction, as NRD's own conversion
  reads them. An orthographic projection sets the ortho word and the frustum NRD derives; it is not covered by a test.
- **What the settings state:** the plan's `constantsParams` hold the stabilization strength, the accumulated frame counts, the
  disocclusion thresholds and the split screen the words that depend on the reset flag take on a frame that continues.
