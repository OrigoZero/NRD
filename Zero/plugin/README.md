# The NRD planner plugin

This software contains source code provided by NVIDIA Corporation. The licence of the SDK is
[LICENSE.txt](../../LICENSE.txt); the plugin, its source and its build record name `https://github.com/OrigoZero/NRD` and the
revision it was built from.

NRD's library, compiled into a WebAssembly component that a Zero world loads as a plugin asset. It dispatches nothing: a
plugin's compute dispatches take no samplers and no sampled textures, which NRD's passes need. It answers, as data, what
NRD's own library does for a denoiser and its settings, and the denoiser asset of the world dispatches the generated shaders
(`Zero/Scripts/build_package.py`) from that plan.

| Method | Answers |
|---|---|
| `plan(request)` | the plan of `request` = `{ denoiser, width, height, settings? }` (below) |
| `referenceConstants(request, frames)` | for each synthetic frame, run in order on a fresh instance, the constant bytes NRD writes for every dispatch (the test of the constants a GPU pass computes) |
| `describe()` | the NRD version, the fork revision, the denoisers and the settings keys of this build |

A request with a key the denoiser has no setting for, or a setting of another denoiser family, is refused naming the key.

## The plan

- `pool`: every permanent and transient texture NRD allocates: `storage` (the engine tag of the WebGPU-core storage format that
  holds its texels, after the remap in `Zero/AUDIT.md`), `downsample`, and for a permanent one the history `pair` and `side` it
  belongs to.
- `pairs`: NRD swaps pairs of permanent textures ("ping" and "pong") by frame parity. A pair states which of the two the even
  frame reads (`previous`) and writes (`current`). A history target of the engine swaps them per view, so every pass binds the
  same handles on every frame; `plan` refuses a denoiser whose odd frame is not the mirror of its even frame under that swap.
- `dispatches`: the passes of a steady frame, in order. Each has `pipeline` (an index into the manifest of the generator),
  `storage` (the formats of its storage textures, which choose the program), `resources` (in NRD's order, each with its
  `descriptor` and a `role`: `user` and a name, `transient` and an index, `permanent` and an index, or `history` with a
  `pair` and a `side`), `grid` (`ceil(ceil(rect / downsample) / threads)` groups), `constants` (the block's `offset` and
  `length` in the buffer `constants`) and `frameFields`.
- `frameFields`: the byte runs of the block that change from frame to frame (matrices, jitter, time step, frame index, reset,
  the size of the view), found by changing one input at a time. The block in `constants` has them zeroed; a pass that
  computes them on the GPU writes them. Every other byte of a block is the settings' and is the same on every frame.
- `firstUse.clears` and `reset.clears`: the clears of the textures NRD makes on its first frame and when accumulation
  restarts. `reset.steadyAfterClears` states, for each pass, whether a restart changes only its constants.
- `constants`: a buffer, the blocks one after another (16-byte aligned) that the dispatches name.

The plan does not depend on the size of the view: the dispatch lists, roles and grid rules are equal at every size, and only the
constants and the group counts differ.

## Build

`WASI_SDK_PATH` (wasi-sdk 33), `ZERO_MATHLIB_DIR` (the commit `Zero/mathlib.pin` names) and `ZERO_SIMDE_DIR` (`Zero/simde.pin`)
name what the build reads:

```
cargo build --package nrd-planner --release --target wasm32-wasip2
```

through the proxy's `cargo_build` with `checkout` naming the fork checkout. `build.rs` compiles the sources of NRD, the shim
(`shim/nrd_shim.cpp`) and links wasi-sdk's libc++; it is the one way the WebAssembly library is built. `plugin.yaml` is the
manifest of the plugin asset (`profiles: [editor, runtime]`, `memory: 32MiB`).

## Tests

- `test_shim` (native, `Zero/CMakeLists.txt`): the plan against NRD's own dispatches for frames 0, 1, 2 and a reset; the even
  and odd frames; the plans at 1280x720 and 1920x1080; the reset against the steady frames; every changed word of a walk of the
  camera covered by a frame field; the errors.
- `tests/compare_wasm_native.py`: the planner's command line (`shim/nrd_plan_cli.cpp`) built natively and for wasm32-wasip1
  from the same sources, run under Node's WASI on the same requests: byte-equal plans and constants.
- `tests/check_plan_manifest.py`: every dispatch of a plan names exactly one program of the generator's manifest.
