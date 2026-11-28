// This software contains source code provided by NVIDIA Corporation.
//
// The C interface of the planner: NRD's own library asked, for a denoiser and its settings, which textures it needs,
// which dispatches it makes, with which constant bytes, and which of those bytes change from frame to frame.
// The planner plugin (Zero/plugin/src) and the host tests (Zero/plugin/shim/test_shim.cpp) call it.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Memory the shim allocated; release it with zero_nrd_free.
typedef struct ZeroNrdBuffer {
    uint8_t* data;
    size_t len;
} ZeroNrdBuffer;

// The inputs NRD reads from CommonSettings on every frame, as doubles, in this order:
//   [0..15] viewToClip, [16..31] viewToClipPrev, [32..47] worldToView, [48..63] worldToViewPrev (column-major),
//   [64..65] jitter, [66..67] jitterPrev, [68] timeDeltaBetweenFrames (ms), [69] frameIndex, [70] reset (0 or 1),
//   [71..72] resource and rect size in pixels
#define ZERO_NRD_FRAME_DOUBLES 73

// The settings of a request are (key, value) pairs; a key the denoiser does not have is an error that names it.

// `json` receives the plan, `constants` the static constant bytes it refers to. Returns 0, or nonzero with `error` set.
int zero_nrd_plan(const char* denoiser, uint32_t width, uint32_t height, const char* const* keys, const double* values,
                  size_t settingsNum, ZeroNrdBuffer* json, ZeroNrdBuffer* constants, ZeroNrdBuffer* error);

// For each of `framesNum` synthetic frames (ZERO_NRD_FRAME_DOUBLES each), run in order on a fresh instance, the constant
// bytes NRD's library writes for every dispatch of the frame. `json` lists the dispatches (name, offset, length) of each
// frame, `constants` holds their bytes one after another.
int zero_nrd_reference_constants(const char* denoiser, uint32_t width, uint32_t height, const char* const* keys,
                                 const double* values, size_t settingsNum, const double* frames, size_t framesNum,
                                 ZeroNrdBuffer* json, ZeroNrdBuffer* constants, ZeroNrdBuffer* error);

// The NRD version, the fork revision, the denoisers and the settings keys this build knows.
int zero_nrd_describe(ZeroNrdBuffer* json);

void zero_nrd_free(ZeroNrdBuffer* buffer);

#ifdef __cplusplus
}
#endif
