// This software contains source code provided by NVIDIA Corporation.
//
// The NRD configuration of the Zero fork. The CMake of NRD writes its configuration as "Shaders/NRDConfig.hlsli", a
// generated file that version control ignores. The Zero build and the shader generator copy this file there, so the
// library and the generated shaders read one set of values.

#define NRD_NORMAL_ENCODING 4
#define NRD_ROUGHNESS_ENCODING 1
#define NRD_SUPPORTS_VIEWPORT_OFFSET 0
#define NRD_SUPPORTS_CHECKERBOARD 1
#define NRD_SUPPORTS_HISTORY_CONFIDENCE 1
#define NRD_SUPPORTS_DISOCCLUSION_THRESHOLD_MIX 1
#define NRD_SUPPORTS_ANTIFIREFLY 1
#define NRD_SUPPORTS_QUAD_INTRINSICS 0
#define REBLUR_PERFORMANCE_MODE 0
