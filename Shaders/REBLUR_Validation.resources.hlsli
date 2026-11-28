// This software contains source code provided by NVIDIA Corporation.
/*
Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.

NVIDIA CORPORATION and its licensors retain all intellectual property
and proprietary rights in and to this software, related documentation
and any modifications thereto. Any use, reproduction, disclosure or
distribution of this software and related documentation without an express
license agreement from NVIDIA CORPORATION is strictly prohibited.
*/

// WebGPU allows 4 storage textures a shader. The WebGPU-core profile keeps "Data2", a 32-bit word a pixel that only the
// stabilization pass reads, in a storage buffer of the resource's size, row by row, instead of in a storage texture.
#ifdef NRD_WGSL
    #define NRD_INPUT_DATA2( reg, binding ) NRD_ZERO_BUFFER_INPUT( gIn_Data2, reg, binding )
    #define DATA2_LOAD( pos ) gIn_Data2[ NRD_ZERO_BUFFER_PIXEL( pos ) ]
#else
    #define NRD_INPUT_DATA2( reg, binding ) NRD_INPUT( Texture2D, uint, gIn_Data2, reg, binding, NRD_RESOURCE_TRANSIENT )
    #define DATA2_LOAD( pos ) NRD_SURFACE( gIn_Data2, pos )
#endif

NRD_CONSTANTS_START( REBLUR_ValidationConstants )
    REBLUR_SHARED_CONSTANTS
    NRD_CONSTANT( uint, gHasDiffuse )
    NRD_CONSTANT( uint, gHasSpecular )
NRD_CONSTANTS_END

NRD_SAMPLERS_START
    NRD_SAMPLER( SamplerState, gNearestClamp, s, 0 )
    NRD_SAMPLER( SamplerState, gLinearClamp, s, 1 )
NRD_SAMPLERS_END

NRD_INPUTS_START
    NRD_INPUT( Texture2D, float4, gIn_Normal_Roughness, t, 0, NRD_RESOURCE_IN )
    NRD_INPUT( Texture2D, float, gIn_ViewZ, t, 1, NRD_RESOURCE_IN )
    NRD_INPUT( Texture2D, float3, gIn_Mv, t, 2, NRD_RESOURCE_IN )
    NRD_INPUT( Texture2D, REBLUR_DATA1_TYPE, gIn_Data1, t, 3, NRD_RESOURCE_TRANSIENT )
    NRD_INPUT_DATA2( t, 4 )
    NRD_INPUT( Texture2D, float4, gIn_Diff, t, 5, NRD_RESOURCE_IN )
    NRD_INPUT( Texture2D, float4, gIn_Spec, t, 6, NRD_RESOURCE_IN )
NRD_INPUTS_END

NRD_OUTPUTS_START
    #ifdef NRD_WGSL
        NRD_ZERO_READ_WRITE_OUTPUT( uint, gOut_Validation, u, 0 )
    #else
    NRD_OUTPUT( RWTexture2D, float4, gOut_Validation, u, 0, NRD_RESOURCE_OUT )
    #endif
NRD_OUTPUTS_END

// Macro magic
#define REBLUR_ValidationGroupX 8
#define REBLUR_ValidationGroupY 16

// Shader only
#ifndef __cplusplus

#define GROUP_X REBLUR_ValidationGroupX
#define GROUP_Y REBLUR_ValidationGroupY

#endif
