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

NRD_CONSTANTS_START( REBLUR_TemporalStabilizationConstants )
    REBLUR_SHARED_CONSTANTS
NRD_CONSTANTS_END

NRD_SAMPLERS_START
    NRD_SAMPLER( SamplerState, gNearestClamp, s, 0 )
    NRD_SAMPLER( SamplerState, gLinearClamp, s, 1 )
NRD_SAMPLERS_END

NRD_INPUTS_START
    NRD_INPUT( Texture2D, REBLUR_TILE_TYPE, gIn_Tiles, t, 0, NRD_RESOURCE_TRANSIENT )
    NRD_INPUT( Texture2D, float4, gIn_Normal_Roughness, t, 1, NRD_RESOURCE_IN )
    NRD_INPUT( Texture2D, float, gIn_ViewZ, t, 2, NRD_RESOURCE_PERMANENT ) // internal viewZ ( potentially reduced precision )
    NRD_INPUT( Texture2D, REBLUR_DATA1_TYPE, gIn_Data1, t, 3, NRD_RESOURCE_TRANSIENT )
    NRD_INPUT_DATA2( t, 4 )
    #if( NRD_HAS_DIFF && NRD_HAS_SPEC )
        NRD_INPUT( Texture2D, float, gIn_SpecHitDistForTracking, t, 5, NRD_RESOURCE_PERMANENT )
        NRD_INPUT( Texture2D, REBLUR_TYPE, gIn_Diff, t, 6, NRD_RESOURCE_PERMANENT )
        NRD_INPUT( Texture2D, REBLUR_TYPE, gIn_Spec, t, 7, NRD_RESOURCE_PERMANENT )
        NRD_INPUT( Texture2D, float, gHistory_DiffLumaStabilized, t, 8, NRD_RESOURCE_PERMANENT )
        NRD_INPUT( Texture2D, float, gHistory_SpecLumaStabilized, t, 9, NRD_RESOURCE_PERMANENT )
        #if( NRD_MODE == NRD_MODE_SH )
            NRD_INPUT( Texture2D, REBLUR_SH_TYPE, gIn_DiffSh, t, 10, NRD_RESOURCE_PERMANENT )
            NRD_INPUT( Texture2D, REBLUR_SH_TYPE, gIn_SpecSh, t, 11, NRD_RESOURCE_PERMANENT )
        #endif
    #elif( NRD_HAS_DIFF )
        NRD_INPUT( Texture2D, REBLUR_TYPE, gIn_Diff, t, 5, NRD_RESOURCE_PERMANENT )
        NRD_INPUT( Texture2D, float, gHistory_DiffLumaStabilized, t, 6, NRD_RESOURCE_PERMANENT )
        #if( NRD_MODE == NRD_MODE_SH )
            NRD_INPUT( Texture2D, REBLUR_SH_TYPE, gIn_DiffSh, t, 7, NRD_RESOURCE_PERMANENT )
        #endif
    #else
        NRD_INPUT( Texture2D, float, gIn_SpecHitDistForTracking, t, 5, NRD_RESOURCE_PERMANENT )
        NRD_INPUT( Texture2D, REBLUR_TYPE, gIn_Spec, t, 6, NRD_RESOURCE_PERMANENT )
        NRD_INPUT( Texture2D, float, gHistory_SpecLumaStabilized, t, 7, NRD_RESOURCE_PERMANENT )
        #if( NRD_MODE == NRD_MODE_SH )
            NRD_INPUT( Texture2D, REBLUR_SH_TYPE, gIn_SpecSh, t, 8, NRD_RESOURCE_PERMANENT )
        #endif
    #endif
NRD_INPUTS_END

NRD_OUTPUTS_START
    #ifdef NRD_WGSL
        // The shader only reads the motion vectors. A register at or above NRD_ZERO_READ_ONLY_OUTPUT_BASE names the
        // storage texture of register ( register - NRD_ZERO_READ_ONLY_OUTPUT_BASE ) that the shader reads as a texture.
        NRD_INPUT( Texture2D, float4, gInOut_Mv, t, 100, NRD_RESOURCE_IN )
    #else
    NRD_OUTPUT( RWTexture2D, float4, gInOut_Mv, u, 0, NRD_RESOURCE_IN )
    #endif
    NRD_OUTPUT( RWTexture2D, uint, gOut_InternalData, u, 1, NRD_RESOURCE_PERMANENT )
    #if( NRD_HAS_DIFF && NRD_HAS_SPEC )
        NRD_OUTPUT( RWTexture2D, REBLUR_TYPE, gOut_Diff, u, 2, NRD_RESOURCE_OUT )
        NRD_OUTPUT( RWTexture2D, REBLUR_TYPE, gOut_Spec, u, 3, NRD_RESOURCE_OUT )
        NRD_OUTPUT( RWTexture2D, float, gOut_DiffLumaStabilized, u, 4, NRD_RESOURCE_PERMANENT )
        NRD_OUTPUT( RWTexture2D, float, gOut_SpecLumaStabilized, u, 5, NRD_RESOURCE_PERMANENT )
        #if( NRD_MODE == NRD_MODE_SH )
            NRD_OUTPUT( RWTexture2D, REBLUR_SH_TYPE, gOut_DiffSh, u, 6, NRD_RESOURCE_OUT )
            NRD_OUTPUT( RWTexture2D, REBLUR_SH_TYPE, gOut_SpecSh, u, 7, NRD_RESOURCE_OUT )
        #endif
    #elif( NRD_HAS_DIFF )
        NRD_OUTPUT( RWTexture2D, REBLUR_TYPE, gOut_Diff, u, 2, NRD_RESOURCE_OUT )
        NRD_OUTPUT( RWTexture2D, float, gOut_DiffLumaStabilized, u, 3, NRD_RESOURCE_PERMANENT )
        #if( NRD_MODE == NRD_MODE_SH )
            NRD_OUTPUT( RWTexture2D, REBLUR_SH_TYPE, gOut_DiffSh, u, 4, NRD_RESOURCE_OUT )
        #endif
    #else
        NRD_OUTPUT( RWTexture2D, REBLUR_TYPE, gOut_Spec, u, 2, NRD_RESOURCE_OUT )
        NRD_OUTPUT( RWTexture2D, float, gOut_SpecLumaStabilized, u, 3, NRD_RESOURCE_PERMANENT )
        #if( NRD_MODE == NRD_MODE_SH )
            NRD_OUTPUT( RWTexture2D, REBLUR_SH_TYPE, gOut_SpecSh, u, 4, NRD_RESOURCE_OUT )
        #endif
    #endif
NRD_OUTPUTS_END

// Macro magic
#define REBLUR_TemporalStabilizationGroupX 8
#define REBLUR_TemporalStabilizationGroupY 16

// Shader only
#ifndef __cplusplus

#define NRD_BORDER 1

#define GROUP_X REBLUR_TemporalStabilizationGroupX
#define GROUP_Y REBLUR_TemporalStabilizationGroupY

#endif
