/*
Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.

NVIDIA CORPORATION and its licensors retain all intellectual property
and proprietary rights in and to this software, related documentation
and any modifications thereto. Any use, reproduction, disclosure or
distribution of this software and related documentation without an express
license agreement from NVIDIA CORPORATION is strictly prohibited.
*/

#include "NRD.hlsli"
#include "ml.hlsli"

#include "SIGMA_Config.hlsli"
#include "SIGMA_ClassifyTiles.resources.hlsli"

#include "Common.hlsli"

#include "SIGMA_Common.hlsli"

#ifdef NRD_WGSL
    // WGSL atomics are typed; Slang's Atomic<uint> lowers to atomic<u32>
    groupshared Atomic<uint> s_Mask;
    groupshared Atomic<uint> s_Radius;
    #define S_STORE( a, x ) a.store( x )
    #define S_ADD( a, x ) a.add( x )
    #define S_MAX( a, x ) a.max( x )
    #define S_LOAD( a ) a.load()
#else
    groupshared uint s_Mask;
    groupshared uint s_Radius;
    #define S_STORE( a, x ) a = x
    #define S_ADD( a, x ) InterlockedAdd( a, x )
    #define S_MAX( a, x ) InterlockedMax( a, x )
    #define S_LOAD( a ) a
#endif

[numthreads( 8, 4, 1 )]
NRD_EXPORT void NRD_CS_MAIN( uint2 threadPos : SV_GroupThreadID, uint2 tilePos : SV_GroupID, uint threadIndex : SV_GroupIndex )
{
    if( threadIndex == 0 )
    {
        S_STORE( s_Mask, 0 );
        S_STORE( s_Radius, 0 );
    }

    GroupMemoryBarrierWithGroupSync();

    uint2 pixelPos = tilePos * 16 + threadPos * uint2( 2, 4 );

    uint mask = 0;
    float maxRadius = 0.0;

    [unroll]
    for( uint i = 0; i < 2; i++ )
    {
        [unroll]
        for( uint j = 0; j < 4; j++ )
        {
            int2 pos = pixelPos + int2( i, j );
            int2 clampedPos = min( pos, gRectSizeMinusOne );
            int2 inputPos = clampedPos;
            #if( NRD_SUPPORTS_CHECKERBOARD == 1 )
                inputPos.x >>= gCheckerboard == 2 ? 0 : 1;
            #endif

            float h = NRD_SURFACE( gIn_Penumbra, inputPos );
            float viewZ = UnpackViewZ( NRD_SURFACE( gIn_ViewZ, clampedPos ) );

            bool isInf = any( pos > gRectSizeMinusOne ) || !IsInDenoisingRange( viewZ );
            bool isBackfaced = IsBackfaced( h );
            bool isLit = IsLit( h );

            bool isOpaque = true;
            #if( TRANSLUCENCY == 1 )
                float3 translucency = NRD_SURFACE( gIn_Shadow_Translucency, inputPos ).yzw;
                isOpaque = Color::Luminance( translucency ) < 0.003; // TODO: replace with a uniformity test?
            #endif

            mask += ( ( isLit || isInf || isBackfaced ) ? 1 : 0 ) << 0;
            mask += ( ( ( !isLit && isOpaque ) || isInf || isBackfaced ) ? 1 : 0 ) << 9;
            mask += ( isInf ? 1 : 0 ) << 18;

            if( !isLit && !isInf )
            {
                float pixelSize = PixelRadiusToWorld( gUnproject, gOrthoMode, 1.0, viewZ );
                float pixelRadius = GetKernelRadiusInPixels( h, pixelSize );
                maxRadius = max( pixelRadius, maxRadius );
            }
        }
    }

    S_ADD( s_Mask, mask );
    S_MAX( s_Radius, asuint( maxRadius ) );

    GroupMemoryBarrierWithGroupSync();

    if( threadIndex == 0 )
    {
        uint maskSum = S_LOAD( s_Mask );
        bool isLit = ( ( maskSum >> 0 ) & 511 ) == 256;
        bool isUmbra = ( ( maskSum >> 9 ) & 511 ) == 256;
        bool isInf = ( ( maskSum >> 18 ) & 511 ) == 256;

        float4 result;
        result.x = ( isLit || isUmbra ) ? 0.0 : 1.0;
        result.y = saturate( asfloat( S_LOAD( s_Radius ) ) / 16.0 );
        result.z = isInf ? 1.0 : 0.0;
        result.w = 0.0;

        NRD_SURFACE( gOut_Tiles, tilePos ) = result;
    }
}
