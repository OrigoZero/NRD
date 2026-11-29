// This software contains source code provided by NVIDIA Corporation.
//
// Zero front end: writes NRD's IN_NORMAL_ROUGHNESS from the engine's g-buffer. The world-space normal is the xyz of the
// "scene normal" channel ( rgb * 2 - 1 ), and the perceptual roughness is the last 8-bit lane of the "scene material"
// channel. Perceptual roughness is NRD's "linear roughness" ( alpha = roughness squared ), the value
// NRD_ROUGHNESS_ENCODING_LINEAR expects.
// The view the signal is held at: a texel of the output stands for the pixel at its centre of the engine's channels, which are
// gTexelScale pixels on a side per texel larger ( 1 when the denoiser works at the view's own size ).

#include "NRD.hlsli"

NRD_CONSTANTS_START( ZeroPackNormalRoughnessConstants )
    NRD_CONSTANT( int2, gRectSize )
    NRD_CONSTANT( int, gTexelScale )
NRD_CONSTANTS_END

NRD_INPUT( Texture2D, float4, gIn_Normal, t, 0, NRD_RESOURCE_IN )
NRD_INPUT( Texture2D, uint4, gIn_Material, t, 1, NRD_RESOURCE_IN )

NRD_OUTPUT( RWTexture2D, float4, gOut_NormalRoughness, u, 0, NRD_RESOURCE_OUT )

[numthreads( 16, 16, 1 )]
void main( uint3 pixelPos : SV_DispatchThreadID )
{
    if( any( int2( pixelPos.xy ) >= gRectSize ) )
        return;

    uint2 fullSize;
    gIn_Normal.GetDimensions( fullSize.x, fullSize.y );
    int2 fullPos = min( int2( pixelPos.xy ) * gTexelScale + gTexelScale / 2, int2( fullSize ) - 1 );

    float3 n = gIn_Normal.Load( int3( fullPos, 0 ) ).xyz * 2.0 - 1.0;
    n = dot( n, n ) < 1e-6 ? float3( 0, 0, 1 ) : normalize( n );

    float roughness = float( gIn_Material.Load( int3( fullPos, 0 ) ).w ) * ( 1.0 / 255.0 );

    NRD_SURFACE( gOut_NormalRoughness, pixelPos.xy ) = NRD_FrontEnd_PackNormalAndRoughness( n, roughness, 0.0 );
}
