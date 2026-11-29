// This software contains source code provided by NVIDIA Corporation.
//
// Zero back end: turns REBLUR's OUT_SPEC_RADIANCE_HITDIST ( radiance in YCoCg and the normalized hit distance ) into linear
// radiance in rgb, with the normalized hit distance in a, in the image the denoiser hands back.

#include "NRD.hlsli"

NRD_CONSTANTS_START( ZeroUnpackRadianceConstants )
    NRD_CONSTANT( int2, gRectSize )
NRD_CONSTANTS_END

NRD_INPUT( Texture2D, float4, gIn_RadianceHitDist, t, 0, NRD_RESOURCE_IN )

NRD_OUTPUT( RWTexture2D, float4, gOut_Radiance, u, 0, NRD_RESOURCE_OUT )

[numthreads( 16, 16, 1 )]
void main( uint3 pixelPos : SV_DispatchThreadID )
{
    if( any( int2( pixelPos.xy ) >= gRectSize ) )
        return;

    float4 data = gIn_RadianceHitDist.Load( int3( pixelPos.xy, 0 ) );

    NRD_SURFACE( gOut_Radiance, pixelPos.xy ) = REBLUR_BackEnd_UnpackRadianceAndNormHitDist( data );
}
