// This software contains source code provided by NVIDIA Corporation.
//
// Zero back end: turns SIGMA's OUT_SHADOW_TRANSLUCENCY into the visibility of the light ( SIGMA_BackEnd_UnpackShadow ), 1 lit
// and 0 in shadow, in r, g and b of the image the denoiser hands back, with 1 in a.

#include "NRD.hlsli"

NRD_CONSTANTS_START( ZeroUnpackShadowConstants )
    NRD_CONSTANT( int2, gRectSize )
NRD_CONSTANTS_END

NRD_INPUT( Texture2D, float4, gIn_ShadowTranslucency, t, 0, NRD_RESOURCE_IN )

NRD_OUTPUT( RWTexture2D, float4, gOut_Visibility, u, 0, NRD_RESOURCE_OUT )

[numthreads( 16, 16, 1 )]
void main( uint3 pixelPos : SV_DispatchThreadID )
{
    if( any( int2( pixelPos.xy ) >= gRectSize ) )
        return;

    float shadow = SIGMA_BackEnd_UnpackShadow( gIn_ShadowTranslucency.Load( int3( pixelPos.xy, 0 ) ) ).x;

    NRD_SURFACE( gOut_Visibility, pixelPos.xy ) = float4( shadow, shadow, shadow, 1.0 );
}
