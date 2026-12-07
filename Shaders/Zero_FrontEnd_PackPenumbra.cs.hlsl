// This software contains source code provided by NVIDIA Corporation.
//
// Zero front end: writes NRD's IN_PENUMBRA, the input of SIGMA_SHADOW, from a shadow signal and a texture of the world
// distance to the occluder. The signal's red channel holds the visibility of the light along each texel's ray: 1 where the
// ray reached the light, 0 where it met an occluder. A texel whose ray reached the light is lit ( NRD_FP16_MAX ); a texel
// whose ray met an occluder holds the radius of the penumbra its distance to that occluder implies for a light of the angular
// radius whose tangent is gTanLightAngularRadius ( SIGMA_FrontEnd_PackPenumbra ), 0 at contact.

#include "NRD.hlsli"

NRD_CONSTANTS_START( ZeroPackPenumbraConstants )
    NRD_CONSTANT( int2, gRectSize )
    NRD_CONSTANT( float, gDenoisingRange )
    NRD_CONSTANT( float, gTanLightAngularRadius )
NRD_CONSTANTS_END

NRD_INPUT( Texture2D, float4, gIn_Signal, t, 0, NRD_RESOURCE_IN )
NRD_INPUT( Texture2D, float, gIn_ViewZ, t, 1, NRD_RESOURCE_IN )
NRD_INPUT( Texture2D, float, gIn_OccluderDist, t, 2, NRD_RESOURCE_IN )

NRD_OUTPUT( RWTexture2D, float, gOut_Penumbra, u, 0, NRD_RESOURCE_OUT )

[numthreads( 16, 16, 1 )]
void main( uint3 pixelPos : SV_DispatchThreadID )
{
    if( any( int2( pixelPos.xy ) >= gRectSize ) )
        return;

    float viewZ = gIn_ViewZ.Load( int3( pixelPos.xy, 0 ) );
    float penumbra = NRD_FP16_MAX;

    if( viewZ < gDenoisingRange && gIn_Signal.Load( int3( pixelPos.xy, 0 ) ).x < 0.5 )
    {
        float distanceToOccluder = max( gIn_OccluderDist.Load( int3( pixelPos.xy, 0 ) ), 0.0 );
        penumbra = SIGMA_FrontEnd_PackPenumbra( distanceToOccluder, gTanLightAngularRadius );
    }

    NRD_SURFACE( gOut_Penumbra, pixelPos.xy ) = penumbra;
}
