// This software contains source code provided by NVIDIA Corporation.
//
// Zero front end: writes NRD's IN_SPEC_RADIANCE_HITDIST or IN_DIFF_RADIANCE_HITDIST ( REBLUR's radiance in YCoCg and the
// normalized hit distance ) from a noisy signal that carries radiance in rgb and a texture of the world hit distance of each
// ray. The hit distance is normalized with REBLUR_FrontEnd_GetNormHitDist and the ReblurHitDistanceParameters in
// gHitDistParams ( A, B, C ). A specular signal is normalized at the roughness of the surface; a diffuse one ( gDiffuse not 0 )
// at roughness 1, the roughness REBLUR_DIFFUSE decodes it with.

#include "NRD.hlsli"

NRD_CONSTANTS_START( ZeroPackRadianceHitDistConstants )
    NRD_CONSTANT( int2, gRectSize )
    NRD_CONSTANT( float, gDenoisingRange )
    NRD_CONSTANT( float, gDiffuse )
    NRD_CONSTANT( float4, gHitDistParams )
NRD_CONSTANTS_END

NRD_INPUT( Texture2D, float4, gIn_Noisy, t, 0, NRD_RESOURCE_IN )
NRD_INPUT( Texture2D, float, gIn_ViewZ, t, 1, NRD_RESOURCE_IN )
NRD_INPUT( Texture2D, float4, gIn_NormalRoughness, t, 2, NRD_RESOURCE_IN )
NRD_INPUT( Texture2D, float, gIn_HitDist, t, 3, NRD_RESOURCE_IN )

NRD_OUTPUT( RWTexture2D, float4, gOut_RadianceHitDist, u, 0, NRD_RESOURCE_OUT )

[numthreads( 16, 16, 1 )]
void main( uint3 pixelPos : SV_DispatchThreadID )
{
    if( any( int2( pixelPos.xy ) >= gRectSize ) )
        return;

    float viewZ = gIn_ViewZ.Load( int3( pixelPos.xy, 0 ) );
    float4 result = 0;

    if( viewZ < gDenoisingRange )
    {
        float4 noisy = gIn_Noisy.Load( int3( pixelPos.xy, 0 ) );
        float roughness = gDiffuse != 0.0 ? 1.0 : NRD_FrontEnd_UnpackNormalAndRoughness( gIn_NormalRoughness.Load( int3( pixelPos.xy, 0 ) ) ).w;
        float normHitDist = REBLUR_FrontEnd_GetNormHitDist( gIn_HitDist.Load( int3( pixelPos.xy, 0 ) ), viewZ, gHitDistParams.xyz, roughness );

        result = REBLUR_FrontEnd_PackRadianceAndNormHitDist( noisy.xyz, normHitDist, true );
    }

    NRD_SURFACE( gOut_RadianceHitDist, pixelPos.xy ) = result;
}
