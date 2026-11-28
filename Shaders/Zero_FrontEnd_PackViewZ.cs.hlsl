// This software contains source code provided by NVIDIA Corporation.
//
// Zero front end: writes NRD's IN_VIEWZ, the linear view depth of each pixel, from the engine's scene depth.
// The engine's depth is reversed ( 1 at the near plane, 0 for the sky ), and the view-to-clip matrix of the view gives
// ndc.z = gDepthB + gDepthA / viewZ, so viewZ = gDepthA / ( depth - gDepthB ). A sky pixel gets gSkyViewZ, which the caller
// sets beyond CommonSettings::denoisingRange.

#include "NRD.hlsli"

NRD_CONSTANTS_START( ZeroPackViewZConstants )
    NRD_CONSTANT( int2, gRectSize )
    NRD_CONSTANT( float, gDepthA )
    NRD_CONSTANT( float, gDepthB )
    NRD_CONSTANT( float, gSkyDepth )
    NRD_CONSTANT( float, gSkyViewZ )
NRD_CONSTANTS_END

DepthTexture2D gIn_Depth : register( t0, space0 );

NRD_OUTPUT( RWTexture2D, float, gOut_ViewZ, u, 0, NRD_RESOURCE_OUT )

[numthreads( 16, 16, 1 )]
void main( uint3 pixelPos : SV_DispatchThreadID )
{
    if( any( int2( pixelPos.xy ) >= gRectSize ) )
        return;

    float depth = gIn_Depth.Load( int3( pixelPos.xy, 0 ) );
    float viewZ = depth <= gSkyDepth ? gSkyViewZ : gDepthA / ( depth - gDepthB );

    NRD_SURFACE( gOut_ViewZ, pixelPos.xy ) = viewZ;
}
