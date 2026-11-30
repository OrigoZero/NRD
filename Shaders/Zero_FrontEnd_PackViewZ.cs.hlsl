// This software contains source code provided by NVIDIA Corporation.
//
// Zero front end: writes NRD's IN_VIEWZ, the linear view depth of each pixel, from the engine's scene depth.
// The engine's depth is reversed ( 1 at the near plane, 0 for the sky ), and the view-to-clip matrix of the view gives
// ndc.z = gDepthB + gDepthA / viewZ, so viewZ = gDepthA / ( depth - gDepthB ). A sky pixel gets gSkyViewZ, which the caller
// sets beyond CommonSettings::denoisingRange.
// A texel whose pixel has a perceptual roughness ( the last 8-bit lane of the "scene material" channel ) outside
// [ gReadsFrom, gReadsTo ] is stated as the sky is, so the tiles made of such texels are not filtered. The caller sets the
// range to the roughness it reads the filtered signal over; [ 0, 1 ] filters every texel.
// The view the signal is held at: a texel of the output stands for the pixel at its centre of the engine's channels, which are
// gTexelScale pixels on a side per texel larger ( 1 when the denoiser works at the view's own size ).

#include "NRD.hlsli"

NRD_CONSTANTS_START( ZeroPackViewZConstants )
    NRD_CONSTANT( int2, gRectSize )
    NRD_CONSTANT( float, gDepthA )
    NRD_CONSTANT( float, gDepthB )
    NRD_CONSTANT( float, gSkyDepth )
    NRD_CONSTANT( float, gSkyViewZ )
    NRD_CONSTANT( int, gTexelScale )
    NRD_CONSTANT( float, gReadsFrom )
    NRD_CONSTANT( float, gReadsTo )
NRD_CONSTANTS_END

DepthTexture2D gIn_Depth : register( t0, space0 );
NRD_INPUT( Texture2D, uint4, gIn_Material, t, 1, NRD_RESOURCE_IN )

NRD_OUTPUT( RWTexture2D, float, gOut_ViewZ, u, 0, NRD_RESOURCE_OUT )

[numthreads( 16, 16, 1 )]
void main( uint3 pixelPos : SV_DispatchThreadID )
{
    if( any( int2( pixelPos.xy ) >= gRectSize ) )
        return;

    uint2 fullSize;
    gIn_Depth.GetDimensions( fullSize.x, fullSize.y );
    int2 fullPos = min( int2( pixelPos.xy ) * gTexelScale + gTexelScale / 2, int2( fullSize ) - 1 );

    float depth = gIn_Depth.Load( int3( fullPos, 0 ) );
    float roughness = float( gIn_Material.Load( int3( fullPos, 0 ) ).w ) * ( 1.0 / 255.0 );
    bool skipped = depth <= gSkyDepth || roughness < gReadsFrom || roughness > gReadsTo;
    float viewZ = skipped ? gSkyViewZ : gDepthA / ( depth - gDepthB );

    NRD_SURFACE( gOut_ViewZ, pixelPos.xy ) = viewZ;
}
