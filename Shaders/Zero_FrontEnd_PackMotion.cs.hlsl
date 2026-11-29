// This software contains source code provided by NVIDIA Corporation.
//
// Zero front end: writes NRD's IN_MV, the motion of each pixel, from the engine's scene motion channel when the denoiser works
// at a size below the view's. A texel of the output stands for the pixel at its centre of the channel, which is gTexelScale pixels on a
// side per texel larger; at the view's own size the channel is NRD's input as it is and this pass does not run.

#include "NRD.hlsli"

NRD_CONSTANTS_START( ZeroPackMotionConstants )
    NRD_CONSTANT( int2, gRectSize )
    NRD_CONSTANT( int, gTexelScale )
NRD_CONSTANTS_END

NRD_INPUT( Texture2D, float2, gIn_Motion, t, 0, NRD_RESOURCE_IN )

NRD_OUTPUT( RWTexture2D, float4, gOut_Motion, u, 0, NRD_RESOURCE_OUT )

[numthreads( 16, 16, 1 )]
void main( uint3 pixelPos : SV_DispatchThreadID )
{
    if( any( int2( pixelPos.xy ) >= gRectSize ) )
        return;

    uint2 fullSize;
    gIn_Motion.GetDimensions( fullSize.x, fullSize.y );
    int2 fullPos = min( int2( pixelPos.xy ) * gTexelScale + gTexelScale / 2, int2( fullSize ) - 1 );

    NRD_SURFACE( gOut_Motion, pixelPos.xy ) = float4( gIn_Motion.Load( int3( fullPos, 0 ) ), 0.0, 0.0 );
}
