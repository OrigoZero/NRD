// This software contains source code provided by NVIDIA Corporation.
//
// Zero front end: writes NRD's IN_NORMAL_ROUGHNESS from the depth of the render being drawn, for a denoiser that runs
// before the pass that shades has drawn this render's surfaces ( the g-buffer's normal then still holds the previous
// render's ). The normal is the one the depth states: the surface the signal's rays started from.
//
// The world-space normal is the cross product of the surface's tangents along the two screen axes, each taken toward the
// neighbour on that axis whose depth stands closest to the centre's, so a silhouette does not tilt the normal of the
// surface in front of it toward the one behind; it is turned to face the camera. A surface whose tangents are degenerate
// takes the direction toward the camera along the pixel's ray, and a pixel showing nothing ( 0, 0, 1 ), as
// Zero_FrontEnd_PackNormalRoughness writes for a pixel with no normal.
// The engine's depth is reversed ( 1 at the near plane, 0 for the sky ); a depth sample's world point is the inverse
// view-projection of the camera that drew it ( gFrameCamera[ 0 .. 3 ], its columns, the engine's @frame.camera ) applied to
// the sample's normalized device coordinates ( x and y from -1 to 1 with y up, z the depth ).
// The perceptual roughness is the last 8-bit lane of the "scene material" channel, NRD's "linear roughness" as in
// Zero_FrontEnd_PackNormalRoughness.
// The view the signal is held at: a texel of the output stands for the pixel at its centre of the engine's channels, which are
// gTexelScale pixels on a side per texel larger ( 1 when the denoiser works at the view's own size ); its tangents are taken
// between that pixel and the pixels beside it.

#include "NRD.hlsli"

NRD_CONSTANTS_START( ZeroPackNormalFromDepthConstants )
    NRD_CONSTANT( int2, gRectSize )
    NRD_CONSTANT( int, gTexelScale )
NRD_CONSTANTS_END

DepthTexture2D gIn_Depth : register( t0, space0 );
NRD_INPUT( Texture2D, uint4, gIn_Material, t, 1, NRD_RESOURCE_IN )
StructuredBuffer<float4> gFrameCamera : register( t2 );

NRD_OUTPUT( RWTexture2D, float4, gOut_NormalRoughness, u, 0, NRD_RESOURCE_OUT )

// The world point under the centre of the pixel `p` of a view `size` pixels in size, at `depth`
float3 WorldAt( int2 p, uint2 size, float depth )
{
    float2 uv = ( float2( p ) + 0.5 ) / float2( size );
    float4 h = gFrameCamera[ 0 ] * ( uv.x * 2.0 - 1.0 ) + gFrameCamera[ 1 ] * ( 1.0 - uv.y * 2.0 ) + gFrameCamera[ 2 ] * depth + gFrameCamera[ 3 ];
    return h.xyz / h.w;
}

// The tangent along one screen axis: toward the neighbour on that axis whose depth stands closest to the centre's, or zero
// where neither side holds a surface
float3 AxisTangent( int2 p, int2 stepDir, uint2 size, float3 centre, float depth )
{
    int2 hi = int2( size ) - 1;
    int2 a = clamp( p + stepDir, 0, hi );
    int2 b = clamp( p - stepDir, 0, hi );
    float da = gIn_Depth.Load( int3( a, 0 ) );
    float db = gIn_Depth.Load( int3( b, 0 ) );
    bool forwardOk = da > 0.0 && any( a != p );
    bool backwardOk = db > 0.0 && any( b != p );
    if( forwardOk && ( !backwardOk || abs( da - depth ) <= abs( db - depth ) ) )
        return WorldAt( a, size, da ) - centre;
    if( backwardOk )
        return centre - WorldAt( b, size, db );
    return 0.0;
}

[numthreads( 16, 16, 1 )]
void main( uint3 pixelPos : SV_DispatchThreadID )
{
    if( any( int2( pixelPos.xy ) >= gRectSize ) )
        return;

    uint2 fullSize;
    gIn_Depth.GetDimensions( fullSize.x, fullSize.y );
    int2 fullPos = min( int2( pixelPos.xy ) * gTexelScale + gTexelScale / 2, int2( fullSize ) - 1 );

    float roughness = float( gIn_Material.Load( int3( fullPos, 0 ) ).w ) * ( 1.0 / 255.0 );

    float depth = gIn_Depth.Load( int3( fullPos, 0 ) );
    float3 n = float3( 0, 0, 1 );
    if( depth > 0.0 )
    {
        float3 centre = WorldAt( fullPos, fullSize, depth );
        // Toward the camera along the pixel's own ray: the near plane's point on it, which serves a perspective and an
        // orthographic camera alike
        float3 toward = WorldAt( fullPos, fullSize, 1.0 ) - centre;
        float3 tx = AxisTangent( fullPos, int2( 1, 0 ), fullSize, centre, depth );
        float3 ty = AxisTangent( fullPos, int2( 0, 1 ), fullSize, centre, depth );
        float3 c = cross( ty, tx );
        float len = length( c );
        if( len < 1e-12 )
            n = normalize( toward );
        else
        {
            n = c / len;
            if( dot( n, toward ) < 0.0 )
                n = -n;
        }
    }

    NRD_SURFACE( gOut_NormalRoughness, pixelPos.xy ) = NRD_FrontEnd_PackNormalAndRoughness( n, roughness, 0.0 );
}
