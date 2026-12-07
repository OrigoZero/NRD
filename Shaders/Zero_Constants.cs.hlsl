// This software contains source code provided by NVIDIA Corporation.
//
// Zero constants pass: the per-frame part of NRD's constant blocks, computed on the GPU for the view being drawn.
//
// It is a port of what NRD's library derives from its CommonSettings on every frame ( Source/InstanceImpl.cpp,
// SetCommonSettings, AddSharedConstants_Reblur in Source/Reblur.cpp and AddSharedConstants_Sigma in Source/Sigma.cpp ), so that a denoiser whose passes stand from frame
// to frame needs neither a call into the library nor a write from the CPU: the matrices, the jitter, the Weyl rotators, the
// frustum, the frame-rate scales, the frame index, the sizes and the reset words.
//
// Inputs, all of the view being drawn:
//   gFrameView   the engine's @frame.view ( 17 float4: world-to-view, view-to-clip, the previous of both, near / far and the jitter )
//   gFrameClock  the engine's @frame.clock
//   gViewState   the state buffer of a history target: x = 1 when the view has a previous render, y = renders in a row
//   gData        word 0: the number of map entries; word 1: 1 when the denoiser restarts; words 2..7: the settings-derived
//                scalars ( stabilization strength, max accumulated frames, max fast accumulated frames, disocclusion threshold,
//                its alternate, split screen ); word 8: the number of grid entries; word 9: the pixels on a side per texel
//                of the view the denoiser works at ( 1 at the view's own size ); from word 16: the map, ( destination word,
//                source word ) pairs, then the grid entries, ( destination word, downsample, threads x, threads y ) each
//   gSizeRef     a texture of the view's size ( the scene depth )
//   gStatePrev   what this pass wrote for the view's previous render: the smoothed time step and the previous jitter
// Outputs: gOut, the constants buffer the denoiser's passes read, gArgs, the buffer the dispatches that take their grid from
// the GPU read it from, and gStateOut. A grid entry writes, at its destination word of gArgs, the three workgroup counts
// ( ceil( ceil( size / downsample ) / threads ) along x and y, and 1 ) of such a dispatch.
//
// The source of a map entry is a word of the shared block of NRD's REBLUR constants ( 0 .. 255 ), one of the words that the
// front-end passes read ( 256 and 257 hold the width and height of the view, 258 and 259 the depth coefficients A and B with
// viewZ = A / ( depth - B ) ), or a word of the shared block of NRD's SIGMA constants ( from 260, its word 0 at 260 ).

#include "NRD.hlsli"

StructuredBuffer<float4> gFrameView : register( t0 );
StructuredBuffer<float4> gFrameClock : register( t1 );
StructuredBuffer<float4> gViewState : register( t2 );
StructuredBuffer<uint> gData : register( t3 );
DepthTexture2D gSizeRef : register( t4 );
Texture2D<float4> gStatePrev : register( t5 );

RWStructuredBuffer<uint> gOut : register( u0 );
RWStructuredBuffer<uint> gArgs : register( u2 );
NRD_OUTPUT( RWTexture2D, float4, gStateOut, u, 1, NRD_RESOURCE_OUT )

#define ZW_gWorldToClip 0
#define ZW_gViewToClip 16
#define ZW_gViewToWorld 32
#define ZW_gWorldToViewPrev 48
#define ZW_gWorldToClipPrev 64
#define ZW_gWorldPrevToWorld 80
#define ZW_gRotatorPre 96
#define ZW_gRotator 100
#define ZW_gRotatorPost 104
#define ZW_gFrustum 108
#define ZW_gFrustumPrev 112
#define ZW_gCameraDelta 116
#define ZW_gViewVectorWorld 124
#define ZW_gViewVectorWorldPrev 128
#define ZW_gResourceSize 146
#define ZW_gResourceSizeInv 148
#define ZW_gResourceSizeInvPrev 150
#define ZW_gRectSize 152
#define ZW_gRectSizeInv 154
#define ZW_gRectSizePrev 156
#define ZW_gResolutionScale 158
#define ZW_gResolutionScalePrev 160
#define ZW_gJitter 162
#define ZW_gRectSizeMinusOne 174
#define ZW_gDisocclusionThreshold 176
#define ZW_gDisocclusionThresholdAlternate 177
#define ZW_gStabilizationStrength 181
#define ZW_gOrthoMode 183
#define ZW_gUnproject 184
#define ZW_gFrameRateScale 187
#define ZW_gFrameRateScaleSmoothed 188
#define ZW_gMaxAccumulatedFrameNum 193
#define ZW_gMaxFastAccumulatedFrameNum 194
#define ZW_gMinRectDimMulUnproject 203
#define ZW_gSplitScreen 205
#define ZW_gSplitScreenPrev 206
#define ZW_gCheckerboardResolveAccumSpeed 207
#define ZW_gFrameIndex 219
#define ZW_gIsRectChanged 220
#define ZW_gResetHistory 221

// The shared block of SIGMA's constants, at ZS_BASE
#define ZS_gWorldToView 0
#define ZS_gViewToClip 16
#define ZS_gWorldToClipPrev 32
#define ZS_gWorldToViewPrev 48
#define ZS_gRotator 64
#define ZS_gRotatorPost 68
#define ZS_gViewVectorWorld 72
#define ZS_gFrustum 80
#define ZS_gFrustumPrev 84
#define ZS_gCameraDelta 88
#define ZS_gResourceSizeInv 100
#define ZS_gResourceSizeInvPrev 102
#define ZS_gRectSize 104
#define ZS_gRectSizeInv 106
#define ZS_gRectSizePrev 108
#define ZS_gResolutionScale 110
#define ZS_gRectSizeMinusOne 118
#define ZS_gTilesSizeMinusOne 120
#define ZS_gOrthoMode 122
#define ZS_gUnproject 123
#define ZS_gStabilizationStrength 126
#define ZS_gCheckerboardResolveAccumSpeed 127
#define ZS_gSplitScreen 129
#define ZS_gMinRectDimMulUnproject 131
#define ZS_gFrameIndex 133
#define ZS_gIsRectChanged 134
#define ZS_WORDS 136

#define ZW_SHARED_WORDS 256
#define ZS_BASE 260
#define ZW_SOURCE_WORDS ( ZS_BASE + ZS_WORDS )
#define ZW_RECT_WIDTH 256
#define ZW_RECT_HEIGHT 257
#define ZW_DEPTH_A 258
#define ZW_DEPTH_B 259

#define ZD_MAP_COUNT 0
#define ZD_RESTART 1
#define ZD_STABILIZATION_STRENGTH 2
#define ZD_MAX_ACCUMULATED_FRAME_NUM 3
#define ZD_MAX_FAST_ACCUMULATED_FRAME_NUM 4
#define ZD_DISOCCLUSION_THRESHOLD 5
#define ZD_DISOCCLUSION_THRESHOLD_ALTERNATE 6
#define ZD_SPLIT_SCREEN 7
#define ZD_GRID_COUNT 8
#define ZD_TEXEL_SCALE 9
#define ZD_MAP 16

groupshared uint gWords[ ZW_SOURCE_WORDS ];

// A column-major 4x4 matrix as its four columns, the layout of MathLib's float4x4 and of the engine's matrices
struct Mat4
{
    float4 c0;
    float4 c1;
    float4 c2;
    float4 c3;
};

Mat4 MakeMat4( float4 a, float4 b, float4 c, float4 d )
{
    Mat4 m;
    m.c0 = a;
    m.c1 = b;
    m.c2 = c;
    m.c3 = d;
    return m;
}

float4 MulV( Mat4 m, float4 v )
{
    return m.c0 * v.x + m.c1 * v.y + m.c2 * v.z + m.c3 * v.w;
}

Mat4 MulM( Mat4 a, Mat4 b )
{
    return MakeMat4( MulV( a, b.c0 ), MulV( a, b.c1 ), MulV( a, b.c2 ), MulV( a, b.c3 ) );
}

float4 RowOf( Mat4 m, int i )
{
    if( i == 0 )
        return float4( m.c0.x, m.c1.x, m.c2.x, m.c3.x );
    if( i == 1 )
        return float4( m.c0.y, m.c1.y, m.c2.y, m.c3.y );
    if( i == 2 )
        return float4( m.c0.z, m.c1.z, m.c2.z, m.c3.z );
    return float4( m.c0.w, m.c1.w, m.c2.w, m.c3.w );
}

// The inverse of a rigid transform: the transposed rotation and the translation it takes back
Mat4 InvertOrtho( Mat4 m )
{
    float3 r0 = float3( m.c0.x, m.c1.x, m.c2.x );
    float3 r1 = float3( m.c0.y, m.c1.y, m.c2.y );
    float3 r2 = float3( m.c0.z, m.c1.z, m.c2.z );
    float3 t = m.c3.xyz;
    float3 inv = -( r0 * t.x + r1 * t.y + r2 * t.z );
    return MakeMat4( float4( r0, 0.0 ), float4( r1, 0.0 ), float4( r2, 0.0 ), float4( inv, 1.0 ) );
}

// MathLib's MvpToPlanes for a depth range of 0 to 1: the six planes of a view-projection matrix
void MvpToPlanes( Mat4 m, out float4 pl, out float4 pr, out float4 pb, out float4 pt, out float4 pn, out float4 pf, out bool reversed )
{
    float4 m0 = RowOf( m, 0 );
    float4 m1 = RowOf( m, 1 );
    float4 m2 = RowOf( m, 2 );
    float4 m3 = RowOf( m, 3 );

    float4 l = m3 + m0;
    float4 r = m3 - m0;
    float4 b = m3 + m1;
    float4 t = m3 - m1;
    float4 f = m3 - m2;
    float4 n = m2;

    l *= rsqrt( dot( l.xyz, l.xyz ) );
    r *= rsqrt( dot( r.xyz, r.xyz ) );
    b *= rsqrt( dot( b.xyz, b.xyz ) );
    t *= rsqrt( dot( t.xyz, t.xyz ) );

    n /= max( length( n.xyz ), 1e-7 );
    f /= max( length( f.xyz ), 1e-7 );

    reversed = abs( n.w ) > abs( f.w );
    if( reversed )
    {
        float4 s = n;
        n = f;
        f = s;
    }

    if( length( f.xyz ) < 1e-7 )
        f = float4( -n.x, -n.y, -n.z, f.w );

    pl = l;
    pr = r;
    pb = b;
    pt = t;
    pn = n;
    pf = f;
}

struct Projection
{
    float4 frustum;
    float projectY;
    bool leftHanded;
    bool ortho;
};

// MathLib's DecomposeProjection for a Direct3D origin and depth style: what NRD reads of a projection
Projection DecomposeProjection( Mat4 proj )
{
    float4 pl, pr, pb, pt, pn, pf;
    bool reversed;
    MvpToPlanes( proj, pl, pr, pb, pt, pn, pf, reversed );

    Projection p;
    p.ortho = proj.c3.w == 1.0;

    float nearZ = -pn.w;
    float x0 = pl.z / pl.x;
    float x1 = pr.z / pr.x;
    float y0 = pb.z / pb.y;
    float y1 = pt.z / pt.y;
    if( p.ortho )
    {
        x0 = -pl.w;
        x1 = pr.w;
        y0 = -pb.w;
        y1 = pt.w;
        if( proj.c1.y < 0.0 )
        {
            float s = y0;
            y0 = y1;
            y1 = s;
        }
    }

    float4 clip = MulV( proj, float4( 0.0, 0.0, nearZ, 1.0 ) );
    float3 col2 = p.ortho ? proj.c2.xyz * ( reversed ? -1.0 : 1.0 ) : float3( 0.0, 0.0, clip.w > 0.0 ? 1.0 : -1.0 );
    bool cmp = dot( cross( proj.c0.xyz, proj.c1.xyz ), col2 ) > 0.0;
    p.leftHanded = proj.c1.y > 0.0 ? cmp : !cmp;

    p.frustum = float4( -x0, -y1, x0 - x1, y1 - y0 );
    p.projectY = abs( 2.0 / ( y1 - y0 ) );
    return p;
}

float4 Rotator( float angle )
{
    float ca = cos( angle );
    float sa = sin( angle );
    return float4( ca, sa, -sa, ca );
}

// MathLib's Sequence::Weyl1D
float Weyl1D( float p, uint n )
{
    return frac( p + float( n * 10368889u ) / exp2( 24.0 ) );
}

void PutF( uint i, float v )
{
    gWords[ i ] = asuint( v );
}

void PutU( uint i, uint v )
{
    gWords[ i ] = v;
}

void PutF2( uint i, float2 v )
{
    PutF( i, v.x );
    PutF( i + 1, v.y );
}

void PutF4( uint i, float4 v )
{
    PutF( i, v.x );
    PutF( i + 1, v.y );
    PutF( i + 2, v.z );
    PutF( i + 3, v.w );
}

void PutMat( uint i, Mat4 m )
{
    PutF4( i, m.c0 );
    PutF4( i + 4, m.c1 );
    PutF4( i + 8, m.c2 );
    PutF4( i + 12, m.c3 );
}

float DataF( uint word )
{
    return asfloat( gData[ word ] );
}

void Compute( uint2 size )
{
    float4 clockWords = gFrameClock[ 0 ];
    float4 viewState = gViewState[ 0 ];
    float4 statePrev = gStatePrev.Load( int3( 0, 0, 0 ) );

    bool isReset = viewState.x < 0.5 || gData[ ZD_RESTART ] != 0u;
    uint frameIndex = uint( max( viewState.y, 0.0 ) );

    Mat4 worldToView = MakeMat4( gFrameView[ 0 ], gFrameView[ 1 ], gFrameView[ 2 ], gFrameView[ 3 ] );
    Mat4 viewToClip = MakeMat4( gFrameView[ 4 ], gFrameView[ 5 ], gFrameView[ 6 ], gFrameView[ 7 ] );
    Mat4 worldToViewPrev = MakeMat4( gFrameView[ 8 ], gFrameView[ 9 ], gFrameView[ 10 ], gFrameView[ 11 ] );
    Mat4 viewToClipPrev = MakeMat4( gFrameView[ 12 ], gFrameView[ 13 ], gFrameView[ 14 ], gFrameView[ 15 ] );

    // The sub-pixel offset the render carries along the image axes ( x right, y down ), and the one of the render before
    // The jitter in the pixels of the view the denoiser works at
    float2 jitter = float2( gFrameView[ 16 ].z, -gFrameView[ 16 ].w ) / float( max( gData[ ZD_TEXEL_SCALE ], 1u ) );
    float2 jitterPrev = isReset ? jitter : statePrev.yz;

    // The time step in milliseconds, the smoothed one, and the frame-rate scales
    float timeDelta = clockWords.y * 1000.0;
    if( timeDelta <= 0.0 )
        timeDelta = gFrameClock[ 2 ].x * 1000.0;
    if( timeDelta <= 0.0 )
        timeDelta = 16.6667;
    float timeDeltaSmoothed = timeDelta;
    if( !isReset )
    {
        float smoothedFps = 1000.0 / statePrev.x;
        float n = smoothedFps * 0.2;
        timeDeltaSmoothed = statePrev.x + ( timeDelta - statePrev.x ) / ( 1.0 + n );
    }
    float frameRateScale = clamp( 16.66 / timeDelta, 0.25, 4.0 );
    float frameRateScaleSmoothed = clamp( 16.66 / timeDeltaSmoothed, 0.25, 4.0 );

    // Rotators
    float anglePre = Weyl1D( 1.0 / sqrt( 2.0 ), frameIndex );
    float angle = Weyl1D( 1.0 / sqrt( 3.0 ), frameIndex );
    float4 rotatorPre = Rotator( anglePre * radians( 90.0 ) );
    float4 rotator = Rotator( angle * radians( 90.0 ) );
    float4 rotatorPost = Rotator( angle * radians( 90.0 ) + radians( 22.5 ) );

    // The projection NRD works in: left-handed. A right-handed one has its z axis flipped; the frustum is read from the result.
    Projection projection = DecomposeProjection( viewToClip );
    if( !projection.leftHanded )
    {
        viewToClip.c2 = -viewToClip.c2;
        viewToClipPrev.c2 = -viewToClipPrev.c2;
        worldToView.c0.z = -worldToView.c0.z;
        worldToView.c1.z = -worldToView.c1.z;
        worldToView.c2.z = -worldToView.c2.z;
        worldToView.c3.z = -worldToView.c3.z;
        worldToViewPrev.c0.z = -worldToViewPrev.c0.z;
        worldToViewPrev.c1.z = -worldToViewPrev.c1.z;
        worldToViewPrev.c2.z = -worldToViewPrev.c2.z;
        worldToViewPrev.c3.z = -worldToViewPrev.c3.z;
    }
    Mat4 viewToWorld = InvertOrtho( worldToView );
    Mat4 viewToWorldPrev = InvertOrtho( worldToViewPrev );

    float3 cameraPosition = viewToWorld.c3.xyz;
    float3 cameraPositionPrev = viewToWorldPrev.c3.xyz;
    float3 translationDelta = cameraPositionPrev - cameraPosition;

    // Matrices relative to the camera, which keeps their precision
    viewToWorld.c3 = float4( 0.0, 0.0, 0.0, 1.0 );
    worldToView = InvertOrtho( viewToWorld );
    viewToWorldPrev.c3 = float4( translationDelta, 1.0 );
    worldToViewPrev = InvertOrtho( viewToWorldPrev );

    Mat4 worldToClip = MulM( viewToClip, worldToView );
    Mat4 worldToClipPrev = MulM( viewToClipPrev, worldToViewPrev );

    Projection projectionNow = DecomposeProjection( viewToClip );
    Projection projectionPrev = DecomposeProjection( viewToClipPrev );

    float3 viewDirection = -viewToWorld.c2.xyz;
    float3 viewDirectionPrev = -viewToWorldPrev.c2.xyz;

    float2 rect = float2( size );
    float rectW = rect.x;
    float rectH = rect.y;
    float unproject = 1.0 / ( 0.5 * rectH * projectionNow.projectY );

    float jitterDelta = max( abs( jitter.x - jitterPrev.x ), abs( jitter.y - jitterPrev.y ) );
    float disocclusionThresholdBonus = ( 1.0 + jitterDelta ) / rectH;
    float fps = frameRateScale * 60.0;
    float nonLinearAccumSpeed = fps * 0.25 / ( 1.0 + fps * 0.25 );
    float checkerboardResolveAccumSpeed = lerp( nonLinearAccumSpeed, 0.5, jitterDelta );

    float splitScreen = DataF( ZD_SPLIT_SCREEN );

    PutMat( ZW_gWorldToClip, worldToClip );
    PutMat( ZW_gViewToClip, viewToClip );
    PutMat( ZW_gViewToWorld, viewToWorld );
    PutMat( ZW_gWorldToViewPrev, worldToViewPrev );
    PutMat( ZW_gWorldToClipPrev, worldToClipPrev );
    PutF4( ZW_gRotatorPre, rotatorPre );
    PutF4( ZW_gRotator, rotator );
    PutF4( ZW_gRotatorPost, rotatorPost );
    PutF4( ZW_gFrustum, projectionNow.frustum );
    PutF4( ZW_gFrustumPrev, projectionPrev.frustum );
    PutF4( ZW_gCameraDelta, float4( translationDelta, 0.0 ) );
    PutF4( ZW_gViewVectorWorld, float4( viewDirection, 0.0 ) );
    PutF4( ZW_gViewVectorWorldPrev, float4( viewDirectionPrev, 0.0 ) );
    PutF2( ZW_gResourceSize, rect );
    PutF2( ZW_gResourceSizeInv, 1.0 / rect );
    PutF2( ZW_gResourceSizeInvPrev, 1.0 / rect );
    PutF2( ZW_gRectSize, rect );
    PutF2( ZW_gRectSizeInv, 1.0 / rect );
    PutF2( ZW_gRectSizePrev, rect );
    PutF2( ZW_gResolutionScale, float2( 1.0, 1.0 ) );
    PutF2( ZW_gResolutionScalePrev, float2( 1.0, 1.0 ) );
    PutF2( ZW_gJitter, jitter );
    PutU( ZW_gRectSizeMinusOne, uint( size.x - 1u ) );
    PutU( ZW_gRectSizeMinusOne + 1, uint( size.y - 1u ) );
    PutF( ZW_gDisocclusionThreshold, DataF( ZD_DISOCCLUSION_THRESHOLD ) + disocclusionThresholdBonus );
    PutF( ZW_gDisocclusionThresholdAlternate, DataF( ZD_DISOCCLUSION_THRESHOLD_ALTERNATE ) + disocclusionThresholdBonus );
    PutF( ZW_gStabilizationStrength, isReset ? 0.0 : DataF( ZD_STABILIZATION_STRENGTH ) );
    PutF( ZW_gOrthoMode, projectionNow.ortho ? -1.0 : 0.0 );
    PutF( ZW_gUnproject, unproject );
    PutF( ZW_gFrameRateScale, frameRateScale );
    PutF( ZW_gFrameRateScaleSmoothed, frameRateScaleSmoothed );
    PutF( ZW_gMaxAccumulatedFrameNum, isReset ? 0.0 : DataF( ZD_MAX_ACCUMULATED_FRAME_NUM ) );
    PutF( ZW_gMaxFastAccumulatedFrameNum, isReset ? 0.0 : DataF( ZD_MAX_FAST_ACCUMULATED_FRAME_NUM ) );
    PutF( ZW_gMinRectDimMulUnproject, min( rectW, rectH ) * unproject );
    PutF( ZW_gSplitScreen, splitScreen );
    PutF( ZW_gSplitScreenPrev, isReset ? 0.0 : splitScreen );
    PutF( ZW_gCheckerboardResolveAccumSpeed, checkerboardResolveAccumSpeed );
    PutU( ZW_gFrameIndex, frameIndex );
    PutU( ZW_gIsRectChanged, 0u );
    PutU( ZW_gResetHistory, isReset ? 1u : 0u );

    // The shared block of SIGMA: the same quantities in SIGMA's layout, with the view matrix and the tiles of 16 pixels
    uint2 tiles = ( size + 15u ) / 16u;
    PutMat( ZS_BASE + ZS_gWorldToView, worldToView );
    PutMat( ZS_BASE + ZS_gViewToClip, viewToClip );
    PutMat( ZS_BASE + ZS_gWorldToClipPrev, worldToClipPrev );
    PutMat( ZS_BASE + ZS_gWorldToViewPrev, worldToViewPrev );
    PutF4( ZS_BASE + ZS_gRotator, rotator );
    PutF4( ZS_BASE + ZS_gRotatorPost, rotatorPost );
    PutF4( ZS_BASE + ZS_gViewVectorWorld, float4( viewDirection, 0.0 ) );
    PutF4( ZS_BASE + ZS_gFrustum, projectionNow.frustum );
    PutF4( ZS_BASE + ZS_gFrustumPrev, projectionPrev.frustum );
    PutF4( ZS_BASE + ZS_gCameraDelta, float4( translationDelta, 0.0 ) );
    PutF2( ZS_BASE + ZS_gResourceSizeInv, 1.0 / rect );
    PutF2( ZS_BASE + ZS_gResourceSizeInvPrev, 1.0 / rect );
    PutF2( ZS_BASE + ZS_gRectSize, rect );
    PutF2( ZS_BASE + ZS_gRectSizeInv, 1.0 / rect );
    PutF2( ZS_BASE + ZS_gRectSizePrev, rect );
    PutF2( ZS_BASE + ZS_gResolutionScale, float2( 1.0, 1.0 ) );
    PutU( ZS_BASE + ZS_gRectSizeMinusOne, uint( size.x - 1u ) );
    PutU( ZS_BASE + ZS_gRectSizeMinusOne + 1, uint( size.y - 1u ) );
    PutU( ZS_BASE + ZS_gTilesSizeMinusOne, tiles.x - 1u );
    PutU( ZS_BASE + ZS_gTilesSizeMinusOne + 1, tiles.y - 1u );
    PutF( ZS_BASE + ZS_gOrthoMode, projectionNow.ortho ? -1.0 : 0.0 );
    PutF( ZS_BASE + ZS_gUnproject, unproject );
    PutF( ZS_BASE + ZS_gStabilizationStrength, isReset ? 0.0 : DataF( ZD_STABILIZATION_STRENGTH ) );
    PutF( ZS_BASE + ZS_gCheckerboardResolveAccumSpeed, checkerboardResolveAccumSpeed );
    PutF( ZS_BASE + ZS_gSplitScreen, splitScreen );
    PutF( ZS_BASE + ZS_gMinRectDimMulUnproject, min( rectW, rectH ) * unproject );
    PutU( ZS_BASE + ZS_gFrameIndex, frameIndex );
    PutU( ZS_BASE + ZS_gIsRectChanged, 0u );

    // The words the front-end passes read: the size of the view and the depth coefficients of its projection
    float4 rawProjection2 = gFrameView[ 6 ];
    float4 rawProjection3 = gFrameView[ 7 ];
    PutU( ZW_RECT_WIDTH, size.x );
    PutU( ZW_RECT_HEIGHT, size.y );
    PutF( ZW_DEPTH_A, rawProjection3.z / abs( rawProjection2.w ) );
    PutF( ZW_DEPTH_B, rawProjection2.z / rawProjection2.w );

    NRD_SURFACE( gStateOut, int2( 0, 0 ) ) = float4( timeDeltaSmoothed, jitter.x, jitter.y, 0.0 );
}

[numthreads( 64, 1, 1 )]
void main( uint3 threadId : SV_GroupThreadID )
{
    uint w, h;
    gSizeRef.GetDimensions( w, h );

    for( uint z = threadId.x; z < ZW_SOURCE_WORDS; z += 64 )
        gWords[ z ] = 0u;

    GroupMemoryBarrierWithGroupSync();

    // The rect of the denoiser is the view's size at the size the denoiser works at
    uint texelScale = max( gData[ ZD_TEXEL_SCALE ], 1u );

    if( threadId.x == 0 )
        Compute( uint2( ( w + texelScale - 1u ) / texelScale, ( h + texelScale - 1u ) / texelScale ) );

    GroupMemoryBarrierWithGroupSync();

    uint count = gData[ ZD_MAP_COUNT ];
    for( uint i = threadId.x; i < count; i += 64 )
    {
        uint dst = gData[ ZD_MAP + i * 2 ];
        uint src = gData[ ZD_MAP + i * 2 + 1 ];
        gOut[ dst ] = gWords[ src ];
    }

    uint gridBase = ZD_MAP + count * 2;
    uint grids = gData[ ZD_GRID_COUNT ];
    for( uint g = threadId.x; g < grids; g += 64 )
    {
        uint dst = gData[ gridBase + g * 4 ];
        uint downsample = max( gData[ gridBase + g * 4 + 1 ], 1u );
        uint threadsX = max( gData[ gridBase + g * 4 + 2 ], 1u );
        uint threadsY = max( gData[ gridBase + g * 4 + 3 ], 1u );
        gArgs[ dst ] = ( ( w + downsample - 1u ) / downsample + threadsX - 1u ) / threadsX;
        gArgs[ dst + 1 ] = ( ( h + downsample - 1u ) / downsample + threadsY - 1u ) / threadsY;
        gArgs[ dst + 2 ] = 1u;
    }
}
