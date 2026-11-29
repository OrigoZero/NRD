// This software contains source code provided by NVIDIA Corporation.
//
// The WebGPU-core profile of NRD's HLSL, read when a shader is compiled with NRD_WGSL defined (NRD.hlsli includes this
// file). Slang compiles the shader to WGSL and the generator (Zero/Scripts/build_package.py) turns the result into a
// computeShader asset.
//
// What the profile states:
//  - Every NRD_OUTPUT is a write-only storage texture of an explicit format. The generator names the format of the
//    resource NRD binds at each storage register as the define NRD_ZERO_FMT_u<register> (a Slang image format tag such
//    as rgba16f, r32f, r32ui, rgba8).
//  - A register of NRD_ZERO_READ_ONLY_OUTPUT_BASE or more, declared as a texture, stands for the storage register of
//    ( register - NRD_ZERO_READ_ONLY_OUTPUT_BASE ): an output that the shader only reads.

#ifndef NRD_ZERO_WGSL_INCLUDED
#define NRD_ZERO_WGSL_INCLUDED

#define NRD_ZERO_READ_ONLY_OUTPUT_BASE                                                  100

#define NRD_ZERO_STRINGIFY_( x )                                                        #x
#define NRD_ZERO_STRINGIFY( x )                                                         NRD_ZERO_STRINGIFY_( x )
#define NRD_ZERO_PASTE_( a, b )                                                         a ## b
#define NRD_ZERO_PASTE( a, b )                                                          NRD_ZERO_PASTE_( a, b )

// Stored through NRD_SURFACE( name, pos ) = value, the way every other NRD output is written
extension<T : ITexelElement> WTexture2D<T>
{
    __subscript( uint2 pos ) -> T
    {
        [nonmutating] set { this.Store( pos, newValue ); }
    }

    __subscript( int2 pos ) -> T
    {
        [nonmutating] set { this.Store( uint2( pos ), newValue ); }
    }
}

#define NRD_ZERO_STORAGE_OUTPUT( dataType, name, reg, binding ) \
    [format( NRD_ZERO_STRINGIFY( NRD_ZERO_PASTE( NRD_ZERO_FMT_, NRD_ZERO_PASTE( reg, binding ) ) ) )] \
    WTexture2D<dataType> name : register( NRD_ZERO_PASTE( reg, binding ), NRD_ZERO_PASTE( space, NRD_RESOURCES_SPACE_INDEX ) );

// An output the shader reads back as well. Only the 32-bit single channel formats allow it (r32uint here).
#define NRD_ZERO_READ_WRITE_OUTPUT( dataType, name, reg, binding ) \
    [format( "r32ui" )] \
    RWTexture2D<dataType> name : register( NRD_ZERO_PASTE( reg, binding ), NRD_ZERO_PASTE( space, NRD_RESOURCES_SPACE_INDEX ) );

// A texture the profile keeps in a storage buffer of 32-bit words, one a pixel, row by row (the pitch is the resource width)
#define NRD_ZERO_BUFFER_OUTPUT( name, reg, binding ) \
    RWStructuredBuffer<uint> name : register( NRD_ZERO_PASTE( reg, binding ), NRD_ZERO_PASTE( space, NRD_RESOURCES_SPACE_INDEX ) );

#define NRD_ZERO_BUFFER_INPUT( name, reg, binding ) \
    StructuredBuffer<uint> name : register( NRD_ZERO_PASTE( reg, binding ), NRD_ZERO_PASTE( space, NRD_RESOURCES_SPACE_INDEX ) );

#define NRD_ZERO_BUFFER_PIXEL( pos ) ( uint( ( pos ).y ) * uint( gResourceSize.x ) + uint( ( pos ).x ) )

// A linear tap with the clamp-to-edge addressing of gLinearClamp. The profile cannot state the format of a texture
// that a helper takes as a parameter, and a 32-bit float texture is not filterable on every device (float32-filterable),
// so the taps of a single channel texture are four loads and the weights the sampler would apply. The taps of a texture
// of four channels use the sampler.
float Zero_SampleLinearClamp( Texture2D<float> tex, SamplerState smp, float2 uv )
{
    uint width, height;
    tex.GetDimensions( width, height );
    int2 hi = int2( width, height ) - 1;
    float2 p = uv * float2( width, height ) - 0.5;
    float2 f = frac( p );
    int2 i0 = int2( floor( p ) );
    float v00 = tex[ clamp( i0, 0, hi ) ];
    float v10 = tex[ clamp( i0 + int2( 1, 0 ), 0, hi ) ];
    float v01 = tex[ clamp( i0 + int2( 0, 1 ), 0, hi ) ];
    float v11 = tex[ clamp( i0 + int2( 1, 1 ), 0, hi ) ];
    return lerp( lerp( v00, v10, f.x ), lerp( v01, v11, f.x ), f.y );
}

float4 Zero_SampleLinearClamp( Texture2D<float4> tex, SamplerState smp, float2 uv )
{
    return tex.SampleLevel( smp, uv, 0 );
}

#define NRD_SAMPLE_LINEAR( tex, uv ) Zero_SampleLinearClamp( tex, gLinearClamp, uv )

// The four texels textureGather returns, read as four loads. A gather pairs its texture with a sampler, and a texture of a
// format that cannot be filtered (r32float, r32uint) is not paired with a filtering sampler, which is what a compute pass of
// the engine declares every sampler to be. The texels come in the order of GatherRed: ( i0, j1 ), ( i1, j1 ), ( i1, j0 ),
// ( i0, j0 ) of the 2x2 footprint around the coordinate, clamped to the edge.
extension Texture2D<float>
{
    float4 ZeroGatherRed( SamplerState smp, float2 uv, int2 offset = int2( 0, 0 ) )
    {
        uint width, height;
        this.GetDimensions( width, height );
        int2 hi = int2( width, height ) - 1;
        int2 b = int2( floor( uv * float2( width, height ) - 0.5 ) ) + offset;
        int2 p0 = clamp( b, 0, hi );
        int2 p1 = clamp( b + 1, 0, hi );
        return float4( this.Load( int3( p0.x, p1.y, 0 ) ), this.Load( int3( p1.x, p1.y, 0 ) ), this.Load( int3( p1.x, p0.y, 0 ) ), this.Load( int3( p0.x, p0.y, 0 ) ) );
    }
}

extension Texture2D<uint>
{
    uint4 ZeroGatherRed( SamplerState smp, float2 uv, int2 offset = int2( 0, 0 ) )
    {
        uint width, height;
        this.GetDimensions( width, height );
        int2 hi = int2( width, height ) - 1;
        int2 b = int2( floor( uv * float2( width, height ) - 0.5 ) ) + offset;
        int2 p0 = clamp( b, 0, hi );
        int2 p1 = clamp( b + 1, 0, hi );
        return uint4( this.Load( int3( p0.x, p1.y, 0 ) ), this.Load( int3( p1.x, p1.y, 0 ) ), this.Load( int3( p1.x, p0.y, 0 ) ), this.Load( int3( p0.x, p0.y, 0 ) ) );
    }
}

#define GatherRed ZeroGatherRed

// Four unorm8 channels in one 32-bit word, the layout of rgba8unorm
uint Zero_PackRgba8( float4 v )
{
    uint4 q = uint4( saturate( v ) * 255.0 + 0.5 );
    return q.x | ( q.y << 8 ) | ( q.z << 16 ) | ( q.w << 24 );
}

float4 Zero_UnpackRgba8( uint p )
{
    return float4( uint4( p, p >> 8, p >> 16, p >> 24 ) & 255 ) * ( 1.0 / 255.0 );
}

#endif
