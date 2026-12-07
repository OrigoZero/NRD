// This software contains source code provided by NVIDIA Corporation.
//
// nrd_dump: writes what NRD's library itself states about a denoiser as JSON: the instance description (pipelines,
// their resource ranges and constant sizes, the texture pools) and, for a few frames, the dispatch list with each
// dispatch's resources, grid and constant bytes. The Zero shader generator reads the pipelines and pools from it
// to give every generated shader binding the format of the resource NRD binds there; the planner plugin's tests
// compare their output with it.
//
//   nrd_dump <out.json> <width> <height> [--constants] <DENOISER_NAME>...

#include "NRD.h"

#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static const char* const kFormatNames[] = {
    "R8_UNORM", "R8_SNORM", "R8_UINT", "R8_SINT", "RG8_UNORM", "RG8_SNORM", "RG8_UINT", "RG8_SINT", "RGBA8_UNORM",
    "RGBA8_SNORM", "RGBA8_UINT", "RGBA8_SINT", "RGBA8_SRGB", "R16_UNORM", "R16_SNORM", "R16_UINT", "R16_SINT",
    "R16_SFLOAT", "RG16_UNORM", "RG16_SNORM", "RG16_UINT", "RG16_SINT", "RG16_SFLOAT", "RGBA16_UNORM",
    "RGBA16_SNORM", "RGBA16_UINT", "RGBA16_SINT", "RGBA16_SFLOAT", "R32_UINT", "R32_SINT", "R32_SFLOAT", "RG32_UINT",
    "RG32_SINT", "RG32_SFLOAT", "RGB32_UINT", "RGB32_SINT", "RGB32_SFLOAT", "RGBA32_UINT", "RGBA32_SINT",
    "RGBA32_SFLOAT", "R10_G10_B10_A2_UNORM", "R10_G10_B10_A2_UINT", "R11_G11_B10_UFLOAT", "R9_G9_B9_E5_UFLOAT",
};
static_assert(sizeof(kFormatNames) / sizeof(kFormatNames[0]) == (size_t)nrd::Format::MAX_NUM, "format names");

static const char* const kNormalEncodingNames[] = {
    "RGBA8_UNORM", "RGBA8_SNORM", "R10_G10_B10_A2_UNORM", "RGBA16_UNORM", "RGBA16_SNORM",
};
static const char* const kRoughnessEncodingNames[] = {"SQ_LINEAR", "LINEAR", "SQRT_LINEAR"};

static FILE* g_out = nullptr;

static void Put(const char* format, ...) __attribute__((format(printf, 1, 2)));
static void Put(const char* format, ...) {
    va_list args;
    va_start(args, format);
    vfprintf(g_out, format, args);
    va_end(args);
}

static void PutString(const char* text) {
    fputc('"', g_out);
    for (const char* c = text; *c; c++) {
        if (*c == '"' || *c == '\\')
            fputc('\\', g_out);
        fputc(*c, g_out);
    }
    fputc('"', g_out);
}

static void PutHex(const uint8_t* data, uint32_t size) {
    static const char digits[] = "0123456789abcdef";
    fputc('"', g_out);
    for (uint32_t i = 0; i < size; i++) {
        fputc(digits[data[i] >> 4], g_out);
        fputc(digits[data[i] & 15], g_out);
    }
    fputc('"', g_out);
}

static void Fail(const char* what, nrd::Result result) {
    fprintf(stderr, "nrd_dump: %s failed (%u)\n", what, (unsigned)result);
    exit(2);
}

static void SetMatrixPerspective(float* m, float fovY, float aspect, float zNear, float zFar) {
    // Column-major, right-handed view space looking down +z (NRD's convention: viewZ grows with distance), clip z = z / w
    const float f = 1.0f / tanf(fovY * 0.5f);
    memset(m, 0, sizeof(float) * 16);
    m[0] = f / aspect;
    m[5] = f;
    m[10] = zFar / (zFar - zNear);
    m[11] = 1.0f;
    m[14] = -zNear * zFar / (zFar - zNear);
}

static void SetMatrixIdentity(float* m) {
    memset(m, 0, sizeof(float) * 16);
    m[0] = m[5] = m[10] = m[15] = 1.0f;
}

static bool IsDenoiserOf(const char* name, const char* prefix) {
    return strncmp(name, prefix, strlen(prefix)) == 0;
}

static void DumpDispatches(nrd::Instance& instance, nrd::Identifier identifier, bool withConstants) {
    const nrd::DispatchDesc* dispatches = nullptr;
    uint32_t dispatchesNum = 0;
    nrd::Result result = nrd::GetComputeDispatches(instance, &identifier, 1, dispatches, dispatchesNum);
    if (result != nrd::Result::SUCCESS)
        Fail("GetComputeDispatches", result);

    Put("[");
    for (uint32_t i = 0; i < dispatchesNum; i++) {
        const nrd::DispatchDesc& d = dispatches[i];
        Put("%s\n        {\"name\": ", i ? "," : "");
        PutString(d.name ? d.name : "");
        Put(", \"pipelineIndex\": %u, \"grid\": [%u, %u], \"constantBufferDataSize\": %u, \"matchesPrevious\": %s, \"resources\": [",
            (unsigned)d.pipelineIndex, (unsigned)d.gridWidth, (unsigned)d.gridHeight, (unsigned)d.constantBufferDataSize,
            d.constantBufferDataMatchesPreviousDispatch ? "true" : "false");
        for (uint32_t r = 0; r < d.resourcesNum; r++) {
            const nrd::ResourceDesc& res = d.resources[r];
            Put("%s{\"descriptor\": \"%s\", \"type\": \"%s\", \"index\": %u}", r ? ", " : "",
                res.descriptorType == nrd::DescriptorType::TEXTURE ? "TEXTURE" : "STORAGE_TEXTURE",
                nrd::GetResourceTypeString(res.type), (unsigned)res.indexInPool);
        }
        Put("]");
        if (withConstants && d.constantBufferData && d.constantBufferDataSize) {
            Put(", \"constants\": ");
            PutHex(d.constantBufferData, d.constantBufferDataSize);
        }
        Put("}");
    }
    Put("\n      ]");
}

static void DumpDenoiser(nrd::Denoiser denoiser, uint16_t width, uint16_t height, bool withConstants) {
    const nrd::Identifier identifier = 1;
    nrd::DenoiserDesc denoiserDesc = {identifier, denoiser};
    nrd::InstanceCreationDesc creationDesc = {};
    creationDesc.denoisers = &denoiserDesc;
    creationDesc.denoisersNum = 1;

    nrd::Instance* instance = nullptr;
    nrd::Result result = nrd::CreateInstance(creationDesc, instance);
    if (result != nrd::Result::SUCCESS)
        Fail("CreateInstance", result);

    const char* name = nrd::GetDenoiserString(denoiser);
    const nrd::InstanceDesc& desc = *nrd::GetInstanceDesc(*instance);

    Put("    {\n      \"name\": \"%s\",\n      \"width\": %u,\n      \"height\": %u,\n", name, (unsigned)width, (unsigned)height);
    Put("      \"instance\": {\n        \"constantBufferMaxDataSize\": %u,\n        \"constantBufferRegisterIndex\": %u,\n",
        (unsigned)desc.constantBufferMaxDataSize, (unsigned)desc.constantBufferRegisterIndex);
    Put("        \"constantBufferAndSamplersSpaceIndex\": %u,\n        \"resourcesSpaceIndex\": %u,\n",
        (unsigned)desc.constantBufferAndSamplersSpaceIndex, (unsigned)desc.resourcesSpaceIndex);
    Put("        \"samplers\": [");
    for (uint32_t i = 0; i < desc.samplersNum; i++)
        Put("%s\"%s\"", i ? ", " : "", desc.samplers[i] == nrd::Sampler::NEAREST_CLAMP ? "NEAREST_CLAMP" : "LINEAR_CLAMP");
    Put("],\n        \"pipelines\": [");
    for (uint32_t i = 0; i < desc.pipelinesNum; i++) {
        const nrd::PipelineDesc& p = desc.pipelines[i];
        Put("%s\n          {\"shaderIdentifier\": ", i ? "," : "");
        PutString(p.shaderIdentifier);
        Put(", \"hasConstantData\": %s, \"ranges\": [", p.hasConstantData ? "true" : "false");
        for (uint32_t r = 0; r < p.resourceRangesNum; r++)
            Put("%s{\"descriptor\": \"%s\", \"num\": %u}", r ? ", " : "",
                p.resourceRanges[r].descriptorType == nrd::DescriptorType::TEXTURE ? "TEXTURE" : "STORAGE_TEXTURE",
                (unsigned)p.resourceRanges[r].descriptorsNum);
        Put("]}");
    }
    Put("\n        ],\n        \"permanentPool\": [");
    for (uint32_t i = 0; i < desc.permanentPoolSize; i++)
        Put("%s{\"format\": \"%s\", \"downsample\": %u}", i ? ", " : "", kFormatNames[(size_t)desc.permanentPool[i].format],
            (unsigned)desc.permanentPool[i].downsampleFactor);
    Put("],\n        \"transientPool\": [");
    for (uint32_t i = 0; i < desc.transientPoolSize; i++)
        Put("%s{\"format\": \"%s\", \"downsample\": %u}", i ? ", " : "", kFormatNames[(size_t)desc.transientPool[i].format],
            (unsigned)desc.transientPool[i].downsampleFactor);
    Put("]\n      },\n      \"frames\": [");

    nrd::CommonSettings common = {};
    SetMatrixPerspective(common.viewToClipMatrix, 1.0f, (float)width / (float)height, 0.1f, 1000.0f);
    memcpy(common.viewToClipMatrixPrev, common.viewToClipMatrix, sizeof(common.viewToClipMatrix));
    SetMatrixIdentity(common.worldToViewMatrix);
    SetMatrixIdentity(common.worldToViewMatrixPrev);
    common.resourceSize[0] = common.resourceSizePrev[0] = common.rectSize[0] = common.rectSizePrev[0] = width;
    common.resourceSize[1] = common.resourceSizePrev[1] = common.rectSize[1] = common.rectSizePrev[1] = height;
    common.timeDeltaBetweenFrames = 16.6667f;

    nrd::ReblurSettings reblur = {};
    nrd::RelaxSettings relax = {};
    nrd::SigmaSettings sigma = {};
    nrd::ReferenceSettings reference = {};
    const void* settings = nullptr;
    if (IsDenoiserOf(name, "REBLUR"))
        settings = &reblur;
    else if (IsDenoiserOf(name, "RELAX"))
        settings = &relax;
    else if (IsDenoiserOf(name, "SIGMA"))
        settings = &sigma;
    else
        settings = &reference;
    result = nrd::SetDenoiserSettings(*instance, identifier, settings);
    if (result != nrd::Result::SUCCESS)
        Fail("SetDenoiserSettings", result);

    // The frames show the ping-pong parity (0, 1, 2), the restart, and the dispatches the other settings add: every
    // reconstruction mode, a view without the pre-pass and the stabilization, and the validation overlay with the
    // split screen and the optional inputs. Together they run every pipeline the denoiser creates.
    struct Frame {
        const char* label;
        nrd::AccumulationMode mode;
        nrd::HitDistanceReconstructionMode reconstruction;
        float prepassRadius;
        uint32_t maxStabilizedFrameNum;
        bool validation;
    };
    const Frame frames[] = {
        {"frame0", nrd::AccumulationMode::CONTINUE, nrd::HitDistanceReconstructionMode::OFF, 50.0f, 63, false},
        {"frame1", nrd::AccumulationMode::CONTINUE, nrd::HitDistanceReconstructionMode::OFF, 50.0f, 63, false},
        {"frame2", nrd::AccumulationMode::CONTINUE, nrd::HitDistanceReconstructionMode::OFF, 50.0f, 63, false},
        {"restart", nrd::AccumulationMode::CLEAR_AND_RESTART, nrd::HitDistanceReconstructionMode::OFF, 50.0f, 63, false},
        {"reconstruct3x3", nrd::AccumulationMode::CONTINUE, nrd::HitDistanceReconstructionMode::AREA_3X3, 50.0f, 63, false},
        {"reconstruct5x5", nrd::AccumulationMode::CONTINUE, nrd::HitDistanceReconstructionMode::AREA_5X5, 50.0f, 63, false},
        {"reconstruct5x5NoPrepass", nrd::AccumulationMode::CONTINUE, nrd::HitDistanceReconstructionMode::AREA_5X5, 0.0f, 63, false},
        {"noPrepassNoStabilization", nrd::AccumulationMode::CONTINUE, nrd::HitDistanceReconstructionMode::OFF, 0.0f, 0, false},
        {"validation", nrd::AccumulationMode::CONTINUE, nrd::HitDistanceReconstructionMode::OFF, 50.0f, 63, true},
    };
    const bool isReblur = IsDenoiserOf(name, "REBLUR");
    const bool isSigma = IsDenoiserOf(name, "SIGMA");
    for (uint32_t f = 0; f < sizeof(frames) / sizeof(frames[0]); f++) {
        // SIGMA has no pre-pass and no reconstruction; its frame without the stabilization runs the other post-blur
        if (!isReblur && f > 3 && f < 8 && !(isSigma && f == 7))
            continue;
        common.frameIndex = f;
        common.accumulationMode = frames[f].mode;
        common.enableValidation = frames[f].validation;
        common.splitScreen = frames[f].validation ? 0.5f : 0.0f;
        common.isHistoryConfidenceAvailable = frames[f].validation;
        common.isDisocclusionThresholdMixAvailable = frames[f].validation;
        if (isReblur) {
            reblur.hitDistanceReconstructionMode = frames[f].reconstruction;
            reblur.diffusePrepassBlurRadius = reblur.specularPrepassBlurRadius = frames[f].prepassRadius;
            reblur.maxStabilizedFrameNum = frames[f].maxStabilizedFrameNum;
            result = nrd::SetDenoiserSettings(*instance, identifier, settings);
            if (result != nrd::Result::SUCCESS)
                Fail("SetDenoiserSettings", result);
        }
        if (isSigma) {
            sigma.maxStabilizedFrameNum = frames[f].maxStabilizedFrameNum ? nrd::SigmaSettings().maxStabilizedFrameNum : 0;
            result = nrd::SetDenoiserSettings(*instance, identifier, settings);
            if (result != nrd::Result::SUCCESS)
                Fail("SetDenoiserSettings", result);
        }
        result = nrd::SetCommonSettings(*instance, common);
        if (result != nrd::Result::SUCCESS)
            Fail("SetCommonSettings", result);
        Put("%s\n        {\"label\": \"%s\", \"dispatches\": ", f ? "," : "", frames[f].label);
        DumpDispatches(*instance, identifier, withConstants);
        Put("}");
    }
    Put("\n      ]\n    }");

    nrd::DestroyInstance(*instance);
}

int main(int argc, char** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: nrd_dump <out.json> <width> <height> [--constants] <DENOISER_NAME>...\n");
        return 1;
    }
    g_out = fopen(argv[1], "wb");
    if (!g_out) {
        fprintf(stderr, "nrd_dump: cannot write %s\n", argv[1]);
        return 1;
    }
    const uint16_t width = (uint16_t)atoi(argv[2]);
    const uint16_t height = (uint16_t)atoi(argv[3]);
    bool withConstants = false;
    std::vector<nrd::Denoiser> denoisers;
    for (int i = 4; i < argc; i++) {
        if (strcmp(argv[i], "--constants") == 0) {
            withConstants = true;
            continue;
        }
        bool found = false;
        for (uint32_t d = 0; d < (uint32_t)nrd::Denoiser::MAX_NUM; d++) {
            if (strcmp(nrd::GetDenoiserString((nrd::Denoiser)d), argv[i]) == 0) {
                denoisers.push_back((nrd::Denoiser)d);
                found = true;
            }
        }
        if (!found) {
            fprintf(stderr, "nrd_dump: no denoiser named %s\n", argv[i]);
            return 1;
        }
    }

    const nrd::LibraryDesc& library = *nrd::GetLibraryDesc();
    Put("{\n  \"nrdVersion\": \"%u.%u.%u\",\n  \"normalEncoding\": \"%s\",\n  \"roughnessEncoding\": \"%s\",\n  \"denoisers\": [\n",
        (unsigned)library.versionMajor, (unsigned)library.versionMinor, (unsigned)library.versionBuild,
        kNormalEncodingNames[(size_t)library.normalEncoding], kRoughnessEncodingNames[(size_t)library.roughnessEncoding]);
    for (size_t i = 0; i < denoisers.size(); i++) {
        if (i)
            Put(",\n");
        DumpDenoiser(denoisers[i], width, height, withConstants);
    }
    Put("\n  ]\n}\n");
    fclose(g_out);
    return 0;
}
