// This software contains source code provided by NVIDIA Corporation.
//
// The planner: asks NRD's library, on synthetic frames, what a denoiser dispatches, and describes it as data.
// See nrd_shim.h for the interface and Zero/plugin/README.md for the shape of the plan.

#include "nrd_shim.h"

#include "NRD.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

#ifndef ZERO_NRD_FORK_REVISION
#    define ZERO_NRD_FORK_REVISION "unknown"
#endif

namespace {

// ---------------------------------------------------------------------------------------------------------------------
// Small helpers

struct Json {
    std::string s;

    void raw(const char* text) { s += text; }
    void fmt(const char* format, ...) __attribute__((format(printf, 2, 3)));
    void str(const std::string& text) {
        s += '"';
        for (char c : text) {
            if (c == '"' || c == '\\')
                s += '\\';
            s += c;
        }
        s += '"';
    }
};

void Json::fmt(const char* format, ...) {
    char buffer[512];
    va_list args;
    va_start(args, format);
    vsnprintf(buffer, sizeof(buffer), format, args);
    va_end(args);
    s += buffer;
}

void Fill(ZeroNrdBuffer* out, const void* data, size_t len) {
    out->data = (uint8_t*)malloc(len ? len : 1);
    out->len = len;
    if (len)
        memcpy(out->data, data, len);
}

void FillString(ZeroNrdBuffer* out, const std::string& text) {
    Fill(out, text.data(), text.size());
}

// The tag the engine's computeShader files use for the WebGPU-core storage format that holds a texel of an NRD format.
// Zero/Scripts/build_package.py holds the same table (FORMAT_REMAP and STORAGE_FORMATS), and check_package.py compares them.
const char* StorageTag(nrd::Format f) {
    using F = nrd::Format;
    switch (f) {
        case F::R8_UNORM: case F::RG8_UNORM: case F::RGBA8_UNORM: case F::RGBA8_SRGB: return "rgba8";
        case F::R8_SNORM: case F::RG8_SNORM: case F::RGBA8_SNORM: return "rgba8snorm";
        case F::R8_UINT: case F::R16_UINT: case F::R32_UINT: return "r32u";
        case F::RG8_UINT: case F::RG16_UINT: case F::RG32_UINT: return "rg32u";
        case F::RGBA8_UINT: return "rgba8u";
        case F::R8_SINT: case F::R16_SINT: case F::R32_SINT: return "r32i";
        case F::RG8_SINT: case F::RG16_SINT: case F::RG32_SINT: return "rg32i";
        case F::RGBA8_SINT: return "rgba8i";
        case F::R16_UNORM: case F::R16_SNORM: case F::R16_SFLOAT: case F::R32_SFLOAT: return "r32f";
        case F::RG16_UNORM: case F::RG16_SNORM: case F::RG16_SFLOAT: return "rgba16f";
        case F::RGBA16_UNORM: case F::RGBA16_SNORM: case F::RGBA16_SFLOAT: return "rgba16f";
        case F::RG32_SFLOAT: return "rg32f";
        case F::RGB32_UINT: case F::RGBA32_UINT: return "rgba32u";
        case F::RGB32_SINT: case F::RGBA32_SINT: return "rgba32i";
        case F::RGB32_SFLOAT: case F::RGBA32_SFLOAT: return "rgba32f";
        case F::RGBA16_UINT: return "rgba16u";
        case F::RGBA16_SINT: return "rgba16i";
        case F::R10_G10_B10_A2_UNORM: case F::R11_G11_B10_UFLOAT: case F::R9_G9_B9_E5_UFLOAT: return "rgba16f";
        case F::R10_G10_B10_A2_UINT: return "rgba16u";
        default: return "rgba16f";
    }
}

// The format of each resource the application provides (the one Zero/Scripts/build_package.py calls USER_FORMATS)
nrd::Format UserFormat(nrd::ResourceType t) {
    using R = nrd::ResourceType;
    using F = nrd::Format;
    switch (t) {
        case R::IN_MV: case R::IN_NORMAL_ROUGHNESS: return F::RGBA16_SFLOAT;
        case R::IN_VIEWZ: return F::R32_SFLOAT;
        case R::IN_DIFF_CONFIDENCE: case R::IN_SPEC_CONFIDENCE: case R::IN_DISOCCLUSION_THRESHOLD_MIX: return F::R8_UNORM;
        case R::IN_DIFF_RADIANCE_HITDIST: case R::IN_SPEC_RADIANCE_HITDIST: return F::RGBA16_SFLOAT;
        case R::IN_DIFF_HITDIST: case R::IN_SPEC_HITDIST: return F::R8_UNORM;
        case R::IN_DIFF_DIRECTION_HITDIST: return F::RGBA8_UNORM;
        case R::IN_DIFF_SH0: case R::IN_DIFF_SH1: case R::IN_SPEC_SH0: case R::IN_SPEC_SH1: return F::RGBA16_SFLOAT;
        case R::IN_PENUMBRA: return F::R16_SFLOAT;
        case R::IN_TRANSLUCENCY: return F::RGBA8_UNORM;
        case R::IN_SIGNAL: return F::R8_UNORM;
        case R::OUT_DIFF_RADIANCE_HITDIST: case R::OUT_SPEC_RADIANCE_HITDIST: return F::RGBA16_SFLOAT;
        case R::OUT_DIFF_SH0: case R::OUT_DIFF_SH1: case R::OUT_SPEC_SH0: case R::OUT_SPEC_SH1: return F::RGBA16_SFLOAT;
        case R::OUT_DIFF_HITDIST: case R::OUT_SPEC_HITDIST: return F::R8_UNORM;
        case R::OUT_DIFF_DIRECTION_HITDIST: return F::RGBA8_UNORM;
        case R::OUT_SHADOW_TRANSLUCENCY: return F::RGBA8_UNORM;
        case R::OUT_SIGNAL: return F::R8_UNORM;
        case R::OUT_VALIDATION: return F::R32_UINT;
        default: return F::RGBA16_SFLOAT;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Requests: the denoiser, the size and the settings

struct Request {
    nrd::Denoiser denoiser = nrd::Denoiser::REBLUR_SPECULAR;
    std::string name;
    uint32_t width = 0, height = 0;
    nrd::ReblurSettings reblur = {};
    nrd::RelaxSettings relax = {};
    nrd::SigmaSettings sigma = {};
    nrd::ReferenceSettings reference = {};
    nrd::CommonSettings common = {};
    bool isReblur = false, isRelax = false, isSigma = false;

    const void* DenoiserSettings() const {
        if (isReblur)
            return &reblur;
        if (isRelax)
            return &relax;
        if (isSigma)
            return &sigma;
        return &reference;
    }
};

using Setter = void (*)(Request&, double);

struct SettingDef {
    const char* key;
    Setter set;
};

#define ZERO_SET(key, expr) {key, [](Request& r, double v) { (void)r; (void)v; expr; }}

const SettingDef kCommonSettings[] = {
    ZERO_SET("viewZScale", r.common.viewZScale = (float)v),
    ZERO_SET("denoisingRange", r.common.denoisingRange = (float)v),
    ZERO_SET("disocclusionThreshold", r.common.disocclusionThreshold = (float)v),
    ZERO_SET("disocclusionThresholdAlternate", r.common.disocclusionThresholdAlternate = (float)v),
    ZERO_SET("strandThickness", r.common.strandThickness = (float)v),
    ZERO_SET("splitScreen", r.common.splitScreen = (float)v),
    ZERO_SET("enableValidation", r.common.enableValidation = v != 0.0),
    ZERO_SET("isHistoryConfidenceAvailable", r.common.isHistoryConfidenceAvailable = v != 0.0),
    ZERO_SET("isDisocclusionThresholdMixAvailable", r.common.isDisocclusionThresholdMixAvailable = v != 0.0),
    ZERO_SET("isMotionVectorInWorldSpace", r.common.isMotionVectorInWorldSpace = v != 0.0),
    ZERO_SET("motionVectorScaleX", r.common.motionVectorScale[0] = (float)v),
    ZERO_SET("motionVectorScaleY", r.common.motionVectorScale[1] = (float)v),
    ZERO_SET("motionVectorScaleZ", r.common.motionVectorScale[2] = (float)v),
    ZERO_SET("motionVectorBiasX", r.common.motionVectorBias[0] = (float)v),
    ZERO_SET("motionVectorBiasY", r.common.motionVectorBias[1] = (float)v),
    ZERO_SET("motionVectorBiasZ", r.common.motionVectorBias[2] = (float)v),
};

const SettingDef kReblurSettings[] = {
    ZERO_SET("maxAccumulatedFrameNum", r.reblur.maxAccumulatedFrameNum = (uint32_t)v),
    ZERO_SET("maxFastAccumulatedFrameNum", r.reblur.maxFastAccumulatedFrameNum = (uint32_t)v),
    ZERO_SET("maxStabilizedFrameNum", r.reblur.maxStabilizedFrameNum = (uint32_t)v),
    ZERO_SET("historyFixFrameNum", r.reblur.historyFixFrameNum = (uint32_t)v),
    ZERO_SET("historyFixBasePixelStride", r.reblur.historyFixBasePixelStride = (uint32_t)v),
    ZERO_SET("historyFixAlternatePixelStride", r.reblur.historyFixAlternatePixelStride = (uint32_t)v),
    ZERO_SET("fastHistoryClampingSigmaScale", r.reblur.fastHistoryClampingSigmaScale = (float)v),
    ZERO_SET("diffusePrepassBlurRadius", r.reblur.diffusePrepassBlurRadius = (float)v),
    ZERO_SET("specularPrepassBlurRadius", r.reblur.specularPrepassBlurRadius = (float)v),
    ZERO_SET("minHitDistanceWeight", r.reblur.minHitDistanceWeight = (float)v),
    ZERO_SET("minBlurRadius", r.reblur.minBlurRadius = (float)v),
    ZERO_SET("maxBlurRadius", r.reblur.maxBlurRadius = (float)v),
    ZERO_SET("lobeAngleFraction", r.reblur.lobeAngleFraction = (float)v),
    ZERO_SET("roughnessFraction", r.reblur.roughnessFraction = (float)v),
    ZERO_SET("planeDistanceSensitivity", r.reblur.planeDistanceSensitivity = (float)v),
    ZERO_SET("fireflySuppressorMinRelativeScale", r.reblur.fireflySuppressorMinRelativeScale = (float)v),
    ZERO_SET("minMaterialForDiffuse", r.reblur.minMaterialForDiffuse = (float)v),
    ZERO_SET("minMaterialForSpecular", r.reblur.minMaterialForSpecular = (float)v),
    ZERO_SET("checkerboardMode", r.reblur.checkerboardMode = (nrd::CheckerboardMode)(int)v),
    ZERO_SET("hitDistanceReconstructionMode", r.reblur.hitDistanceReconstructionMode = (nrd::HitDistanceReconstructionMode)(int)v),
    ZERO_SET("enableAntiFirefly", r.reblur.enableAntiFirefly = v != 0.0),
    ZERO_SET("usePrepassOnlyForSpecularMotionEstimation", r.reblur.usePrepassOnlyForSpecularMotionEstimation = v != 0.0),
    ZERO_SET("returnHistoryLengthInsteadOfOcclusion", r.reblur.returnHistoryLengthInsteadOfOcclusion = v != 0.0),
    ZERO_SET("hitDistanceA", r.reblur.hitDistanceParameters.A = (float)v),
    ZERO_SET("hitDistanceB", r.reblur.hitDistanceParameters.B = (float)v),
    ZERO_SET("hitDistanceC", r.reblur.hitDistanceParameters.C = (float)v),
    ZERO_SET("antilagLuminanceSigmaScale", r.reblur.antilagSettings.luminanceSigmaScale = (float)v),
    ZERO_SET("antilagLuminanceSensitivity", r.reblur.antilagSettings.luminanceSensitivity = (float)v),
    ZERO_SET("responsiveRoughnessThreshold", r.reblur.responsiveAccumulationSettings.roughnessThreshold = (float)v),
    ZERO_SET("responsiveMinAccumulatedFrameNum", r.reblur.responsiveAccumulationSettings.minAccumulatedFrameNum = (uint32_t)v),
};

const SettingDef kSigmaSettings[] = {
    ZERO_SET("lightDirectionX", r.sigma.lightDirection[0] = (float)v),
    ZERO_SET("lightDirectionY", r.sigma.lightDirection[1] = (float)v),
    ZERO_SET("lightDirectionZ", r.sigma.lightDirection[2] = (float)v),
    ZERO_SET("planeDistanceSensitivity", r.sigma.planeDistanceSensitivity = (float)v),
    ZERO_SET("maxStabilizedFrameNum", r.sigma.maxStabilizedFrameNum = (uint32_t)v),
    ZERO_SET("checkerboardMode", r.sigma.checkerboardMode = (nrd::CheckerboardMode)(int)v),
};

bool ParseRequest(const char* denoiser, uint32_t w, uint32_t h, const char* const* keys, const double* values, size_t n, Request& r, std::string& error) {
    bool found = false;
    for (uint32_t d = 0; d < (uint32_t)nrd::Denoiser::MAX_NUM; d++) {
        if (strcmp(nrd::GetDenoiserString((nrd::Denoiser)d), denoiser) == 0) {
            r.denoiser = (nrd::Denoiser)d;
            found = true;
        }
    }
    if (!found) {
        error = std::string("no denoiser named '") + denoiser + "'";
        return false;
    }
    r.name = denoiser;
    if (w == 0 || h == 0 || w > 16384 || h > 16384) {
        error = "the size must be 1 to 16384 pixels each way";
        return false;
    }
    r.width = w;
    r.height = h;
    r.isReblur = r.name.rfind("REBLUR", 0) == 0;
    r.isRelax = r.name.rfind("RELAX", 0) == 0;
    r.isSigma = r.name.rfind("SIGMA", 0) == 0;
    r.common.timeDeltaBetweenFrames = 0.0f;
    for (size_t i = 0; i < n; i++) {
        bool ok = false;
        for (const SettingDef& d : kCommonSettings)
            if (strcmp(d.key, keys[i]) == 0) {
                d.set(r, values[i]);
                ok = true;
            }
        // A key the REBLUR and SIGMA families both name (planeDistanceSensitivity, maxStabilizedFrameNum) sets the
        // request's own family; a key of another family alone is refused
        bool known = false;
        for (const SettingDef& d : kReblurSettings)
            if (strcmp(d.key, keys[i]) == 0) {
                known = true;
                if (r.isReblur) {
                    d.set(r, values[i]);
                    ok = true;
                }
            }
        for (const SettingDef& d : kSigmaSettings)
            if (strcmp(d.key, keys[i]) == 0) {
                known = true;
                if (r.isSigma) {
                    d.set(r, values[i]);
                    ok = true;
                }
            }
        if (!ok && known) {
            error = std::string("the setting '") + keys[i] + "' belongs to another denoiser family, not to " + r.name;
            return false;
        }
        if (!ok) {
            error = std::string("no setting named '") + keys[i] + "'";
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// Frames

struct Res {
    nrd::DescriptorType descriptor;
    nrd::ResourceType type;
    uint16_t index;
};

struct Disp {
    std::string name;
    uint16_t pipeline = 0;
    uint16_t gridW = 0, gridH = 0;
    bool matchesPrevious = false;
    std::vector<Res> resources;
    std::vector<uint8_t> constants;
};

using DispList = std::vector<Disp>;
using FrameIn = std::vector<double>; // ZERO_NRD_FRAME_DOUBLES

void Multiply4(const double* a, const double* b, double* out) { // column-major out = a * b
    for (int c = 0; c < 4; c++)
        for (int r = 0; r < 4; r++) {
            double s = 0;
            for (int k = 0; k < 4; k++)
                s += a[k * 4 + r] * b[c * 4 + k];
            out[c * 4 + r] = s;
        }
}

void Perspective(double* m, double fovY, double aspect, double zNear, double zFar) {
    const double f = 1.0 / tan(fovY * 0.5);
    for (int i = 0; i < 16; i++)
        m[i] = 0;
    m[0] = f / aspect;
    m[5] = f;
    m[10] = zFar / (zFar - zNear);
    m[11] = 1.0;
    m[14] = -zNear * zFar / (zFar - zNear);
}

// A rigid world-to-view matrix: yaw about Y, then a translation
void WorldToView(double* m, double yaw, double tx, double ty, double tz) {
    const double c = cos(yaw), s = sin(yaw);
    for (int i = 0; i < 16; i++)
        m[i] = 0;
    m[0] = c; m[2] = -s;
    m[5] = 1.0;
    m[8] = s; m[10] = c;
    m[12] = tx; m[13] = ty; m[14] = tz; m[15] = 1.0;
}

// The synthetic camera of frame k: moves a little each frame and jitters
FrameIn BaseFrame(uint32_t k, uint32_t w, uint32_t h) {
    FrameIn f(ZERO_NRD_FRAME_DOUBLES, 0.0);
    const double aspect = (double)w / (double)h;
    Perspective(&f[0], 1.0, aspect, 0.1, 1000.0);
    Perspective(&f[16], 1.0, aspect, 0.1, 1000.0);
    WorldToView(&f[32], 0.02 * k, 0.05 * k, 0.0, 0.1 * k);
    WorldToView(&f[48], 0.02 * (k > 0 ? k - 1 : 0), 0.05 * (k > 0 ? k - 1 : 0), 0.0, 0.1 * (k > 0 ? k - 1 : 0));
    f[64] = 0.125 * (double)((k % 4) - 1.5);
    f[65] = 0.0625 * (double)(((k + 1) % 4) - 1.5);
    f[66] = 0.125 * (double)(((k + 3) % 4) - 1.5);
    f[67] = 0.0625 * (double)(((k + 0) % 4) - 1.5);
    f[68] = 16.6667;
    f[69] = (double)k;
    f[70] = 0.0;
    f[71] = (double)w;
    f[72] = (double)h;
    return f;
}

struct Driver {
    nrd::Instance* instance = nullptr;
    nrd::Identifier id = 1;
    Request request;
    uint16_t prevW = 0, prevH = 0;

    ~Driver() {
        if (instance)
            nrd::DestroyInstance(*instance);
    }

    bool Init(const Request& r, std::string& error) {
        request = r;
        nrd::DenoiserDesc d = {id, r.denoiser};
        nrd::InstanceCreationDesc creation = {};
        creation.denoisers = &d;
        creation.denoisersNum = 1;
        if (nrd::CreateInstance(creation, instance) != nrd::Result::SUCCESS) {
            error = "NRD cannot create the instance";
            return false;
        }
        if (nrd::SetDenoiserSettings(*instance, id, r.DenoiserSettings()) != nrd::Result::SUCCESS) {
            error = "NRD refuses the denoiser settings";
            return false;
        }
        return true;
    }

    const nrd::InstanceDesc& Desc() const { return *nrd::GetInstanceDesc(*instance); }

    bool Run(const FrameIn& f, DispList& out, std::string& error) {
        nrd::CommonSettings c = request.common;
        for (int i = 0; i < 16; i++) {
            c.viewToClipMatrix[i] = (float)f[i];
            c.viewToClipMatrixPrev[i] = (float)f[16 + i];
            c.worldToViewMatrix[i] = (float)f[32 + i];
            c.worldToViewMatrixPrev[i] = (float)f[48 + i];
        }
        c.cameraJitter[0] = (float)f[64];
        c.cameraJitter[1] = (float)f[65];
        c.cameraJitterPrev[0] = (float)f[66];
        c.cameraJitterPrev[1] = (float)f[67];
        c.timeDeltaBetweenFrames = (float)f[68];
        c.frameIndex = (uint32_t)f[69];
        c.accumulationMode = f[70] != 0.0 ? nrd::AccumulationMode::CLEAR_AND_RESTART : nrd::AccumulationMode::CONTINUE;
        const uint16_t w = (uint16_t)f[71], h = (uint16_t)f[72];
        c.resourceSize[0] = c.rectSize[0] = w;
        c.resourceSize[1] = c.rectSize[1] = h;
        c.resourceSizePrev[0] = c.rectSizePrev[0] = prevW ? prevW : w;
        c.resourceSizePrev[1] = c.rectSizePrev[1] = prevH ? prevH : h;
        prevW = w;
        prevH = h;
        if (nrd::SetCommonSettings(*instance, c) != nrd::Result::SUCCESS) {
            error = "NRD refuses the common settings";
            return false;
        }
        const nrd::DispatchDesc* dispatches = nullptr;
        uint32_t num = 0;
        if (nrd::GetComputeDispatches(*instance, &id, 1, dispatches, num) != nrd::Result::SUCCESS) {
            error = "NRD gives no dispatches";
            return false;
        }
        out.clear();
        for (uint32_t i = 0; i < num; i++) {
            const nrd::DispatchDesc& d = dispatches[i];
            Disp x;
            x.name = d.name ? d.name : "";
            x.pipeline = d.pipelineIndex;
            x.gridW = d.gridWidth;
            x.gridH = d.gridHeight;
            x.matchesPrevious = d.constantBufferDataMatchesPreviousDispatch;
            for (uint32_t r = 0; r < d.resourcesNum; r++)
                x.resources.push_back({d.resources[r].descriptorType, d.resources[r].type, d.resources[r].indexInPool});
            if (d.constantBufferData && d.constantBufferDataSize)
                x.constants.assign(d.constantBufferData, d.constantBufferData + d.constantBufferDataSize);
            out.push_back(std::move(x));
        }
        return true;
    }
};

bool IsClear(const Disp& d) {
    return d.name.rfind("Clear", 0) == 0;
}

// ---------------------------------------------------------------------------------------------------------------------
// The plan

struct Pair {
    uint16_t previous, current; // permanent pool indices, as the even frame uses them
};

struct Plan {
    Request request;
    DispList steadyEven, steadyOdd, firstUse, reset;
    std::vector<Pair> pairs;
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> fields; // per steady dispatch: (offset, length) of per-frame bytes
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> clearFields;
    std::vector<std::pair<uint32_t, uint32_t>> grids; // per steady dispatch: threads x, y
    std::vector<uint32_t> gridDownsample, clearGridDownsample;
    std::vector<std::pair<uint32_t, uint32_t>> clearGrids;
    std::vector<std::pair<nrd::Format, uint16_t>> permanent, transient; // format and downsample factor
};

int PairOf(const std::vector<Pair>& pairs, uint16_t permanent) {
    for (size_t i = 0; i < pairs.size(); i++)
        if (pairs[i].previous == permanent || pairs[i].current == permanent)
            return (int)i;
    return -1;
}

// A resource as the plan states it: where it lives and, for a history pair, which side of the swap it is
std::string RoleJson(const Res& r, const std::vector<Pair>& pairs, bool mirrored) {
    Json j;
    j.fmt("{\"descriptor\": \"%s\", ", r.descriptor == nrd::DescriptorType::TEXTURE ? "TEXTURE" : "STORAGE_TEXTURE");
    if (r.type == nrd::ResourceType::TRANSIENT_POOL) {
        j.fmt("\"role\": \"transient\", \"index\": %u}", (unsigned)r.index);
    } else if (r.type == nrd::ResourceType::PERMANENT_POOL) {
        int p = PairOf(pairs, r.index);
        if (p < 0) {
            j.fmt("\"role\": \"permanent\", \"index\": %u}", (unsigned)r.index);
        } else {
            bool isPrevious = pairs[p].previous == r.index;
            if (mirrored)
                isPrevious = !isPrevious;
            j.fmt("\"role\": \"history\", \"pair\": %d, \"side\": \"%s\"}", p, isPrevious ? "previous" : "current");
        }
    } else {
        j.fmt("\"role\": \"user\", \"name\": \"%s\"}", nrd::GetResourceTypeString(r.type));
    }
    return j.s;
}

bool FindPairs(const DispList& even, const DispList& odd, std::vector<Pair>& pairs, std::string& error) {
    std::map<uint16_t, uint16_t> mate;
    for (size_t i = 0; i < even.size(); i++) {
        if (even[i].resources.size() != odd[i].resources.size() || even[i].name != odd[i].name) {
            error = "the even and the odd frame dispatch different passes";
            return false;
        }
        for (size_t j = 0; j < even[i].resources.size(); j++) {
            const Res& a = even[i].resources[j];
            const Res& b = odd[i].resources[j];
            if (a.type == nrd::ResourceType::PERMANENT_POOL && b.type == nrd::ResourceType::PERMANENT_POOL && a.index != b.index) {
                auto it = mate.find(a.index);
                if (it != mate.end() && it->second != b.index) {
                    error = "a permanent texture has two mates";
                    return false;
                }
                mate[a.index] = b.index;
            }
        }
    }
    std::set<uint16_t> done;
    for (const auto& kv : mate) {
        if (done.count(kv.first))
            continue;
        const uint16_t a = kv.first, b = kv.second;
        if (!mate.count(b) || mate[b] != a) {
            error = "ping-pong textures do not swap in pairs";
            return false;
        }
        // The member that is read before it is written in the even frame is the previous side
        uint16_t previous = a, current = b;
        bool decided = false;
        for (const Disp& d : even) {
            for (const Res& r : d.resources) {
                if (r.type != nrd::ResourceType::PERMANENT_POOL || (r.index != a && r.index != b))
                    continue;
                previous = r.descriptor == nrd::DescriptorType::TEXTURE ? r.index : (r.index == a ? b : a);
                current = previous == a ? b : a;
                decided = true;
                break;
            }
            if (decided)
                break;
        }
        pairs.push_back({previous, current});
        done.insert(a);
        done.insert(b);
    }
    return true;
}

// Groups of a dispatch given the rect: ceil(ceil(rect / downsample) / threads). Answers the first downsample and threads
// that fit three sizes.
bool DeriveThreads(const uint32_t sizes[3][2], const uint16_t grids[3][2], uint32_t& tx, uint32_t& ty, uint32_t& ds) {
    static const uint32_t downsamples[] = {1, 16, 2, 4, 8};
    static const uint32_t threads[] = {16, 8, 32, 4, 2, 1, 64};
    for (uint32_t d : downsamples) {
        uint32_t found[2] = {0, 0};
        bool all = true;
        for (int axis = 0; axis < 2 && all; axis++) {
            bool axisFound = false;
            for (uint32_t t : threads) {
                bool ok = true;
                for (int k = 0; k < 3; k++)
                    if ((((sizes[k][axis] + d - 1) / d) + t - 1) / t != grids[k][axis])
                        ok = false;
                if (ok) {
                    found[axis] = t;
                    axisFound = true;
                    break;
                }
            }
            all = axisFound;
        }
        if (all) {
            tx = found[0];
            ty = found[1];
            ds = d;
            return true;
        }
    }
    return false;
}

// Frame inputs of the perturbations that find the bytes NRD writes differently from frame to frame
std::vector<FrameIn> Perturbations(uint32_t w, uint32_t h) {
    std::vector<FrameIn> v;
    const FrameIn base = BaseFrame(3, w, h);
    auto add = [&](auto&& edit) {
        FrameIn f = base;
        edit(f);
        v.push_back(f);
    };
    add([&](FrameIn& f) { Perspective(&f[0], 0.7, (double)w / h * 1.1, 0.2, 500.0); });             // view-to-clip
    add([&](FrameIn& f) { WorldToView(&f[32], 0.3, 1.5, 0.5, 2.0); });                              // world-to-view
    add([&](FrameIn& f) { Perspective(&f[16], 0.6, (double)w / h, 0.3, 400.0); });                  // previous view-to-clip
    add([&](FrameIn& f) { WorldToView(&f[48], -0.4, 0.5, 1.5, -1.0); });                            // previous world-to-view
    add([&](FrameIn& f) { f[64] += 0.2; f[65] -= 0.15; });                                          // jitter
    add([&](FrameIn& f) { f[66] -= 0.2; f[67] += 0.15; });                                          // previous jitter
    add([&](FrameIn& f) { f[68] = 33.3; });                                                          // time step
    add([&](FrameIn& f) { f[69] += 2.0; });                                                          // frame index
    add([&](FrameIn& f) { f[70] = 1.0; });                                                           // reset
    return v;
}

bool BuildPlan(const Request& req, Plan& plan, std::string& error) {
    plan.request = req;
    const uint32_t w = req.width, h = req.height;

    // The steady frames: 0 is the first use, 1 and 3 are odd, 2 is even
    DispList l[4];
    {
        Driver d;
        if (!d.Init(req, error))
            return false;
        const nrd::InstanceDesc& desc = d.Desc();
        for (uint32_t i = 0; i < desc.permanentPoolSize; i++)
            plan.permanent.push_back({desc.permanentPool[i].format, desc.permanentPool[i].downsampleFactor});
        for (uint32_t i = 0; i < desc.transientPoolSize; i++)
            plan.transient.push_back({desc.transientPool[i].format, desc.transientPool[i].downsampleFactor});
        for (uint32_t k = 0; k < 4; k++)
            if (!d.Run(BaseFrame(k, w, h), l[k], error))
                return false;
    }
    plan.firstUse = l[0];
    plan.steadyEven = l[2];
    plan.steadyOdd = l[1];
    if (l[1].size() != l[3].size() || l[2].size() != l[1].size()) {
        error = "the steady frames dispatch different numbers of passes";
        return false;
    }
    for (size_t i = 0; i < l[1].size(); i++)
        if (l[1][i].name != l[3][i].name || l[1][i].pipeline != l[3][i].pipeline) {
            error = "two odd frames differ";
            return false;
        }
    {
        Driver d;
        DispList scratch;
        if (!d.Init(req, error))
            return false;
        for (uint32_t k = 0; k < 3; k++)
            if (!d.Run(BaseFrame(k, w, h), scratch, error))
                return false;
        FrameIn f = BaseFrame(3, w, h);
        f[70] = 1.0;
        if (!d.Run(f, plan.reset, error))
            return false;
    }
    if (!FindPairs(plan.steadyEven, plan.steadyOdd, plan.pairs, error))
        return false;

    // The odd frame is the even frame under the history swap
    for (size_t i = 0; i < plan.steadyEven.size(); i++) {
        const Disp& a = plan.steadyEven[i];
        const Disp& b = plan.steadyOdd[i];
        if (a.pipeline != b.pipeline) {
            error = "the odd frame runs other pipelines than the even frame";
            return false;
        }
        for (size_t j = 0; j < a.resources.size(); j++)
            if (RoleJson(a.resources[j], plan.pairs, false) != RoleJson(b.resources[j], plan.pairs, true)) {
                error = "the odd frame is not the mirror of the even frame under the history swap";
                return false;
            }
    }

    // Grid rules from three sizes
    const uint32_t sizes[3][2] = {{w, h}, {w + w / 2 + 3, h + h / 3 + 5}, {w * 3 / 4 + 1, h * 2 / 3 + 7}};
    std::vector<DispList> bySize(3);
    std::vector<DispList> firstBySize(3);
    for (int k = 0; k < 3; k++) {
        Driver d;
        if (!d.Init(req, error))
            return false;
        DispList lists[3];
        for (uint32_t f = 0; f < 3; f++)
            if (!d.Run(BaseFrame(f, sizes[k][0], sizes[k][1]), lists[f], error))
                return false;
        firstBySize[k] = lists[0];
        bySize[k] = lists[2];
    }
    for (size_t i = 0; i < plan.steadyEven.size(); i++) {
        uint16_t g[3][2];
        for (int k = 0; k < 3; k++) {
            if (bySize[k].size() != plan.steadyEven.size() || bySize[k][i].pipeline != plan.steadyEven[i].pipeline) {
                error = "the dispatch list depends on the size";
                return false;
            }
            g[k][0] = bySize[k][i].gridW;
            g[k][1] = bySize[k][i].gridH;
        }
        uint32_t tx = 0, ty = 0, ds = 1;
        if (!DeriveThreads(sizes, g, tx, ty, ds)) {
            error = "the groups of " + plan.steadyEven[i].name + " are not the rect divided by a fixed workgroup";
            return false;
        }
        plan.grids.push_back({tx, ty});
        plan.gridDownsample.push_back(ds);
    }
    size_t clears = 0;
    while (clears < plan.firstUse.size() && IsClear(plan.firstUse[clears]))
        clears++;
    for (size_t i = 0; i < clears; i++) {
        uint16_t g[3][2];
        for (int k = 0; k < 3; k++) {
            if (firstBySize[k].size() <= i || !IsClear(firstBySize[k][i])) {
                error = "the clear list depends on the size";
                return false;
            }
            g[k][0] = firstBySize[k][i].gridW;
            g[k][1] = firstBySize[k][i].gridH;
        }
        uint32_t tx = 0, ty = 0, ds = 1;
        if (!DeriveThreads(sizes, g, tx, ty, ds)) {
            error = "the groups of a clear are not the size divided by a fixed workgroup";
            return false;
        }
        plan.clearGrids.push_back({tx, ty});
        plan.clearGridDownsample.push_back(ds);
    }

    // The bytes that change from frame to frame: compare each perturbation of frame 3 with frame 3
    plan.fields.assign(plan.steadyEven.size(), {});
    plan.clearFields.assign(clears, {});
    std::vector<std::set<uint32_t>> changed(plan.steadyEven.size());
    for (const FrameIn& p : Perturbations(w, h)) {
        Driver d;
        DispList scratch, out;
        if (!d.Init(req, error))
            return false;
        for (uint32_t k = 0; k < 3; k++)
            if (!d.Run(BaseFrame(k, w, h), scratch, error))
                return false;
        if (!d.Run(p, out, error))
            return false;
        // A reset frame starts with the clears; compare the steady passes at its end
        if (out.size() < l[3].size())
            continue;
        const size_t skip = out.size() - l[3].size();
        for (size_t i = 0; i < l[3].size(); i++) {
            const Disp& a = l[3][i];
            const Disp& b = out[skip + i];
            if (a.name != b.name || a.constants.size() != b.constants.size())
                continue;
            for (size_t o = 0; o + 4 <= a.constants.size(); o += 4)
                if (memcmp(&a.constants[o], &b.constants[o], 4) != 0)
                    changed[i].insert((uint32_t)o);
        }
    }
    // A change of size: the first-use frame at another size
    {
        std::vector<std::set<uint32_t>> clearChanged(clears);
        const DispList& other = firstBySize[1];
        for (size_t i = 0; i < clears && i < other.size(); i++)
            for (size_t o = 0; o + 4 <= plan.firstUse[i].constants.size() && o + 4 <= other[i].constants.size(); o += 4)
                if (memcmp(&plan.firstUse[i].constants[o], &other[i].constants[o], 4) != 0)
                    clearChanged[i].insert((uint32_t)o);
        // the steady passes too
        for (size_t i = 0; i < plan.steadyEven.size(); i++)
            for (size_t o = 0; o + 4 <= plan.steadyEven[i].constants.size() && o + 4 <= bySize[1][i].constants.size(); o += 4)
                if (memcmp(&plan.steadyEven[i].constants[o], &bySize[1][i].constants[o], 4) != 0)
                    changed[i].insert((uint32_t)o);
        // the clear block of a frame also changes with the frame index: none of the clear fields is an input of the rest
        for (size_t i = 0; i < clears; i++) {
            uint32_t start = 0, len = 0;
            for (uint32_t o : clearChanged[i]) {
                if (len && start + len == o)
                    len += 4;
                else {
                    if (len)
                        plan.clearFields[i].push_back({start, len});
                    start = o;
                    len = 4;
                }
            }
            if (len)
                plan.clearFields[i].push_back({start, len});
        }
    }
    for (size_t i = 0; i < changed.size(); i++) {
        uint32_t start = 0, len = 0;
        for (uint32_t o : changed[i]) {
            if (len && start + len == o)
                len += 4;
            else {
                if (len)
                    plan.fields[i].push_back({start, len});
                start = o;
                len = 4;
            }
        }
        if (len)
            plan.fields[i].push_back({start, len});
    }
    return true;
}

void ZeroFields(std::vector<uint8_t>& block, const std::vector<std::pair<uint32_t, uint32_t>>& fields) {
    for (const auto& f : fields)
        for (uint32_t o = 0; o < f.second && f.first + o < block.size(); o++)
            block[f.first + o] = 0;
}

const char* TagOf(const Plan& p, const Res& r) {
    if (r.type == nrd::ResourceType::PERMANENT_POOL)
        return StorageTag(p.permanent[r.index].first);
    if (r.type == nrd::ResourceType::TRANSIENT_POOL)
        return StorageTag(p.transient[r.index].first);
    return StorageTag(UserFormat(r.type));
}

void EmitDispatch(const Plan& p, Json& j, std::vector<uint8_t>& constants, const Disp& d, const std::pair<uint32_t, uint32_t>& threads, uint32_t downsample,
                  const std::vector<std::pair<uint32_t, uint32_t>>& fields, bool mirrored) {
    while (constants.size() % 16)
        constants.push_back(0);
    const uint32_t offset = (uint32_t)constants.size();
    std::vector<uint8_t> block = d.constants;
    ZeroFields(block, fields);
    constants.insert(constants.end(), block.begin(), block.end());
    j.raw("{\"name\": ");
    j.str(d.name);
    j.fmt(", \"pipeline\": %u, \"grid\": {\"kind\": \"threads\", \"downsample\": %u, \"x\": %u, \"y\": %u}, \"constants\": {\"offset\": %u, \"length\": %u}, \"frameFields\": [",
          (unsigned)d.pipeline, downsample, threads.first, threads.second, offset, (unsigned)block.size());
    for (size_t i = 0; i < fields.size(); i++)
        j.fmt("%s{\"offset\": %u, \"length\": %u}", i ? ", " : "", fields[i].first, fields[i].second);
    j.raw("], \"storage\": [");
    bool first = true;
    for (const Res& r : d.resources) {
        if (r.descriptor != nrd::DescriptorType::STORAGE_TEXTURE)
            continue;
        j.fmt("%s\"%s\"", first ? "" : ", ", TagOf(p, r));
        first = false;
    }
    j.raw("], \"resources\": [");
    for (size_t i = 0; i < d.resources.size(); i++) {
        j.raw(i ? ", " : "");
        j.raw(RoleJson(d.resources[i], p.pairs, mirrored).c_str());
    }
    j.raw("]}");
}

bool SameShape(const Disp& a, const Disp& b) {
    if (a.name != b.name || a.pipeline != b.pipeline || a.resources.size() != b.resources.size())
        return false;
    for (size_t i = 0; i < a.resources.size(); i++)
        if (a.resources[i].descriptor != b.resources[i].descriptor || a.resources[i].type != b.resources[i].type || a.resources[i].index != b.resources[i].index)
            return false;
    return true;
}

void PlanJson(const Plan& p, Json& j, std::vector<uint8_t>& constants) {
    const nrd::LibraryDesc& lib = *nrd::GetLibraryDesc();
    j.fmt("{\"nrdVersion\": \"%u.%u.%u\", \"forkRevision\": \"%s\", \"denoiser\": \"%s\", \"size\": [%u, %u],\n", (unsigned)lib.versionMajor,
          (unsigned)lib.versionMinor, (unsigned)lib.versionBuild, ZERO_NRD_FORK_REVISION, p.request.name.c_str(), p.request.width, p.request.height);
    j.raw(" \"pool\": {\"permanent\": [");
    for (size_t i = 0; i < p.permanent.size(); i++) {
        const int pr = PairOf(p.pairs, (uint16_t)i);
        j.fmt("%s{\"index\": %zu, \"storage\": \"%s\", \"downsample\": %u, \"pair\": %d, \"side\": \"%s\"}", i ? ", " : "", i,
              StorageTag(p.permanent[i].first), (unsigned)p.permanent[i].second, pr,
              pr < 0 ? "" : (p.pairs[pr].previous == i ? "previous" : "current"));
    }
    j.raw("], \"transient\": [");
    for (size_t i = 0; i < p.transient.size(); i++)
        j.fmt("%s{\"index\": %zu, \"storage\": \"%s\", \"downsample\": %u}", i ? ", " : "", i, StorageTag(p.transient[i].first), (unsigned)p.transient[i].second);
    j.raw("]},\n \"pairs\": [");
    for (size_t i = 0; i < p.pairs.size(); i++)
        j.fmt("%s{\"id\": %zu, \"previous\": %u, \"current\": %u}", i ? ", " : "", i, (unsigned)p.pairs[i].previous, (unsigned)p.pairs[i].current);
    j.raw("],\n");
    // What the constants pass (Zero/Shaders/Zero_Constants.cs.hlsl) takes from the settings: the words of a block that depend on the
    // reset flag take these values on a frame that continues, and the thresholds the jitter adds to
    if (p.request.isReblur) {
        const nrd::ReblurSettings& rs = p.request.reblur;
        const float maxAccumulated = (float)std::min(rs.maxAccumulatedFrameNum, nrd::REBLUR_MAX_HISTORY_FRAME_NUM);
        const float stabilization = (float)rs.maxStabilizedFrameNum / (1.0f + (float)rs.maxStabilizedFrameNum);
        j.fmt(" \"constantsParams\": {\"stabilizationStrength\": %.9g, \"maxAccumulatedFrameNum\": %.9g, \"maxFastAccumulatedFrameNum\": %.9g, "
              "\"disocclusionThreshold\": %.9g, \"disocclusionThresholdAlternate\": %.9g, \"splitScreen\": %.9g, "
              "\"denoisingRange\": %.9g, \"hitDistanceA\": %.9g, \"hitDistanceB\": %.9g, \"hitDistanceC\": %.9g},\n",
              stabilization, maxAccumulated, (float)rs.maxFastAccumulatedFrameNum, p.request.common.disocclusionThreshold,
              p.request.common.disocclusionThresholdAlternate, p.request.common.splitScreen, p.request.common.denoisingRange,
              rs.hitDistanceParameters.A, rs.hitDistanceParameters.B, rs.hitDistanceParameters.C);
    } else if (p.request.isSigma) {
        const nrd::SigmaSettings& ss = p.request.sigma;
        const float frames = (float)std::min(ss.maxStabilizedFrameNum, nrd::SIGMA_MAX_HISTORY_FRAME_NUM);
        j.fmt(" \"constantsParams\": {\"stabilizationStrength\": %.9g, \"splitScreen\": %.9g, \"denoisingRange\": %.9g},\n",
              frames / (1.0f + frames), p.request.common.splitScreen, p.request.common.denoisingRange);
    }
    j.raw(" \"dispatches\": [");
    for (size_t i = 0; i < p.steadyEven.size(); i++) {
        j.raw(i ? ",\n  " : "\n  ");
        EmitDispatch(p, j, constants, p.steadyEven[i], p.grids[i], p.gridDownsample[i], p.fields[i], false);
    }
    j.raw("],\n \"firstUse\": {\"clears\": [");
    size_t clears = 0;
    while (clears < p.firstUse.size() && IsClear(p.firstUse[clears]))
        clears++;
    for (size_t i = 0; i < clears; i++) {
        j.raw(i ? ",\n  " : "\n  ");
        EmitDispatch(p, j, constants, p.firstUse[i], p.clearGrids[i], p.clearGridDownsample[i], p.clearFields[i], false);
    }
    j.raw("]},\n \"reset\": {\"clears\": [");
    size_t resetClears = 0;
    while (resetClears < p.reset.size() && IsClear(p.reset[resetClears]))
        resetClears++;
    for (size_t i = 0; i < resetClears && i < p.clearGrids.size(); i++) {
        j.raw(i ? ",\n  " : "\n  ");
        EmitDispatch(p, j, constants, p.reset[i], p.clearGrids[i], p.clearGridDownsample[i], p.clearFields[i], false);
    }
    // For each steady dispatch: does a reset change only its constants?
    j.fmt("], \"sameClearsAsFirstUse\": %s, \"steadyAfterClears\": [", resetClears == clears ? "true" : "false");
    const size_t steady = p.steadyOdd.size();
    const bool tail = p.reset.size() >= resetClears + steady;
    for (size_t i = 0; i < steady; i++) {
        const char* kind = "missing";
        if (tail) {
            const Disp& r = p.reset[resetClears + i];
            if (SameShape(r, p.steadyOdd[i]))
                kind = r.constants == p.steadyOdd[i].constants ? "same" : "constantsOnly";
            else
                kind = "different";
        }
        j.fmt("%s\"%s\"", i ? ", " : "", kind);
    }
    j.raw("]}\n}\n");
}

} // namespace

extern "C" {

int zero_nrd_plan(const char* denoiser, uint32_t width, uint32_t height, const char* const* keys, const double* values, size_t settingsNum,
                  ZeroNrdBuffer* json, ZeroNrdBuffer* constants, ZeroNrdBuffer* error) {
    *json = {};
    *constants = {};
    *error = {};
    std::string err;
    Request req;
    Plan plan;
    if (!ParseRequest(denoiser, width, height, keys, values, settingsNum, req, err) || !BuildPlan(req, plan, err)) {
        FillString(error, err);
        return 1;
    }
    Json j;
    std::vector<uint8_t> bytes;
    PlanJson(plan, j, bytes);
    FillString(json, j.s);
    Fill(constants, bytes.data(), bytes.size());
    return 0;
}

int zero_nrd_reference_constants(const char* denoiser, uint32_t width, uint32_t height, const char* const* keys, const double* values, size_t settingsNum,
                                 const double* frames, size_t framesNum, ZeroNrdBuffer* json, ZeroNrdBuffer* constants, ZeroNrdBuffer* error) {
    *json = {};
    *constants = {};
    *error = {};
    std::string err;
    Request req;
    if (!ParseRequest(denoiser, width, height, keys, values, settingsNum, req, err)) {
        FillString(error, err);
        return 1;
    }
    Driver d;
    if (!d.Init(req, err)) {
        FillString(error, err);
        return 1;
    }
    Json j;
    std::vector<uint8_t> bytes;
    j.raw("{\"frames\": [");
    for (size_t k = 0; k < framesNum; k++) {
        FrameIn f(frames + k * ZERO_NRD_FRAME_DOUBLES, frames + (k + 1) * ZERO_NRD_FRAME_DOUBLES);
        DispList list;
        if (!d.Run(f, list, err)) {
            FillString(error, err);
            return 1;
        }
        j.raw(k ? ", [" : "[");
        for (size_t i = 0; i < list.size(); i++) {
            while (bytes.size() % 4)
                bytes.push_back(0);
            j.raw(i ? ", {\"name\": " : "{\"name\": ");
            j.str(list[i].name);
            j.fmt(", \"pipeline\": %u, \"offset\": %zu, \"length\": %zu}", (unsigned)list[i].pipeline, bytes.size(), list[i].constants.size());
            bytes.insert(bytes.end(), list[i].constants.begin(), list[i].constants.end());
        }
        j.raw("]");
    }
    j.raw("]}\n");
    FillString(json, j.s);
    Fill(constants, bytes.data(), bytes.size());
    return 0;
}

int zero_nrd_describe(ZeroNrdBuffer* json) {
    const nrd::LibraryDesc& lib = *nrd::GetLibraryDesc();
    Json j;
    j.fmt("{\"nrdVersion\": \"%u.%u.%u\", \"forkRevision\": \"%s\", \"denoisers\": [", (unsigned)lib.versionMajor, (unsigned)lib.versionMinor,
          (unsigned)lib.versionBuild, ZERO_NRD_FORK_REVISION);
    for (uint32_t i = 0; i < lib.supportedDenoisersNum; i++)
        j.fmt("%s\"%s\"", i ? ", " : "", nrd::GetDenoiserString(lib.supportedDenoisers[i]));
    j.raw("], \"settings\": {\"common\": [");
    bool first = true;
    for (const SettingDef& d : kCommonSettings) {
        j.fmt("%s\"%s\"", first ? "" : ", ", d.key);
        first = false;
    }
    j.raw("], \"reblur\": [");
    first = true;
    for (const SettingDef& d : kReblurSettings) {
        j.fmt("%s\"%s\"", first ? "" : ", ", d.key);
        first = false;
    }
    j.raw("], \"sigma\": [");
    first = true;
    for (const SettingDef& d : kSigmaSettings) {
        j.fmt("%s\"%s\"", first ? "" : ", ", d.key);
        first = false;
    }
    j.raw("]}}\n");
    FillString(json, j.s);
    return 0;
}

void zero_nrd_free(ZeroNrdBuffer* buffer) {
    free(buffer->data);
    buffer->data = nullptr;
    buffer->len = 0;
}

} // extern "C"
