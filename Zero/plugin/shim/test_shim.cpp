// This software contains source code provided by NVIDIA Corporation.
//
// Host tests of the planner (spec step 2.3 to 2.6). The test includes the shim source, so it can read the plan structures,
// and compares them with what NRD's public API answers when the test calls it itself.

#include "nrd_shim.cpp"

#include <cstdio>

static int g_failures = 0;
static int g_checks = 0;

#define CHECK(cond, ...) \
    do { \
        g_checks++; \
        if (!(cond)) { \
            g_failures++; \
            printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            printf(__VA_ARGS__); \
            printf("\n"); \
        } \
    } while (0)

static bool MakePlan(const char* denoiser, uint32_t w, uint32_t h, Plan& plan, std::string& error) {
    Request req;
    return ParseRequest(denoiser, w, h, nullptr, nullptr, 0, req, error) && BuildPlan(req, plan, error);
}

// NRD's public API, called directly for the frames of the plan
static void RawFrames(const Request& req, std::vector<FrameIn> frames, std::vector<DispList>& out) {
    nrd::Instance* instance = nullptr;
    nrd::DenoiserDesc d = {1, req.denoiser};
    nrd::InstanceCreationDesc cd = {};
    cd.denoisers = &d;
    cd.denoisersNum = 1;
    CHECK(nrd::CreateInstance(cd, instance) == nrd::Result::SUCCESS, "create");
    CHECK(nrd::SetDenoiserSettings(*instance, 1, req.DenoiserSettings()) == nrd::Result::SUCCESS, "settings");
    uint16_t pw = 0, ph = 0;
    for (const FrameIn& f : frames) {
        nrd::CommonSettings c = req.common;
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
        c.resourceSizePrev[0] = c.rectSizePrev[0] = pw ? pw : w;
        c.resourceSizePrev[1] = c.rectSizePrev[1] = ph ? ph : h;
        pw = w;
        ph = h;
        CHECK(nrd::SetCommonSettings(*instance, c) == nrd::Result::SUCCESS, "common");
        const nrd::DispatchDesc* dd = nullptr;
        uint32_t n = 0;
        CHECK(nrd::GetComputeDispatches(*instance, &d.identifier, 1, dd, n) == nrd::Result::SUCCESS, "dispatches");
        DispList list;
        for (uint32_t i = 0; i < n; i++) {
            Disp x;
            x.name = dd[i].name;
            x.pipeline = dd[i].pipelineIndex;
            for (uint32_t r = 0; r < dd[i].resourcesNum; r++)
                x.resources.push_back({dd[i].resources[r].descriptorType, dd[i].resources[r].type, dd[i].resources[r].indexInPool});
            x.constants.assign(dd[i].constantBufferData, dd[i].constantBufferData + dd[i].constantBufferDataSize);
            list.push_back(x);
        }
        out.push_back(list);
    }
    nrd::DestroyInstance(*instance);
}

static bool SameLists(const DispList& a, const DispList& b, bool constants) {
    if (a.size() != b.size())
        return false;
    for (size_t i = 0; i < a.size(); i++) {
        if (!SameShape(a[i], b[i]))
            return false;
        if (constants && a[i].constants != b[i].constants)
            return false;
    }
    return true;
}

static void TestDispatchLists(const char* denoiser) {
    printf("-- %s: the plan against NRD's own dispatches (2.3)\n", denoiser);
    Plan plan;
    std::string error;
    CHECK(MakePlan(denoiser, 1280, 720, plan, error), "plan failed: %s", error.c_str());
    if (!error.empty())
        return;

    std::vector<FrameIn> frames;
    for (uint32_t k = 0; k < 4; k++)
        frames.push_back(BaseFrame(k, 1280, 720));
    std::vector<DispList> raw;
    RawFrames(plan.request, frames, raw);
    CHECK(SameLists(raw[0], plan.firstUse, true), "frame 0 differs from the first-use list");
    CHECK(SameLists(raw[1], plan.steadyOdd, true), "frame 1 differs from the odd list");
    CHECK(SameLists(raw[2], plan.steadyEven, true), "frame 2 differs from the even list");

    std::vector<FrameIn> resetFrames = {frames[0], frames[1], frames[2], frames[3]};
    resetFrames[3][70] = 1.0;
    std::vector<DispList> rawReset;
    RawFrames(plan.request, resetFrames, rawReset);
    CHECK(SameLists(rawReset[3], plan.reset, true), "the reset frame differs from NRD's");

    // The even and odd lists have the same names, and differ in roles only by the swap
    CHECK(plan.steadyEven.size() == plan.steadyOdd.size(), "even and odd lists differ in length");
    bool sameNames = true, someRoleDiffers = false;
    for (size_t i = 0; i < plan.steadyEven.size(); i++) {
        sameNames = sameNames && plan.steadyEven[i].name == plan.steadyOdd[i].name;
        for (size_t j = 0; j < plan.steadyEven[i].resources.size(); j++)
            if (plan.steadyEven[i].resources[j].index != plan.steadyOdd[i].resources[j].index)
                someRoleDiffers = true;
    }
    CHECK(sameNames, "even and odd names differ");
    CHECK(someRoleDiffers || plan.pairs.empty(), "the lists never swap a pair");
    printf("   %zu steady dispatches, %zu clears at first use, %zu history pairs\n", plan.steadyEven.size(), plan.firstUse.size() - plan.steadyEven.size(), plan.pairs.size());
}

static std::string ShapeKey(const Plan& p) {
    std::string key;
    for (size_t i = 0; i < p.steadyEven.size(); i++) {
        key += p.steadyEven[i].name + "|" + std::to_string(p.steadyEven[i].pipeline) + "|" + std::to_string(p.gridDownsample[i]) + "/" + std::to_string(p.grids[i].first) + "x" + std::to_string(p.grids[i].second) + "|";
        for (const Res& r : p.steadyEven[i].resources)
            key += RoleJson(r, p.pairs, false);
        key += "\n";
    }
    return key;
}

static void TestResolutionIndependence(const char* denoiser) {
    printf("-- %s: 1280x720 against 1920x1080 (2.4)\n", denoiser);
    Plan a, b;
    std::string error;
    CHECK(MakePlan(denoiser, 1280, 720, a, error), "%s", error.c_str());
    CHECK(MakePlan(denoiser, 1920, 1080, b, error), "%s", error.c_str());
    CHECK(ShapeKey(a) == ShapeKey(b), "the dispatch lists, roles or grid rules differ between the sizes");
    bool constantsDiffer = false, gridsDiffer = false;
    for (size_t i = 0; i < a.steadyEven.size(); i++) {
        constantsDiffer = constantsDiffer || a.steadyEven[i].constants != b.steadyEven[i].constants;
        gridsDiffer = gridsDiffer || a.steadyEven[i].gridW != b.steadyEven[i].gridW;
    }
    CHECK(constantsDiffer && gridsDiffer, "only constants and grid sizes may differ, and they do");
    CHECK(a.fields == b.fields, "the per-frame fields differ between the sizes");
}

static void TestReset(const char* denoiser) {
    printf("-- %s: the reset plan against the steady plan (2.5)\n", denoiser);
    Plan p;
    std::string error;
    CHECK(MakePlan(denoiser, 1280, 720, p, error), "%s", error.c_str());
    size_t clears = 0;
    while (clears < p.reset.size() && IsClear(p.reset[clears]))
        clears++;
    CHECK(p.reset.size() == clears + p.steadyOdd.size(), "the reset frame dispatches %zu passes after %zu clears, a steady frame dispatches %zu", p.reset.size() - clears, clears, p.steadyOdd.size());
    for (size_t i = 0; i < p.steadyOdd.size() && clears + i < p.reset.size(); i++) {
        const Disp& r = p.reset[clears + i];
        const char* kind = !SameShape(r, p.steadyOdd[i]) ? "DIFFERENT" : (r.constants == p.steadyOdd[i].constants ? "same" : "constants only");
        printf("   %-44s %s\n", p.steadyOdd[i].name.c_str(), kind);
        CHECK(SameShape(r, p.steadyOdd[i]), "reset changes the dispatch %s beyond its constants", p.steadyOdd[i].name.c_str());
    }
    CHECK(SameLists(DispList(p.reset.begin(), p.reset.begin() + clears), DispList(p.firstUse.begin(), p.firstUse.begin() + std::min(clears, p.firstUse.size())), false), "the clears of a reset are not the clears of the first use");
    printf("   %zu clear dispatches precede the passes of a reset\n", clears);
}

static void TestFrameFields(const char* denoiser) {
    printf("-- %s: the per-frame constant fields (2.6)\n", denoiser);
    Plan p;
    std::string error;
    CHECK(MakePlan(denoiser, 1280, 720, p, error), "%s", error.c_str());

    // Every field word changes in at least one perturbation (by construction), and no other word may change in a long walk
    // of the camera, the jitter, the time step and the frame index
    Request req = p.request;
    Driver d;
    CHECK(d.Init(req, error), "%s", error.c_str());
    std::vector<DispList> history;
    uint32_t rng = 12345;
    auto rnd = [&]() { rng = rng * 1664525u + 1013904223u; return (double)(rng >> 8) / (double)(1 << 24); };
    size_t uncovered = 0, compared = 0;
    double prevWorldToView[16] = {};
    for (uint32_t k = 0; k < 12; k++) {
        FrameIn f = BaseFrame(k, 1280, 720);
        WorldToView(&f[32], rnd() - 0.5, rnd() * 3.0, rnd(), rnd() * 4.0);
        if (k > 0)
            memcpy(&f[48], prevWorldToView, sizeof(prevWorldToView));
        memcpy(prevWorldToView, &f[32], sizeof(prevWorldToView));
        f[64] = rnd() * 0.5 - 0.25;
        f[65] = rnd() * 0.5 - 0.25;
        f[68] = 8.0 + rnd() * 30.0;
        DispList list;
        CHECK(d.Run(f, list, error), "%s", error.c_str());
        if (k >= 3 && list.size() == p.steadyOdd.size() && history[k - 2].size() == list.size()) {
            const DispList& prev = history[k - 2]; // same parity
            for (size_t i = 0; i < list.size(); i++) {
                for (size_t o = 0; o + 4 <= list[i].constants.size() && o + 4 <= prev[i].constants.size(); o += 4) {
                    if (memcmp(&list[i].constants[o], &prev[i].constants[o], 4) == 0)
                        continue;
                    compared++;
                    bool covered = false;
                    for (const auto& fld : p.fields[i])
                        if (o >= fld.first && o < fld.first + fld.second)
                            covered = true;
                    if (!covered) {
                        uncovered++;
                        printf("   uncovered change: %s at byte %zu\n", list[i].name.c_str(), o);
                    }
                }
            }
        }
        history.push_back(list);
    }
    CHECK(uncovered == 0, "%zu changed words are not covered by a reported field", uncovered);
    size_t fieldWords = 0;
    for (const auto& dispatch : p.fields)
        for (const auto& fld : dispatch)
            fieldWords += fld.second / 4;
    printf("   %zu words changed over the walk, all covered; %zu field words reported over %zu dispatches\n", compared, fieldWords, p.fields.size());
    CHECK(fieldWords > 0, "no per-frame field was found");
}

static void TestErrors() {
    printf("-- errors name what is wrong (4.3)\n");
    Request r;
    std::string error;
    const char* keys[] = {"noSuchSetting"};
    double values[] = {1.0};
    CHECK(!ParseRequest("REBLUR_SPECULAR", 1280, 720, keys, values, 1, r, error) && error.find("noSuchSetting") != std::string::npos, "the unknown key is not named: %s", error.c_str());
    Request r2;
    const char* keys2[] = {"maxAccumulatedFrameNum"};
    CHECK(!ParseRequest("SIGMA_SHADOW", 1280, 720, keys2, values, 1, r2, error) && error.find("maxAccumulatedFrameNum") != std::string::npos, "a REBLUR key on SIGMA is not named: %s", error.c_str());
    Request r3;
    CHECK(!ParseRequest("NOT_A_DENOISER", 1280, 720, nullptr, nullptr, 0, r3, error) && error.find("NOT_A_DENOISER") != std::string::npos, "the unknown denoiser is not named: %s", error.c_str());
}

// The settings of each denoiser family reach its own settings, and the plan states what the constants pass takes from them
static void TestSettings(const char* denoiser) {
    printf("-- %s: the settings of its family and the constants parameters\n", denoiser);
    std::string error;
    const bool isSigma = strncmp(denoiser, "SIGMA", 5) == 0;
    const char* shared[] = {"maxStabilizedFrameNum", "planeDistanceSensitivity"};
    double sharedValues[] = {3.0, 0.05};
    Request r;
    CHECK(ParseRequest(denoiser, 1280, 720, shared, sharedValues, 2, r, error), "the keys both families name are refused: %s", error.c_str());
    if (isSigma)
        CHECK(r.sigma.maxStabilizedFrameNum == 3 && r.sigma.planeDistanceSensitivity == 0.05f, "the keys did not reach SIGMA's settings");
    else
        CHECK(r.reblur.maxStabilizedFrameNum == 3 && r.reblur.planeDistanceSensitivity == 0.05f, "the keys did not reach REBLUR's settings");
    const char* other[] = {isSigma ? "maxAccumulatedFrameNum" : "lightDirectionX"};
    double otherValues[] = {1.0};
    Request r2;
    CHECK(!ParseRequest(denoiser, 1280, 720, other, otherValues, 1, r2, error) && error.find(other[0]) != std::string::npos
              && error.find("another denoiser family") != std::string::npos,
          "a key of the other family is not refused by name: %s", error.c_str());

    ZeroNrdBuffer json = {}, constants = {}, err = {};
    const int rc = zero_nrd_plan(denoiser, 1280, 720, shared, sharedValues, 2, &json, &constants, &err);
    std::string text(json.data ? (const char*)json.data : "", json.len);
    CHECK(rc == 0, "the plan failed: %.*s", (int)err.len, err.data ? (const char*)err.data : "");
    // 3 stabilized frames: a strength of 3 / 4
    CHECK(text.find("\"constantsParams\": {\"stabilizationStrength\": 0.75") != std::string::npos, "the plan states no stabilization strength of 0.75");
    CHECK(text.find("\"denoisingRange\"") != std::string::npos && text.find("\"splitScreen\"") != std::string::npos, "the plan states no denoising range or split screen");
    zero_nrd_free(&json);
    zero_nrd_free(&constants);
    zero_nrd_free(&err);
}

int main(int argc, char** argv) {
    const char* denoiser = argc > 1 ? argv[1] : "REBLUR_SPECULAR";
    TestDispatchLists(denoiser);
    TestResolutionIndependence(denoiser);
    TestReset(denoiser);
    TestFrameFields(denoiser);
    TestSettings(denoiser);
    TestErrors();
    printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
