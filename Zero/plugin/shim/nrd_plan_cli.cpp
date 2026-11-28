// This software contains source code provided by NVIDIA Corporation.
//
// nrd_plan_cli: the planner's functions as a command, so the same C++ can be run natively and as a WebAssembly module and
// the answers compared byte for byte (Zero/plugin/tests/compare_wasm_native.py).
//
//   nrd_plan_cli plan <DENOISER> <width> <height> [key=value ...]
//   nrd_plan_cli reference <DENOISER> <width> <height> [key=value ...]     (frames as numbers on standard input)
//   nrd_plan_cli describe
//
// The answer goes to standard output: the JSON, a line with "--constants--", and the constant bytes in hexadecimal.
// An error goes to standard error, with the exit status 1.

#include "nrd_shim.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void PrintAnswer(const ZeroNrdBuffer& json, const ZeroNrdBuffer& constants) {
    fwrite(json.data, 1, json.len, stdout);
    fputs("--constants--\n", stdout);
    static const char digits[] = "0123456789abcdef";
    for (size_t i = 0; i < constants.len; i++) {
        fputc(digits[constants.data[i] >> 4], stdout);
        fputc(digits[constants.data[i] & 15], stdout);
    }
    fputc('\n', stdout);
}

int main(int argc, char** argv) {
    if (argc >= 2 && strcmp(argv[1], "describe") == 0) {
        ZeroNrdBuffer json = {};
        zero_nrd_describe(&json);
        fwrite(json.data, 1, json.len, stdout);
        return 0;
    }
    if (argc < 5) {
        fprintf(stderr, "usage: nrd_plan_cli plan|reference|describe DENOISER width height [key=value ...]\n");
        return 2;
    }
    const char* mode = argv[1];
    const char* denoiser = argv[2];
    const uint32_t width = (uint32_t)atoi(argv[3]);
    const uint32_t height = (uint32_t)atoi(argv[4]);
    std::vector<std::string> keyStrings;
    std::vector<double> values;
    for (int i = 5; i < argc; i++) {
        const char* eq = strchr(argv[i], '=');
        if (!eq) {
            fprintf(stderr, "setting '%s' is not key=value\n", argv[i]);
            return 2;
        }
        keyStrings.emplace_back(argv[i], eq - argv[i]);
        values.push_back(atof(eq + 1));
    }
    std::vector<const char*> keys;
    for (const std::string& k : keyStrings)
        keys.push_back(k.c_str());

    ZeroNrdBuffer json = {}, constants = {}, error = {};
    int status;
    if (strcmp(mode, "plan") == 0) {
        status = zero_nrd_plan(denoiser, width, height, keys.data(), values.data(), keys.size(), &json, &constants, &error);
    } else if (strcmp(mode, "reference") == 0) {
        std::vector<double> frames;
        double x;
        while (scanf("%lf", &x) == 1)
            frames.push_back(x);
        if (frames.size() % ZERO_NRD_FRAME_DOUBLES != 0) {
            fprintf(stderr, "frames must be %d numbers each\n", ZERO_NRD_FRAME_DOUBLES);
            return 2;
        }
        status = zero_nrd_reference_constants(denoiser, width, height, keys.data(), values.data(), keys.size(), frames.data(),
                                              frames.size() / ZERO_NRD_FRAME_DOUBLES, &json, &constants, &error);
    } else {
        fprintf(stderr, "unknown mode '%s'\n", mode);
        return 2;
    }
    if (status != 0) {
        fwrite(error.data, 1, error.len, stderr);
        fputc('\n', stderr);
        return 1;
    }
    PrintAnswer(json, constants);
    return 0;
}
