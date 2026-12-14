// Checks rl::PolicyCNN against PyTorch/SB3 reference outputs and times one inference.
// Build (host): g++ -std=c++17 -O3 -Wall -Wextra -Werror -I.. policy_golden_test.cpp -o policy_golden_test
// Build (QNX):  qcc -Vgcc_ntoaarch64le -lang-c++ -std=gnu++17 -O3 -I.. policy_golden_test.cpp -o policy_golden_test
// Run from this directory: ./policy_golden_test [weights] [io]
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <vector>

#include "policy_cnn.hpp"

int main(int argc, char** argv) {
    const char* weights = argc > 1 ? argv[1] : "policy_golden_weights.bin";
    const char* io = argc > 2 ? argv[2] : "policy_golden_io.bin";
    rl::PolicyCNN policy;
    std::string error;
    if (!policy.load(weights, &error)) { std::printf("load failed: %s\n", error.c_str()); return 1; }

    std::ifstream in(io, std::ios::binary);
    uint32_t n = 0;
    if (!in.read(reinterpret_cast<char*>(&n), 4) || n == 0 || n > 64) { std::printf("bad io file\n"); return 1; }
    std::vector<uint8_t> obs(static_cast<size_t>(n)*rl::PolicyCNN::kInputBytes);
    std::vector<float> features(static_cast<size_t>(n)*512), means(n);
    in.read(reinterpret_cast<char*>(obs.data()), static_cast<std::streamsize>(obs.size()));
    in.read(reinterpret_cast<char*>(features.data()), static_cast<std::streamsize>(features.size()*4));
    in.read(reinterpret_cast<char*>(means.data()), static_cast<std::streamsize>(means.size()*4));
    if (!in) { std::printf("truncated io file\n"); return 1; }

    bool ok = true;
    for (uint32_t i = 0; i < n; ++i) {
        const float a = policy.mean_action(&obs[static_cast<size_t>(i)*rl::PolicyCNN::kInputBytes]);
        float worst = 0.f;
        for (int j = 0; j < 512; ++j)
            worst = std::fmax(worst, std::fabs(policy.features()[j] - features[static_cast<size_t>(i)*512 + j]));
        const float diff = std::fabs(a - means[i]);
        const bool pass = diff <= 1e-4f && worst <= 1e-3f;
        ok = ok && pass;
        std::printf("case %u: mean %+.6f (ref %+.6f, |diff| %.2e)  features max|diff| %.2e  %s\n",
                    i, a, means[i], diff, worst, pass ? "OK" : "FAIL");
    }

    rl::SteeringPwm pwm;
    const float probes[] = {-2.f, -1.f, -0.5f, 0.f, 0.0166667f, 0.5f, 1.f, 2.f};
    const int expected[][2] = {{100, 40}, {100, 40}, {85, 55}, {70, 70}, {69, 71}, {55, 85}, {40, 100}, {40, 100}};
    for (int i = 0; i < 8; ++i) {
        const auto lr = pwm(probes[i]);
        if (lr[0] != expected[i][0] || lr[1] != expected[i][1]) {
            std::printf("pwm(%g) = %d,%d expected %d,%d FAIL\n", probes[i], lr[0], lr[1], expected[i][0], expected[i][1]);
            ok = false;
        }
    }

    const int reps = 200;
    volatile float sink = 0.f;
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) sink = sink + policy.act(&obs[0]);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()/reps;
    std::printf("inference: %.3f ms per frame (single thread, %d runs)\n", ms, reps);
    std::printf("%s\n", ok ? "ALL OK" : "FAILED");
    return ok ? 0 : 1;
}
