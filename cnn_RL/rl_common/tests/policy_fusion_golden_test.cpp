// Checks rl::PolicyFusion (RBPOLv02) against PyTorch/SB3 reference outputs and times one inference.
// Test vectors: python -m training.export_policy --golden-fusion (in raspbot_avoid).
// Build (host): g++ -std=c++17 -O3 -Wall -Wextra -Werror -I.. policy_fusion_golden_test.cpp -o policy_fusion_golden_test
// Build (QNX):  qcc -Vgcc_ntoaarch64le -lang-c++ -std=gnu++17 -O3 -I.. policy_fusion_golden_test.cpp -o policy_fusion_golden_test
// Run from this directory: ./policy_fusion_golden_test [weights] [io]
// io file: u32 n, uint8 images[n][84*84*9], f32 sonar[n][8], f32 features[n][256], f32 mean[n]
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <vector>

#include "policy_fusion.hpp"

int main(int argc, char** argv) {
    const char* weights = argc > 1 ? argv[1] : "policy_fusion_golden_weights.bin";
    const char* io = argc > 2 ? argv[2] : "policy_fusion_golden_io.bin";
    rl::PolicyFusion policy;
    std::string error;
    if (!policy.load(weights, &error)) { std::printf("load failed: %s\n", error.c_str()); return 1; }
    rl::PolicyCNN lane;
    if (lane.load(weights, &error)) { std::printf("RBPOLv01 loader accepted a v02 file FAIL\n"); return 1; }

    std::ifstream in(io, std::ios::binary);
    uint32_t n = 0;
    if (!in.read(reinterpret_cast<char*>(&n), 4) || n == 0 || n > 64) { std::printf("bad io file\n"); return 1; }
    const size_t image_bytes = rl::PolicyFusion::kInputBytes;
    std::vector<uint8_t> images(n*image_bytes);
    std::vector<float> sonar(n*8), features(n*256), means(n);
    in.read(reinterpret_cast<char*>(images.data()), static_cast<std::streamsize>(images.size()));
    in.read(reinterpret_cast<char*>(sonar.data()), static_cast<std::streamsize>(sonar.size()*4));
    in.read(reinterpret_cast<char*>(features.data()), static_cast<std::streamsize>(features.size()*4));
    in.read(reinterpret_cast<char*>(means.data()), static_cast<std::streamsize>(means.size()*4));
    if (!in) { std::printf("truncated io file\n"); return 1; }

    bool ok = true;
    for (uint32_t i = 0; i < n; ++i) {
        const float a = policy.mean_action(&images[i*image_bytes], &sonar[i*8]);
        float worst = 0.f;
        for (int j = 0; j < 256; ++j) worst = std::fmax(worst, std::fabs(policy.features()[j] - features[i*256 + j]));
        const float diff = std::fabs(a - means[i]);
        const bool pass = diff <= 1e-4f && worst <= 1e-3f;
        ok = ok && pass;
        std::printf("case %u: mean %+.6f (ref %+.6f, |diff| %.2e)  features max|diff| %.2e  %s\n",
                    i, a, means[i], diff, worst, pass ? "OK" : "FAIL");
    }
    // The sonar input must matter: same image, different sonar -> different action.
    const float near[8] = {.2f, .22f, .24f, 1.f, 1.f, 1.f, .1f, 0.f}, far[8] = {1.f, 1.f, 1.f, 0.f, 0.f, 0.f, .5f, 1.f};
    if (policy.mean_action(&images[0], near) == policy.mean_action(&images[0], far)) {
        std::printf("sonar input has no effect FAIL\n");
        ok = false;
    }

    const int reps = 200;
    volatile float sink = 0.f;
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) sink = sink + policy.act(&images[0], &sonar[0]);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()/reps;
    std::printf("inference: %.3f ms per frame (single thread, %d runs)\n", ms, reps);
    std::printf("%s\n", ok ? "ALL OK" : "FAILED");
    return ok ? 0 : 1;
}
