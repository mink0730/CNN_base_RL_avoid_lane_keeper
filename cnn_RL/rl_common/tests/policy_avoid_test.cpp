// Checks the O-7 final obstacle-avoidance policy (policy_avoid.bin, 9 sonar inputs: the 8
// rl::SonarEncoder values + direction) against PyTorch/SB3 on real simulator observations,
// then times one inference.
// Test vectors: in raspbot_avoid,
//   python -m training.export_policy runs/avoid_assist_6m/model.zip ../cnn_RL/rl_common/policy_avoid.bin
//       --golden-io ../cnn_RL/rl_common/tests/policy_avoid_io.bin --config configs/avoid_env_split_dir_assist.json
// Build (host): g++ -std=c++17 -O3 -Wall -Wextra -Werror -I.. policy_avoid_test.cpp -o policy_avoid_test
// Build (QNX):  qcc -Vgcc_ntoaarch64le -lang-c++ -std=gnu++17 -O3 -I.. policy_avoid_test.cpp -o policy_avoid_test
// Run: ./policy_avoid_test [policy_avoid.bin] [policy_avoid_io.bin]   (defaults: ../policy_avoid.bin, policy_avoid_io.bin)
// io file: char[8] "RBAVIO01", u32 n, u32 sonar_n, uint8 images[n][84*84*9], f32 sonar[n][sonar_n],
//          f32 features[n][256], f32 mean[n]
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

#include "policy_fusion.hpp"

int main(int argc, char** argv) {
    const char* weights = argc > 1 ? argv[1] : "../policy_avoid.bin";
    const char* io = argc > 2 ? argv[2] : "policy_avoid_io.bin";
    rl::PolicyFusion policy;
    std::string error;
    if (!policy.load(weights, &error)) { std::printf("load %s failed: %s\n", weights, error.c_str()); return 1; }
    std::printf("loaded %s: %d sonar inputs\n", weights, policy.sonar_inputs());

    std::ifstream in(io, std::ios::binary);
    char magic[8];
    uint32_t n = 0, sonar_n = 0;
    if (!in.read(magic, 8) || std::memcmp(magic, "RBAVIO01", 8) != 0 ||
        !in.read(reinterpret_cast<char*>(&n), 4) || !in.read(reinterpret_cast<char*>(&sonar_n), 4) ||
        n == 0 || n > 512) { std::printf("bad io file %s\n", io); return 1; }
    if (static_cast<int>(sonar_n) != policy.sonar_inputs()) {
        std::printf("io file has %u sonar values, policy expects %d FAIL\n", sonar_n, policy.sonar_inputs());
        return 1;
    }
    const size_t image_bytes = rl::PolicyFusion::kInputBytes;
    std::vector<uint8_t> images(n*image_bytes);
    std::vector<float> sonar(n*sonar_n), features(n*256), means(n);
    in.read(reinterpret_cast<char*>(images.data()), static_cast<std::streamsize>(images.size()));
    in.read(reinterpret_cast<char*>(sonar.data()), static_cast<std::streamsize>(sonar.size()*4));
    in.read(reinterpret_cast<char*>(features.data()), static_cast<std::streamsize>(features.size()*4));
    in.read(reinterpret_cast<char*>(means.data()), static_cast<std::streamsize>(means.size()*4));
    if (!in) { std::printf("truncated io file\n"); return 1; }

    bool ok = true;
    float worst_mean = 0.f, worst_feature = 0.f, worst_act = 0.f;
    for (uint32_t i = 0; i < n; ++i) {
        const float a = policy.mean_action(&images[i*image_bytes], &sonar[i*sonar_n]);
        float f = 0.f;
        for (int j = 0; j < 256; ++j) f = std::fmax(f, std::fabs(policy.features()[j] - features[i*256 + j]));
        const float d = std::fabs(a - means[i]);
        const float clipped = means[i] < -1.f ? -1.f : (means[i] > 1.f ? 1.f : means[i]);
        const float da = std::fabs(policy.act(&images[i*image_bytes], &sonar[i*sonar_n]) - clipped);
        worst_mean = std::fmax(worst_mean, d);
        worst_feature = std::fmax(worst_feature, f);
        worst_act = std::fmax(worst_act, da);
        if (d > 1e-4f || f > 1e-3f || da > 1e-4f) {
            std::printf("case %u: mean %+.6f ref %+.6f (|diff| %.2e) features max|diff| %.2e FAIL\n", i, a, means[i], d, f);
            ok = false;
        }
    }
    std::printf("%u observations: mean max|diff| %.2e, clipped action max|diff| %.2e, features max|diff| %.2e\n",
                n, worst_mean, worst_act, worst_feature);

    // The direction input must matter for this model: flipping it changes the action.
    if (policy.sonar_inputs() == 9) {
        float changed = 0.f;
        std::vector<float> s(9);
        for (uint32_t i = 0; i < n; ++i) {
            std::memcpy(s.data(), &sonar[i*9], 9*sizeof(float));
            const float a = policy.mean_action(&images[i*image_bytes], s.data());
            s[8] = -s[8];
            changed = std::fmax(changed, std::fabs(policy.mean_action(&images[i*image_bytes], s.data()) - a));
        }
        std::printf("direction flip: max action change %.3f %s\n", changed, changed > .05f ? "OK" : "FAIL");
        ok = ok && changed > .05f;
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
