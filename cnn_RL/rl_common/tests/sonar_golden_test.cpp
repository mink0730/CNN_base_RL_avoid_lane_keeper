// Checks rl::SonarEncoder against the values rlenv's SonarThread gave the policy in simulation.
// Test vectors: python -m training.export_policy --golden-fusion (in raspbot_avoid).
// Build (host): g++ -std=c++17 -O3 -Wall -Wextra -Werror -I.. sonar_golden_test.cpp -o sonar_golden_test
// Run from this directory: ./sonar_golden_test [sonar_golden.bin]
// File: "RBSON001", u32 history, f64 range_m, age_scale_s, seen_scale_s, u32 episodes, per episode
//   u32 readings, {f64 completion_s, f64 distance_cm (NaN = timeout)}[readings],
//   u32 frames,   {f64 capture_s, f32 values[8]}[frames]
// Readings are pushed as the car's sonar thread would (each as soon as it completes), here up
// to 30 ms past the capture time, so encode() must ignore readings that finished after it.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

#include "sonar_features.hpp"

template <typename T> static bool get(std::ifstream& in, T* v) { return bool(in.read(reinterpret_cast<char*>(v), sizeof(T))); }

int main(int argc, char** argv) {
    std::ifstream in(argc > 1 ? argv[1] : "sonar_golden.bin", std::ios::binary);
    char magic[8];
    uint32_t history = 0, episodes = 0;
    double range = 0, age = 0, seen = 0;
    if (!in.read(magic, 8) || std::memcmp(magic, "RBSON001", 8) != 0 || !get(in, &history) || !get(in, &range) ||
        !get(in, &age) || !get(in, &seen) || !get(in, &episodes) || history != 3) { std::printf("bad file\n"); return 1; }
    bool ok = true;
    int frames_checked = 0, valid_frames = 0;
    float worst = 0.f;
    for (uint32_t e = 0; e < episodes; ++e) {
        uint32_t nr = 0, nf = 0;
        get(in, &nr);
        std::vector<double> rt(nr), rd(nr);
        for (uint32_t i = 0; i < nr; ++i) { get(in, &rt[i]); get(in, &rd[i]); }
        get(in, &nf);
        rl::SonarEncoder encoder(range, age, seen);
        size_t next = 0;
        for (uint32_t f = 0; f < nf; ++f) {
            double capture = 0;
            float ref[8];
            get(in, &capture);
            in.read(reinterpret_cast<char*>(ref), sizeof(ref));
            while (next < nr && rt[next] <= capture + .03) { encoder.push(rt[next], rd[next]); ++next; }
            const auto got = encoder.encode(capture);
            for (int j = 0; j < 8; ++j) {
                const float d = std::fabs(got[j] - ref[j]);
                worst = std::fmax(worst, d);
                if (d > 1e-5f) {
                    ok = false;
                    std::printf("episode %u frame %u value %d: %.6f vs ref %.6f FAIL\n", e, f, j, got[j], ref[j]);
                }
            }
            valid_frames += ref[3] == 1.f;
            ++frames_checked;
        }
        if (!in) { std::printf("truncated file\n"); return 1; }
    }
    std::printf("%d frames (%d with an in-range newest reading), max |diff| %.2e\n", frames_checked, valid_frames, worst);
    std::printf("%s\n", ok ? "ALL OK" : "FAILED");
    return ok ? 0 : 1;
}
