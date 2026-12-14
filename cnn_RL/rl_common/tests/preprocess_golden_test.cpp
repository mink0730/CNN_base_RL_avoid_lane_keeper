// Verifies rl::preprocess and rl::FrameStack are bit-identical to observation.py.
// Build (host or QNX):  g++ -std=c++17 -O2 -I.. preprocess_golden_test.cpp -o preprocess_golden_test
// Run from this directory: ./preprocess_golden_test preprocess_golden.bin
#include <cstdio>
#include <vector>

#include "preprocess.hpp"

namespace {

constexpr std::size_t kInputBytes = static_cast<std::size_t>(rl::kInputWidth) * rl::kInputHeight * 3;

// Same generators as export_preprocess_golden.py.
std::vector<std::uint8_t> lcg_frame(std::uint32_t seed) {
    std::vector<std::uint8_t> frame(kInputBytes);
    std::uint32_t x = seed;
    for (auto& value : frame) {
        x = x * 1664525u + 1013904223u;
        value = static_cast<std::uint8_t>(x >> 24);
    }
    return frame;
}

std::vector<std::uint8_t> gradient_frame(int offset) {
    std::vector<std::uint8_t> frame(kInputBytes);
    for (int r = 0; r < rl::kInputHeight; ++r)
        for (int c = 0; c < rl::kInputWidth; ++c)
            for (int ch = 0; ch < 3; ++ch)
                frame[(static_cast<std::size_t>(r) * rl::kInputWidth + c) * 3 + ch] =
                    static_cast<std::uint8_t>((r * 7 + c * 3 + ch * 101 + offset) % 256);
    return frame;
}

}  // namespace

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "preprocess_golden.bin";
    std::FILE* file = std::fopen(path, "rb");
    if (!file) { std::perror(path); return 2; }
    std::vector<std::uint8_t> golden(4 * rl::kFrameBytes + rl::kObservationBytes);
    const std::size_t read = std::fread(golden.data(), 1, golden.size(), file);
    const bool extra = std::fgetc(file) != EOF;
    std::fclose(file);
    if (read != golden.size() || extra) { std::fprintf(stderr, "golden file has wrong size\n"); return 2; }

    const std::vector<std::vector<std::uint8_t>> inputs = {lcg_frame(1), lcg_frame(2), gradient_frame(0), gradient_frame(55)};
    std::vector<std::vector<std::uint8_t>> frames(inputs.size(), std::vector<std::uint8_t>(rl::kFrameBytes));
    int failures = 0;
    for (std::size_t k = 0; k < inputs.size(); ++k) {
        rl::preprocess(inputs[k].data(), rl::kInputWidth * 3, frames[k].data());
        for (std::size_t b = 0; b < rl::kFrameBytes; ++b) {
            if (frames[k][b] != golden[k * rl::kFrameBytes + b]) {
                std::fprintf(stderr, "frame %zu byte %zu: got %u expected %u\n", k, b,
                             frames[k][b], golden[k * rl::kFrameBytes + b]);
                if (++failures > 10) return 1;
            }
        }
    }
    rl::FrameStack stack;
    if (stack.push(frames[0].data())) { std::fprintf(stderr, "push before reset must fail\n"); return 1; }
    stack.reset(frames[0].data());
    for (std::size_t k = 1; k < frames.size(); ++k) stack.push(frames[k].data());
    std::vector<std::uint8_t> observation(rl::kObservationBytes);
    stack.observation(observation.data());
    for (std::size_t b = 0; b < rl::kObservationBytes; ++b) {
        if (observation[b] != golden[4 * rl::kFrameBytes + b]) {
            std::fprintf(stderr, "stack byte %zu: got %u expected %u\n", b, observation[b], golden[4 * rl::kFrameBytes + b]);
            if (++failures > 10) return 1;
        }
    }
    if (failures) return 1;
    std::printf("preprocess golden test passed: 4 frames + stacked observation are bit-identical\n");
    return 0;
}
