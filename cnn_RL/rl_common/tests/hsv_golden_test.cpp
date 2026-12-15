// Checks rl::HsvSegmenter against labels written by the Python version
// (raspbot_avoid/rlenv/hsv_segment.py): file "RBHSV001", count, then per frame 84x84x3 RGB
// and 84x84 labels. Usage: hsv_golden_test [hsv_golden.bin]
#include "hsv_segment.hpp"

#include <cstdio>
#include <cstring>
#include <vector>

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "hsv_golden.bin";
    FILE* f = std::fopen(path, "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path); return 2; }
    char magic[8];
    unsigned count = 0;
    if (std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "RBHSV001", 8) != 0 || std::fread(&count, 4, 1, f) != 1) {
        std::fprintf(stderr, "bad header\n");
        return 2;
    }
    constexpr int n = rl::HsvSegmenter::kSize*rl::HsvSegmenter::kSize;
    std::vector<unsigned char> rgb(3*n), want(n), got(n);
    rl::HsvSegmenter seg;
    unsigned bad_frames = 0;
    long bad_pixels = 0;
    for (unsigned k = 0; k < count; ++k) {
        if (std::fread(rgb.data(), 1, rgb.size(), f) != rgb.size() || std::fread(want.data(), 1, n, f) != static_cast<size_t>(n)) {
            std::fprintf(stderr, "truncated at frame %u\n", k);
            return 2;
        }
        seg.labels(rgb.data(), got.data());
        int diff = 0;
        for (int i = 0; i < n; ++i) diff += got[i] != want[i];
        if (diff) { ++bad_frames; bad_pixels += diff; std::printf("frame %u: %d pixels differ\n", k, diff); }
    }
    std::fclose(f);
    std::printf("%u frames, %u differ (%ld pixels) -> %s\n", count, bad_frames, bad_pixels, bad_frames ? "FAIL" : "ALL OK");
    return bad_frames ? 1 : 0;
}
