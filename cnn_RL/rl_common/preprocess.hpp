// Policy observation preprocessing for the Raspbot RL policy.
//
// Bit-identical C++ counterpart of raspbot_sim_v0/observation.py. The simulator trains on
// exactly this transform, so any change here must be made in both files and re-verified with
// tests/preprocess_golden_test.cpp (golden data exported by export_preprocess_golden.py).
//
// Input : RGB uint8, 960x540, R,G,B interleaved, rows `stride` bytes apart (>= 960*3).
//         On the car it comes from camera_nv12.hpp (NV12 viewfinder -> policy frame).
// Output: 84x84x3 uint8 per frame; stacked observation 84x84x9 (HWC, oldest frame first).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace rl {

constexpr int kInputWidth = 960;
constexpr int kInputHeight = 540;
constexpr int kCropTop = 120;
constexpr int kCropLeft = 18;
constexpr int kBlockRows = 5;
constexpr int kBlockCols = 11;
constexpr int kOutputSize = 84;
constexpr int kStack = 3;
constexpr std::size_t kFrameBytes = static_cast<std::size_t>(kOutputSize) * kOutputSize * 3;
constexpr std::size_t kObservationBytes = kFrameBytes * kStack;

static_assert(kCropTop + kOutputSize * kBlockRows == kInputHeight, "crop must end at the last row");
static_assert(kCropLeft + kOutputSize * kBlockCols <= kInputWidth, "crop exceeds input width");

constexpr int kCropRows = kOutputSize * kBlockRows;   // 420
constexpr int kCropCols = kOutputSize * kBlockCols;   // 924

// 5x11 box average per channel with round-half-up integer division (sum + 27) / 55, over a
// 420x924 crop whose top-left pixel is `crop` (rows `stride` bytes apart).
inline void preprocess_crop(const std::uint8_t* crop, std::size_t stride, std::uint8_t* out) {
    constexpr std::uint32_t area = kBlockRows * kBlockCols;
    for (int i = 0; i < kOutputSize; ++i) {
        for (int j = 0; j < kOutputSize; ++j) {
            std::uint32_t sum[3] = {0, 0, 0};
            for (int r = 0; r < kBlockRows; ++r) {
                const std::uint8_t* row = crop + static_cast<std::size_t>(i * kBlockRows + r) * stride
                                          + static_cast<std::size_t>(j * kBlockCols) * 3;
                for (int c = 0; c < kBlockCols; ++c) {
                    sum[0] += row[c * 3 + 0];
                    sum[1] += row[c * 3 + 1];
                    sum[2] += row[c * 3 + 2];
                }
            }
            std::uint8_t* pixel = out + (static_cast<std::size_t>(i) * kOutputSize + j) * 3;
            for (int ch = 0; ch < 3; ++ch) {
                pixel[ch] = static_cast<std::uint8_t>((sum[ch] + area / 2) / area);
            }
        }
    }
}

// Full 960x540 frame: crop rows [120, 540), columns [18, 942), then preprocess_crop.
inline void preprocess(const std::uint8_t* rgb, std::size_t stride, std::uint8_t* out) {
    preprocess_crop(rgb + static_cast<std::size_t>(kCropTop) * stride + static_cast<std::size_t>(kCropLeft) * 3,
                    stride, out);
}

// History of the last kStack preprocessed frames. reset() must be called with the first
// frame of an episode/run: it discards all history and fills every slot with that frame.
class FrameStack {
public:
    void reset(const std::uint8_t* frame) {
        for (auto& slot : frames_) std::memcpy(slot.data(), frame, kFrameBytes);
        ready_ = true;
    }

    // Returns false (and changes nothing) if reset() was never called.
    bool push(const std::uint8_t* frame) {
        if (!ready_) return false;
        for (int k = 0; k + 1 < kStack; ++k) frames_[k] = frames_[k + 1];
        std::memcpy(frames_[kStack - 1].data(), frame, kFrameBytes);
        return true;
    }

    // 84x84x9 HWC: channels [t-2 R,G,B, t-1 R,G,B, t R,G,B].
    void observation(std::uint8_t* out) const {
        for (std::size_t p = 0; p < static_cast<std::size_t>(kOutputSize) * kOutputSize; ++p) {
            for (int k = 0; k < kStack; ++k) {
                std::memcpy(out + p * 3 * kStack + k * 3, frames_[k].data() + p * 3, 3);
            }
        }
    }

    bool ready() const { return ready_; }

private:
    std::array<std::array<std::uint8_t, kFrameBytes>, kStack> frames_{};
    bool ready_ = false;
};

}  // namespace rl
