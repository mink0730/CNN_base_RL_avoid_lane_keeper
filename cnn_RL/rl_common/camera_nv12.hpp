// Camera adapter on the car: NV12 2304x1296 viewfinder frame -> 84x84x3 policy frame.
// C++ counterpart of raspbot_sim_v0/camera_adapter.py nv12_to_policy_frame() (OpenCV).
//
// Reference definition (camera_adapter.py, docs/RL_ENVIRONMENT.md Step 4):
//   NV12 -> RGB (BT.601, cv::COLOR_YUV2RGB_NV12) -> area resize 2304x1296 -> 960x540
//   -> crop rows [120,540) cols [18,942) -> 5x11 box average (preprocess.hpp)
// Fast path used here, because one 2.4x INTER_AREA resize alone costs ~9 ms per frame on a
// desktop core (more on the Pi 5):
//   1. only sensor rows [288, 1296) are converted: they map exactly onto 960x540 rows
//      [120, 540) (factor 2.4, 120*2.4 = 288), so nothing outside the crop is computed and
//      the vertical area windows are unchanged;
//   2. the 2.4x area resize is done as an exact 2x area average (OpenCV fast integer path)
//      followed by a 1.2x area resize.
// Measured against the reference on rendered frames: policy input differs by at most 1 DN
// (mean 0.2), about 2x faster. The simulator side is unaffected (it renders 960x540).
#pragma once

#include <cstddef>
#include <cstdint>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "preprocess.hpp"

namespace rl {

class Nv12PolicyFrame {
public:
    static constexpr int kWidth = 2304, kHeight = 1296;
    static constexpr int kFirstRow = 288;   // sensor row of 960x540 row 120

    // y: Y plane (kHeight rows, y_stride bytes apart); uv: interleaved UV plane (kHeight/2
    // rows, uv_stride bytes apart). out: 84*84*3 bytes. Returns false for other sizes.
    bool operator()(const std::uint8_t* y, std::size_t y_stride, const std::uint8_t* uv,
                    std::size_t uv_stride, int width, int height, std::uint8_t* out) {
        if (width != kWidth || height != kHeight || !y || !uv || !out) return false;
        const int rows = kHeight - kFirstRow;                                   // 1008
        cv::Mat y_roi(rows, kWidth, CV_8UC1, const_cast<std::uint8_t*>(y) + kFirstRow * y_stride, y_stride);
        cv::Mat uv_roi(rows / 2, kWidth / 2, CV_8UC2,
                       const_cast<std::uint8_t*>(uv) + (kFirstRow / 2) * uv_stride, uv_stride);
        cv::cvtColorTwoPlane(y_roi, uv_roi, rgb_, cv::COLOR_YUV2RGB_NV12);      // 2304x1008
        cv::resize(rgb_, half_, cv::Size(kWidth / 2, rows / 2), 0, 0, cv::INTER_AREA);   // 1152x504
        cv::resize(half_, small_, cv::Size(kInputWidth, kInputHeight - kCropTop), 0, 0, cv::INTER_AREA);  // 960x420
        preprocess_crop(small_.ptr<std::uint8_t>(0) + kCropLeft * 3, small_.step, out);
        return true;
    }

private:
    cv::Mat rgb_, half_, small_;   // reused: no allocation after the first frame
};

}  // namespace rl
