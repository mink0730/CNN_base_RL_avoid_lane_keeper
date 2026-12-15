// O-8 HSV segmentation of the 84x84 policy frame, C++ twin of
// raspbot_avoid/rlenv/hsv_segment.py (see that file for the rules and their reasons).
//
// Input and output: 84x84x3 uint8 RGB, HWC, in place. Every pixel becomes one of four colors:
// floor, white line, yellow line, off-track floor. Uses OpenCV imgproc (cvtColor RGB2HSV,
// morphologyEx TOPHAT with a 7x7 ellipse, connectedComponentsWithStats 4-way), exactly like
// the Python version; tests/hsv_golden_test.cpp checks both agree on recorded frames.
#pragma once

#include <opencv2/imgproc.hpp>

#include <array>
#include <cstdint>
#include <vector>

namespace rl {

class HsvSegmenter {
public:
    static constexpr int kSize = 84;
    static constexpr int kYellowHLow = 12, kYellowHHigh = 40, kYellowS = 80, kYellowV = 90;
    static constexpr int kBrightNum = 3, kBrightDen = 5, kBrightMinAboveFloor = 40;
    static constexpr int kThinKernel = 7, kThinDv = 30, kThinS = 90;
    static constexpr int kTopRows = 3, kMinOutsideArea = 60;

    HsvSegmenter()
        : kernel_(cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(kThinKernel, kThinKernel))) {}

    // Labels: 0 floor, 1 white, 2 yellow, 3 outside.
    void labels(const std::uint8_t* rgb, std::uint8_t* out) {
        const cv::Mat src(kSize, kSize, CV_8UC3, const_cast<std::uint8_t*>(rgb));
        cv::cvtColor(src, hsv_, cv::COLOR_RGB2HSV);
        cv::extractChannel(hsv_, v_, 2);
        const int threshold = bright_threshold();
        cv::morphologyEx(v_, tophat_, cv::MORPH_TOPHAT, kernel_);
        bright_.create(kSize, kSize, CV_8UC1);
        std::array<bool, kSize*kSize> yellow{}, thin{};
        for (int i = 0; i < kSize*kSize; ++i) {
            const std::uint8_t* p = hsv_.ptr<std::uint8_t>(0) + 3*i;
            const int h = p[0], s = p[1], v = p[2];
            yellow[i] = h >= kYellowHLow && h <= kYellowHHigh && s >= kYellowS && v >= kYellowV;
            bright_.data[i] = (v >= threshold && !yellow[i]) ? 1 : 0;
            thin[i] = tophat_.data[i] >= kThinDv && s <= kThinS && !yellow[i];
        }
        const int count = cv::connectedComponentsWithStats(bright_, lab_, stats_, centroids_, 4, CV_32S);
        keep_.assign(static_cast<std::size_t>(count), 0);
        for (int r = 0; r < kTopRows; ++r)
            for (int c = 0; c < kSize; ++c) {
                const int k = lab_.at<int>(r, c);
                if (k > 0 && bright_.at<std::uint8_t>(r, c) && stats_.at<int>(k, cv::CC_STAT_AREA) > kMinOutsideArea)
                    keep_[static_cast<std::size_t>(k)] = 1;
            }
        for (int i = 0; i < kSize*kSize; ++i) {
            const bool outside = keep_[static_cast<std::size_t>(lab_.ptr<int>(0)[i])] != 0;
            std::uint8_t label = (bright_.data[i] || thin[i]) && !outside ? 1 : 0;
            if (yellow[i]) label = 2;
            if (outside) label = 3;
            out[i] = label;
        }
    }

    // In place: RGB frame -> the four label colors.
    void apply(std::uint8_t* rgb) {
        static constexpr std::uint8_t kPalette[4][3] = {{50, 26, 28}, {250, 242, 250}, {250, 240, 32}, {190, 150, 165}};
        labels(rgb, label_buf_.data());
        for (int i = 0; i < kSize*kSize; ++i)
            for (int c = 0; c < 3; ++c) rgb[3*i + c] = kPalette[label_buf_[static_cast<std::size_t>(i)]][c];
    }

private:
    // F = median (lower) of V, P = 99th percentile, threshold = F + 3*(P - F)/5, >= F + 40.
    int bright_threshold() const {
        std::array<int, 256> hist{};
        for (int i = 0; i < kSize*kSize; ++i) ++hist[v_.data[i]];
        const int n = kSize*kSize;
        const int floor = rank((n - 1)/2, hist), top = rank((n*99)/100, hist);
        const int t = floor + (kBrightNum*(top - floor))/kBrightDen;
        return t > floor + kBrightMinAboveFloor ? t : floor + kBrightMinAboveFloor;
    }
    // Smallest v with (pixels <= v) > rank.
    static int rank(int r, const std::array<int, 256>& hist) {
        int cumulative = 0;
        for (int v = 0; v < 256; ++v) {
            cumulative += hist[static_cast<std::size_t>(v)];
            if (cumulative > r) return v;
        }
        return 255;
    }

    cv::Mat kernel_, hsv_, v_, tophat_, bright_, lab_, stats_, centroids_;
    std::vector<std::uint8_t> keep_;
    std::array<std::uint8_t, kSize*kSize> label_buf_{};
};

}  // namespace rl
