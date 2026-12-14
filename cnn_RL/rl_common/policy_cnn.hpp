// Lane-following policy network for the Raspbot (QNX 8.0 / Raspberry Pi 5), header-only C++17.
//
// Reproduces the SB3 PPO CnnPolicy deterministic action exported by
// raspbot_avoid/training/export_policy.py (file format documented there):
//
//   x  = obs / 255                       obs: 84x84x9 uint8, rl::FrameStack layout (HWC)
//   h1 = relu(conv 9->32, 8x8, stride 4)  -> 20x20x32
//   h2 = relu(conv 32->64, 4x4, stride 2) -> 9x9x64
//   h3 = relu(conv 64->64, 3x3, stride 1) -> 7x7x64
//   f  = relu(fc 3136 -> 512)            (PyTorch flattens h3 as C,H,W)
//   a  = action 512 -> 1                 Gaussian mean; act() clips to [-1, 1]
//
// About 13.4 M multiply-adds per frame. No dependencies beyond the standard library, no heap
// allocation after load() (buffers are preallocated), single-threaded, deterministic.
// Activations are kept channel-last so the innermost loops run over contiguous output
// channels and auto-vectorize (NEON on the Pi 5 at -O2/-O3).
//
// The CNN trunk (detail::NatureCnn) and the file reader are shared with the obstacle-avoidance
// policy (policy_fusion.hpp, "RBPOLv02").
#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace rl {
namespace detail {

inline bool fail(std::string* error, const std::string& message) {
    if (error) *error = message;
    return false;
}

inline bool read_u32(std::ifstream& in, uint32_t* v) {
    unsigned char b[4];
    if (!in.read(reinterpret_cast<char*>(b), 4)) return false;
    *v = uint32_t(b[0]) | uint32_t(b[1]) << 8 | uint32_t(b[2]) << 16 | uint32_t(b[3]) << 24;
    return true;
}

// Reads a policy file: char[8] magic, u32 count, then per tensor u32 ndim, u32 dims, f32 data.
// The count and every shape must match `shapes`.
inline bool read_policy_file(const std::string& path, const char* magic_expected,
                             const std::vector<std::vector<uint32_t>>& shapes,
                             std::vector<std::vector<float>>* tensors, std::string* error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return fail(error, "cannot open " + path);
    char magic[8];
    uint32_t count = 0;
    if (!in.read(magic, 8) || std::memcmp(magic, magic_expected, 8) != 0) return fail(error, "bad magic");
    if (!read_u32(in, &count) || count != shapes.size()) return fail(error, "unexpected tensor count");
    tensors->assign(count, {});
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t ndim = 0;
        if (!read_u32(in, &ndim) || ndim != shapes[i].size()) return fail(error, "tensor rank mismatch");
        size_t n = 1;
        for (uint32_t d = 0; d < ndim; ++d) {
            uint32_t dim = 0;
            if (!read_u32(in, &dim) || dim != shapes[i][d]) return fail(error, "tensor shape mismatch");
            n *= dim;
        }
        (*tensors)[i].resize(n);
        if (!in.read(reinterpret_cast<char*>((*tensors)[i].data()), static_cast<std::streamsize>(n*sizeof(float))))
            return fail(error, "truncated file");
    }
    return true;
}

// PyTorch (OC, IC, K, K) -> (K, K, IC, OC) so the inner loop runs over output channels.
inline std::vector<float> reorder_conv(const std::vector<float>& w, int oc, int ic, int k) {
    std::vector<float> r(w.size());
    for (int o = 0; o < oc; ++o)
        for (int c = 0; c < ic; ++c)
            for (int y = 0; y < k; ++y)
                for (int x = 0; x < k; ++x)
                    r[((static_cast<size_t>(y)*k + x)*ic + c)*oc + o] = w[((static_cast<size_t>(o)*ic + c)*k + y)*k + x];
    return r;
}

// Valid convolution, channel-last input/output, fused bias + ReLU.
inline void conv_relu(const float* in, int ih, int iw, int ic, const float* w, const float* bias,
                      int oc, int k, int stride, float* out) {
    const int oh = (ih - k)/stride + 1, ow = (iw - k)/stride + 1;
    float acc[64];
    for (int oy = 0; oy < oh; ++oy) {
        for (int ox = 0; ox < ow; ++ox) {
            for (int o = 0; o < oc; ++o) acc[o] = bias[o];
            for (int ky = 0; ky < k; ++ky) {
                for (int kx = 0; kx < k; ++kx) {
                    const float* src = in + (static_cast<size_t>(oy*stride + ky)*iw + (ox*stride + kx))*ic;
                    const float* wk = w + (static_cast<size_t>(ky)*k + kx)*ic*oc;
                    for (int c = 0; c < ic; ++c) {
                        const float v = src[c];
                        const float* wc = wk + static_cast<size_t>(c)*oc;
                        for (int o = 0; o < oc; ++o) acc[o] += v*wc[o];
                    }
                }
            }
            float* dst = out + (static_cast<size_t>(oy)*ow + ox)*oc;
            for (int o = 0; o < oc; ++o) dst[o] = acc[o] > 0.f ? acc[o] : 0.f;
        }
    }
}

// Dense layer y = W x + b (W row-major out x in), optional ReLU.
inline void dense(const float* w, const float* b, const float* x, int in, int out, bool relu, float* y) {
    for (int o = 0; o < out; ++o) {
        const float* row = w + static_cast<size_t>(o)*in;
        float acc = 0.f;
        for (int i = 0; i < in; ++i) acc += row[i]*x[i];
        acc += b[o];
        y[o] = relu && acc < 0.f ? 0.f : acc;
    }
}

// SB3 NatureCNN: 84x84x9 uint8 (HWC) -> 512 features.
class NatureCnn {
public:
    static constexpr int kSize = 84, kChannels = 9;
    static constexpr int kInputBytes = kSize*kSize*kChannels;
    static constexpr int kFeatures = 512;
    static std::vector<std::vector<uint32_t>> shapes() {
        return {{32, 9, 8, 8}, {32}, {64, 32, 4, 4}, {64}, {64, 64, 3, 3}, {64}, {512, 3136}, {512}};
    }

    // t[first .. first+7] in the order of shapes().
    void set(const std::vector<std::vector<float>>& t, size_t first) {
        conv1_ = reorder_conv(t[first], 32, 9, 8);  b1_ = t[first + 1];
        conv2_ = reorder_conv(t[first + 2], 64, 32, 4); b2_ = t[first + 3];
        conv3_ = reorder_conv(t[first + 4], 64, 64, 3); b3_ = t[first + 5];
        // fc weight columns: PyTorch index c*49 + y*7 + x  ->  our HWC index (y*7 + x)*64 + c
        const std::vector<float>& fc = t[first + 6];
        fc_.assign(512*3136, 0.f);
        for (int o = 0; o < 512; ++o)
            for (int c = 0; c < 64; ++c)
                for (int p = 0; p < 49; ++p)
                    fc_[static_cast<size_t>(o)*3136 + p*64 + c] = fc[static_cast<size_t>(o)*3136 + c*49 + p];
        fcb_ = t[first + 7];
        x_.assign(kInputBytes, 0.f);
        h1_.assign(20*20*32, 0.f);
        h2_.assign(9*9*64, 0.f);
        h3_.assign(7*7*64, 0.f);
        f_.assign(kFeatures, 0.f);
    }

    const std::vector<float>& forward(const uint8_t* obs) {
        for (int i = 0; i < kInputBytes; ++i) x_[i] = static_cast<float>(obs[i])/255.f;
        conv_relu(x_.data(), 84, 84, 9, conv1_.data(), b1_.data(), 32, 8, 4, h1_.data());
        conv_relu(h1_.data(), 20, 20, 32, conv2_.data(), b2_.data(), 64, 4, 2, h2_.data());
        conv_relu(h2_.data(), 9, 9, 64, conv3_.data(), b3_.data(), 64, 3, 1, h3_.data());
        dense(fc_.data(), fcb_.data(), h3_.data(), 3136, kFeatures, true, f_.data());
        return f_;
    }

    const std::vector<float>& features() const { return f_; }

private:
    std::vector<float> conv1_, b1_, conv2_, b2_, conv3_, b3_, fc_, fcb_;
    std::vector<float> x_, h1_, h2_, h3_, f_;
};

}  // namespace detail

class PolicyCNN {
public:
    static constexpr int kSize = detail::NatureCnn::kSize, kChannels = detail::NatureCnn::kChannels;
    static constexpr int kInputBytes = detail::NatureCnn::kInputBytes;
    static constexpr int kFeatures = detail::NatureCnn::kFeatures;

    // Returns false (and fills *error) on a missing, truncated or mismatched file.
    bool load(const std::string& path, std::string* error = nullptr) {
        std::vector<std::vector<uint32_t>> shapes = detail::NatureCnn::shapes();
        shapes.push_back({1, 512});
        shapes.push_back({1});
        std::vector<std::vector<float>> t;
        if (!detail::read_policy_file(path, "RBPOLv01", shapes, &t, error)) return false;
        cnn_.set(t, 0);
        head_ = t[8];
        head_b_ = t[9][0];
        loaded_ = true;
        return true;
    }

    bool loaded() const { return loaded_; }

    // Gaussian mean (before clipping). obs: 84*84*9 bytes, HWC, oldest frame first.
    float mean_action(const uint8_t* obs) {
        const std::vector<float>& f = cnn_.forward(obs);
        float a = head_b_;
        for (int i = 0; i < kFeatures; ++i) a += head_[i]*f[i];
        return a;
    }

    // Steering command in [-1, 1] (a > 0 turns left), as SB3 predict(deterministic=True).
    float act(const uint8_t* obs) {
        const float a = mean_action(obs);
        return a < -1.f ? -1.f : (a > 1.f ? 1.f : a);
    }

    // The 512 features of the last call (for tests/diagnostics).
    const std::vector<float>& features() const { return cnn_.features(); }

private:
    bool loaded_ = false;
    detail::NatureCnn cnn_;
    std::vector<float> head_;
    float head_b_ = 0.f;
};

// Steering a -> integer motor PWM, identical to raspbot_avoid/rlenv/action_mapping.py:
// left = clamp(floor(base - gain*a + 0.5)), right = clamp(floor(base + gain*a + 0.5)).
struct SteeringPwm {
    int base = 70, gain = 30, pwm_min = 0, pwm_max = 255;
    std::array<int, 2> operator()(float a) const {
        const double s = a < -1.f ? -1.0 : (a > 1.f ? 1.0 : static_cast<double>(a));
        return {clamp(floor_half(base - gain*s)), clamp(floor_half(base + gain*s))};
    }
private:
    static int floor_half(double v) {                 // std::floor(v + 0.5) without <cmath>
        const double t = v + 0.5;
        int i = static_cast<int>(t);
        return (t < 0 && i != t) ? i - 1 : i;
    }
    int clamp(int v) const { return v < pwm_min ? pwm_min : (v > pwm_max ? pwm_max : v); }
};

}  // namespace rl
