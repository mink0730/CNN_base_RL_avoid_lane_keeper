// Obstacle-avoidance policy (camera + ultrasonic) for the Raspbot, header-only C++17.
//
// Reproduces the SB3 PPO MultiInputPolicy with raspbot_avoid/training/policy_net.py's
// SonarFusionExtractor, exported as "RBPOLv02" by raspbot_avoid/training/export_policy.py:
//
//   f_img = NatureCnn(image)                 image: 84x84x9 uint8 (rl::FrameStack, HWC) -> 512
//   s1    = relu(W1 sonar + b1)              sonar: 8 floats (rl::SonarEncoder)        -> 64
//                                            or 9: the 8 + driving direction (+1 ccw, -1 cw),
//                                            the O-7 final model (observation.direction_input)
//   s2    = relu(W2 s1 + b2)                                                           -> 64
//   z     = relu(Wf [f_img, s2] + bf)        image features first                     -> 256
//   a     = Wa z + ba                        Gaussian mean; act() clips to [-1, 1]
//
// The CNN is the lane policy's trunk (policy_cnn.hpp); the extra layers add ~0.15 M
// multiply-adds to its ~13.4 M. Same rules: no allocation after load(), single-threaded,
// deterministic, not thread-safe (one instance per inference thread).
#pragma once

#include "policy_cnn.hpp"

namespace rl {

class PolicyFusion {
public:
    static constexpr int kInputBytes = detail::NatureCnn::kInputBytes;
    static constexpr int kSonar = 8, kSonarMax = 9, kSonarHidden = 64, kFused = 256;
    static constexpr float kCcw = 1.f, kCw = -1.f;   // direction input value
    static constexpr int kImageFeatures = detail::NatureCnn::kFeatures;

    // Accepts 8 sonar inputs, or 9 (with the direction input); sonar_inputs() tells which.
    bool load(const std::string& path, std::string* error = nullptr) {
        std::vector<std::vector<float>> t;
        std::string first_error;
        int n = 0;
        for (const int candidate : {kSonarMax, kSonar}) {
            std::vector<std::vector<uint32_t>> shapes = detail::NatureCnn::shapes();
            const std::vector<std::vector<uint32_t>> rest = {
                {kSonarHidden, static_cast<uint32_t>(candidate)}, {kSonarHidden}, {kSonarHidden, kSonarHidden}, {kSonarHidden},
                {kFused, kImageFeatures + kSonarHidden}, {kFused}, {1, kFused}, {1}};
            shapes.insert(shapes.end(), rest.begin(), rest.end());
            std::string e;
            if (detail::read_policy_file(path, "RBPOLv02", shapes, &t, &e)) { n = candidate; break; }
            if (first_error.empty()) first_error = e;
        }
        if (!n) {
            if (error) *error = first_error;
            return false;
        }
        sonar_n_ = n;
        cnn_.set(t, 0);
        w1_ = t[8];  b1_ = t[9];
        w2_ = t[10]; b2_ = t[11];
        wf_ = t[12]; bf_ = t[13];
        head_ = t[14];
        head_b_ = t[15][0];
        cat_.assign(kImageFeatures + kSonarHidden, 0.f);
        s1_.assign(kSonarHidden, 0.f);
        z_.assign(kFused, 0.f);
        loaded_ = true;
        return true;
    }

    bool loaded() const { return loaded_; }
    int sonar_inputs() const { return sonar_n_; }   // 8 or 9 (after load())

    // Gaussian mean (before clipping). image: 84*84*9 bytes; sonar: sonar_inputs() values
    // (the 8 encoder values, then the direction value for a 9-input model).
    float mean_action(const uint8_t* image, const float* sonar) {
        const std::vector<float>& f = cnn_.forward(image);
        std::memcpy(cat_.data(), f.data(), sizeof(float)*kImageFeatures);
        detail::dense(w1_.data(), b1_.data(), sonar, sonar_n_, kSonarHidden, true, s1_.data());
        detail::dense(w2_.data(), b2_.data(), s1_.data(), kSonarHidden, kSonarHidden, true, cat_.data() + kImageFeatures);
        detail::dense(wf_.data(), bf_.data(), cat_.data(), kImageFeatures + kSonarHidden, kFused, true, z_.data());
        float a = head_b_;
        for (int i = 0; i < kFused; ++i) a += head_[i]*z_[i];
        return a;
    }

    // Steering command in [-1, 1] (a > 0 turns left), as SB3 predict(deterministic=True).
    float act(const uint8_t* image, const float* sonar) {
        const float a = mean_action(image, sonar);
        return a < -1.f ? -1.f : (a > 1.f ? 1.f : a);
    }

    // The 256 fused features of the last call (for tests/diagnostics).
    const std::vector<float>& features() const { return z_; }

private:
    bool loaded_ = false;
    int sonar_n_ = 0;
    detail::NatureCnn cnn_;
    std::vector<float> w1_, b1_, w2_, b2_, wf_, bf_, head_;
    float head_b_ = 0.f;
    std::vector<float> cat_, s1_, z_;
};

}  // namespace rl
