// The 8 ultrasonic values the obstacle-avoidance policy reads, header-only C++17.
//
// Same definition as raspbot_avoid/rlenv/sonar_thread.py (SonarThread.observation), newest
// first, built from the readings COMPLETED by the frame's capture time:
//   d_i  = min(distance_m, range_m)/range_m      i = 0..2; 1 for no echo / timeout / farther
//   v_i  = 1 if distance_m <= range_m else 0      ("far / none" vs "exactly range_m")
//   age  = min((capture - completion of newest)/age_scale_s, 1)
//   seen = min((capture - completion of the last reading with v = 1)/seen_scale_s, 1),
//          1 if there was none since reset()
// Defaults: history 3, range 1.0 m, age scale 0.1 s, seen scale 3 s (configs/rl_env.json sonar).
//
// Times are seconds on one monotonic clock (CLOCK_MONOTONIC): `completion` is when the echo
// measurement finished (the falling edge or the timeout), `capture` the camera frame's
// timestamp. A distance of NaN (or negative) means "echo edge timeout" (no reading).
//
// Threading on the car: the sonar thread calls push(), the inference thread calls encode().
// This class is NOT thread-safe; guard it with a mutex with priority inheritance (or let the
// sonar thread publish into a lock-free double buffer and copy it before encode()). encode()
// never allocates.
#pragma once

#include <array>
#include <cmath>

namespace rl {

class SonarEncoder {
public:
    static constexpr int kHistory = 3, kValues = 2*kHistory + 2;
    static constexpr int kBuffer = 16;          // readings kept; > history + readings per frame

    struct Reading {
        double completion_s = 0.;
        double distance_cm = NAN;               // NaN / negative: timeout
    };

    explicit SonarEncoder(double range_m = 1., double age_scale_s = .1, double seen_scale_s = 3.)
        : range_m_(range_m), age_scale_(age_scale_s), seen_scale_(seen_scale_s) { reset(); }

    void reset() {
        count_ = head_ = 0;
        evicted_seen_ = -INFINITY;
    }

    // Readings must come in completion order.
    void push(double completion_s, double distance_cm) {
        if (count_ == kBuffer) {               // the oldest leaves the buffer: keep its "seen" time
            const Reading& old = buffer_[head_];
            if (in_range(old)) evicted_seen_ = old.completion_s;
            head_ = (head_ + 1) % kBuffer;
            --count_;
        }
        buffer_[(head_ + count_) % kBuffer] = Reading{completion_s, distance_cm};
        ++count_;
    }

    std::array<float, kValues> encode(double capture_s) const {
        std::array<float, kValues> out{};
        int used = 0;
        double newest = NAN, seen = -INFINITY;
        for (int k = count_ - 1; k >= 0; --k) {         // newest first
            const Reading& r = buffer_[(head_ + k) % kBuffer];
            if (r.completion_s > capture_s) continue;    // not finished at capture time
            const bool valid = in_range(r);
            if (valid && seen == -INFINITY) seen = r.completion_s;
            if (used < kHistory) {
                if (used == 0) newest = r.completion_s;
                out[used] = valid ? static_cast<float>(std::fmin(r.distance_cm/100., range_m_)/range_m_) : 1.f;
                out[kHistory + used] = valid ? 1.f : 0.f;
                ++used;
            }
        }
        for (int i = used; i < kHistory; ++i) { out[i] = 1.f; out[kHistory + i] = 0.f; }
        if (seen == -INFINITY) seen = evicted_seen_;
        out[2*kHistory] = used ? static_cast<float>(std::fmin((capture_s - newest)/age_scale_, 1.)) : 1.f;
        out[2*kHistory + 1] = seen == -INFINITY ? 1.f : static_cast<float>(std::fmin((capture_s - seen)/seen_scale_, 1.));
        return out;
    }

private:
    bool in_range(const Reading& r) const {
        return r.distance_cm >= 0. && r.distance_cm/100. <= range_m_;   // false for NaN
    }

    double range_m_, age_scale_, seen_scale_;
    std::array<Reading, kBuffer> buffer_{};
    int count_ = 0, head_ = 0;
    double evicted_seen_ = -INFINITY;
};

}  // namespace rl
