// Per-frame cost of the full on-car policy pipeline, without the camera:
//   camera adapter  NV12 2304x1296 -> 84x84x3   (reference path and camera_nv12.hpp fast path)
//   frame stack     rl::FrameStack -> 84x84x9
//   policy          rl::PolicyCNN::act + rl::SteeringPwm
// Run it on the Pi 5 under QNX to check the latency budget (capture -> motor write <= ~50 ms,
// raspbot_sim_v0/docs/RL_ENVIRONMENT.md). Single-threaded on purpose (camera/motor threads
// share the CPU on the car).
//
// Host build:
//   g++ -std=c++17 -O3 -I.. pipeline_bench.cpp -o pipeline_bench $(pkg-config --cflags --libs opencv4)
// QNX build (SDP 8.0 environment loaded; same OpenCV libs as examples/lane_preview.cpp):
//   qcc -Vgcc_ntoaarch64le -lang-c++ -std=gnu++17 -O3 -I.. -I$QNX_TARGET/usr/include/opencv4
//       pipeline_bench.cpp -o pipeline_bench -lopencv_imgproc -lopencv_core
// Run:  ./pipeline_bench [policy.bin]     (default: policy_golden_weights.bin, same size network)
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "camera_nv12.hpp"
#include "policy_cnn.hpp"
#include "preprocess.hpp"

using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

static void report(const char* name, std::vector<double> v) {
    std::sort(v.begin(), v.end());
    double sum = 0;
    for (double x : v) sum += x;
    std::printf("%-34s mean %7.3f ms   p50 %7.3f   p99 %7.3f   max %7.3f\n", name, sum / v.size(),
                v[v.size() / 2], v[v.size() * 99 / 100], v.back());
}

int main(int argc, char** argv) {
    const char* weights = argc > 1 ? argv[1] : "policy_golden_weights.bin";
    rl::PolicyCNN policy;
    std::string error;
    if (!policy.load(weights, &error)) { std::printf("load failed: %s\n", error.c_str()); return 1; }
    cv::setNumThreads(1);

    const int w = 2304, h = 1296;
    // Smooth synthetic scene (like a camera image) so both paths see realistic data.
    cv::Mat seed(54, 96, CV_8UC3), rgb_scene, yuv;
    cv::randu(seed, 0, 256);
    cv::resize(seed, rgb_scene, cv::Size(w, h), 0, 0, cv::INTER_CUBIC);
    cv::cvtColor(rgb_scene, yuv, cv::COLOR_RGB2YUV_I420);
    cv::Mat y = yuv.rowRange(0, h).clone(), uv(h / 2, w / 2, CV_8UC2);
    const uint8_t* u = yuv.ptr<uint8_t>(h);
    const uint8_t* v = yuv.ptr<uint8_t>(h) + (h / 2) * (w / 2);
    for (int r = 0; r < h / 2; ++r)
        for (int c = 0; c < w / 2; ++c) {
            uv.at<cv::Vec2b>(r, c)[0] = u[r * (w / 2) + c];
            uv.at<cv::Vec2b>(r, c)[1] = v[r * (w / 2) + c];
        }

    rl::Nv12PolicyFrame fast;
    cv::Mat rgb, small;
    std::vector<uint8_t> frame_ref(rl::kFrameBytes), frame(rl::kFrameBytes), obs(rl::kObservationBytes);
    rl::FrameStack stack;
    rl::SteeringPwm pwm;

    const int warmup = 5, runs = 100;
    std::vector<double> t_ref, t_fast, t_stack, t_policy, t_total;
    int worst = 0;
    volatile int sink = 0;
    for (int i = 0; i < warmup + runs; ++i) {
        auto t = Clock::now();
        cv::cvtColorTwoPlane(y, uv, rgb, cv::COLOR_YUV2RGB_NV12);                   // reference path
        cv::resize(rgb, small, cv::Size(960, 540), 0, 0, cv::INTER_AREA);
        rl::preprocess(small.data, small.step, frame_ref.data());
        const double a = ms_since(t);

        const auto start = Clock::now();
        t = Clock::now();
        if (!fast(y.data, y.step, uv.data, uv.step, w, h, frame.data())) { std::printf("fast path failed\n"); return 1; }
        const double b = ms_since(t); t = Clock::now();
        if (!stack.ready()) stack.reset(frame.data()); else stack.push(frame.data());
        stack.observation(obs.data());
        const double c = ms_since(t); t = Clock::now();
        const auto lr = pwm(policy.act(obs.data()));
        sink = sink + lr[0];
        const double d = ms_since(t);
        for (size_t k = 0; k < frame.size(); ++k) worst = std::max(worst, std::abs(int(frame[k]) - int(frame_ref[k])));
        if (i >= warmup) {
            t_ref.push_back(a); t_fast.push_back(b); t_stack.push_back(c); t_policy.push_back(d);
            t_total.push_back(ms_since(start));
        }
    }
    report("camera adapter, reference path", t_ref);
    report("camera adapter, fast path (used)", t_fast);
    report("frame stack", t_stack);
    report("policy CNN + PWM", t_policy);
    report("total per frame (fast path)", t_total);
    std::printf("fast vs reference policy frame: max |diff| %d DN %s\n", worst, worst <= 1 ? "(OK)" : "(CHECK)");
    return worst <= 1 ? 0 : 1;
}
