// O-7 final policy on the car: lane following + obstacle avoidance (camera + ultrasonic).
//
//   camera NV12 2304x1296 --(callback: copy + capture time)--> latest frame
//   control thread, once per frame:
//       rl::Nv12PolicyFrame -> rl::FrameStack (84x84x9)
//       rl::SonarEncoder::encode(capture time) (8 values) + direction (+1 ccw / -1 cw)
//       rl::PolicyFusion::act -> steering a in [-1, 1] -> latest action
//   sonar thread: one HC-SR04 measurement every 60 ms (absolute timer) -> SonarEncoder::push
//                 (--sonar-ipc: MsgSend to sonar_server, which measures, -> SonarEncoder::push)
//   motor thread: 50 Hz, writes the PWM of the latest action ([0x01, dir, L, dir, R])
//
// Matches the simulator the policy was trained in (raspbot_avoid/rlenv: control_timing.py,
// sonar_thread.py, action_mapping.py; docs/QNX_DEPLOYMENT.md section 5):
//   - wheels stopped for the first second; the first frame after it resets the frame stack;
//   - one inference per camera frame; the motor tick writes only the newest action;
//   - PWM: left = floor(70 - 30a + 0.5), right = floor(70 + 30a + 0.5) (rl::SteeringPwm);
//   - sonar values are built from the readings COMPLETED by the frame's capture time.
//
// Safety: motors are stopped ([0x02, 0x00]) at start, on exit, on Ctrl+C, at the time limit,
// when no camera frame arrives for 0.25 s while driving, and on any device error.
// Run first with --dry-run (no motor commands; the log shows what it would do), then with
// the wheels off the floor to check --forward-bit and the left/right wiring.
//
// Usage: avoid_drive ccw|cw [--policy policy_avoid.bin] [--unit 3] [--seconds 30]
//                    [--dry-run] [--forward-bit 1] [--log avoid_log.csv] [--save-every 0]
//                    [--sonar-log sonar_log.csv] [--sonar-range 1.0]
//   --sonar-range R (m, 0 < R <= 1): readings farther than R count as "no echo" (the policy was
//   trained with 1 m). Nearer readings keep their values (still normalized by 1 m). Use it when
//   people / furniture stand within 1 m of the track and trigger swerves.
//   --steer-scale K: the wheels get clip(K * policy action, -1, 1) (sim-to-real steering gain;
//   default 1). --fixed-action A: ignore the policy and drive with steering A after the start
//   stop (open-loop turning test; use a short --seconds). The log column `action` is what the
//   wheels got; `policy_action` (last column) is the policy's own output.
//   --trim T: add T to the wheel steering after --steer-scale / --fixed-action, then clip to
//   [-1, 1] (straight-line trim; T < 0 steers right, for a car that drifts left). One PWM step
//   per wheel is 1/30 = 0.0333, so use multiples like -0.034, -0.067, -0.1.
//   --steer-max M (0 < M <= 1): limit the wheel steering to [-M, M] after --trim (caps how hard
//   the car turns; the policy's own output is still logged in policy_action).
//   --steer-map: convert the policy steering with kSteerMap (below) before --steer-scale.
//   --o8: for O-8 policies (raspbot_avoid configs/avoid_env_o8.json): HSV label frames
//   (rl_common/hsv_segment.hpp), sonar observation scale 0.6 m and readings beyond 0.6 m ignored.
//   Same as --hsv plus 0.6 m; a later --sonar-range overrides the cut-off.
//   --sonar-ipc: take the sonar readings from the sonar_server process (QNX message passing,
//   include/sonar_ipc.hpp) instead of measuring here. Start ./sonar_server first; if it stops,
//   the car stops. Range / 2 cm checks, --sonar-log and the counters work the same.
//   ccw/cw: driving direction around the track, seen from above (ccw: the inner lane and the
//   yellow center line are on the car's left). The car drives the OUTER lane.
#include <camera/camera_api.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <devctl.h>
#include <fcntl.h>
#include <hw/i2c.h>
#include <limits>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <string>
#include <sys/neutrino.h>
#include <thread>
#include <time.h>
#include <unistd.h>
#include <vector>

#include "qnx_gpio.hpp"
#include "camera_nv12.hpp"
#include "hsv_segment.hpp"
#include "policy_fusion.hpp"
#include "preprocess.hpp"
#include "sonar_features.hpp"
#include "sonar_ipc.hpp"
#include <optional>
#include <sys/dispatch.h>

namespace {

// ----- constants (training values: raspbot_avoid/configs/rl_env.json) -------------------------
constexpr const char* kI2cDevice = "/dev/i2c1";
constexpr unsigned kRaspbotAddress = 0x16;
constexpr unsigned kTrigger = 23;                 // physical pin 16
constexpr unsigned kEcho = 24;                    // physical pin 18
constexpr int kEchoEvent = 1;
// Thread priorities (SCHED_RR). On the car the echo edge times came out ~20 ms late whenever a
// measurement overlapped the frame processing (~22 ms at priority 20): every 0.3 s (the beat of
// 60 ms sonar and 33 ms camera) a reading was ~0 cm or ~340 cm. So the echo pulses are received
// above every other thread, and the frame processing runs below the GPIO server, which must
// deliver the edges (its priority is not visible to qnxuser; QNX servers default to 10).
constexpr int kEchoPulsePriority = 23;
constexpr int kSonarPriority = 22;
constexpr int kMotorPriority = 21;
constexpr int kControlPriority = 9;
constexpr double kSonarPeriodS = 0.06;            // sonar.period_s
constexpr std::uint64_t kEdgeTimeoutNs = 50'000'000ULL;
constexpr double kSpeedOfSoundCmPerUs = 0.0343;
// HC-SR04 cannot measure below 2 cm (simulator min_range_m 0.02). A shorter pulse is an
// artifact: on the car ~7% of readings came out near 0 cm (both echo edges delivered almost
// together), which the policy reads as an obstacle at the bumper. Such readings are dropped
// (NaN, like a timeout / no echo).
constexpr double kMinRangeCm = 2.0;
constexpr double kMotorPeriodS = 1.0/50;          // timing.motor_update_hz
constexpr double kStartStopS = 1.0;               // wheels stopped before the first action
constexpr double kFrameWatchdogS = 0.25;          // stop if no frame for this long while driving

// --steer-map: policy steering -> wheel steering so the real car turns like the simulator the
// policy was trained in. From open-loop tests (2 s at steering a, then stop; 2026-12-14):
//   heading change    a = 0.3    0.5    0.7    1.0
//   simulator             8.7    47     94.6   167.8 deg
//   real car (left)      13.1    37.9   70.4   107.5 deg (after removing a +4.1 deg drift at a = 0)
// The simulator barely turns below |a| = 0.25 and turns harder than the car at large |a|; the
// car turns more at small |a|. Entry i is for |policy a| = 0.05 i; symmetric (right turns were
// not measured, assumed mirror images); linear in between.
constexpr float kSteerMap[21] = {0.000f, 0.001f, 0.003f, 0.005f, 0.007f, 0.036f, 0.199f, 0.332f, 0.407f, 0.485f,
                                 0.556f, 0.625f, 0.698f, 0.799f, 0.896f, 1.000f, 1.000f, 1.000f, 1.000f, 1.000f,
                                 1.000f};

float steer_map(float a) {
    const float x = std::fmin(std::fabs(a), 1.f)*20.f;
    const int i = std::min(static_cast<int>(x), 19);
    const float w = kSteerMap[i] + (kSteerMap[i + 1] - kSteerMap[i])*(x - static_cast<float>(i));
    return a < 0.f ? -w : w;
}

volatile std::sig_atomic_t interrupted = 0;
void interrupt(int) { interrupted = 1; }

double now_s() {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    return static_cast<double>(t.tv_sec) + 1e-9*static_cast<double>(t.tv_nsec);
}

timespec to_timespec(double s) {
    timespec t{};
    t.tv_sec = static_cast<time_t>(s);
    t.tv_nsec = static_cast<long>((s - static_cast<double>(t.tv_sec))*1e9);
    if (t.tv_nsec >= 1'000'000'000L) { ++t.tv_sec; t.tv_nsec -= 1'000'000'000L; }
    return t;
}

void sleep_until(double s) {
    const timespec t = to_timespec(s);
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &t, nullptr) == EINTR && !interrupted) {}
}

void set_priority(std::thread& thread, int priority, const char* name) {
    sched_param param{};
    param.sched_priority = priority;
    const int error = pthread_setschedparam(thread.native_handle(), SCHED_RR, &param);
    if (error != 0) std::fprintf(stderr, "warning: %s priority %d not set: %s\n", name, priority, std::strerror(error));
}

// ----- motors -------------------------------------------------------------------------------
class Motors {
public:
    Motors(bool dry_run, std::uint8_t forward_bit) : dry_(dry_run), forward_(forward_bit) {}
    ~Motors() { stop(); if (fd_ >= 0) close(fd_); }

    bool open_device() {
        if (dry_) return true;
        fd_ = open(kI2cDevice, O_RDWR);
        if (fd_ < 0) { std::perror("open /dev/i2c1"); return false; }
        return stop();
    }

    bool drive(int left, int right) {
        const std::uint8_t command[] = {0x01, forward_, static_cast<std::uint8_t>(left),
                                        forward_, static_cast<std::uint8_t>(right)};
        return send(command, sizeof(command));
    }

    bool stop() {
        const std::uint8_t command[] = {0x02, 0x00};
        return send(command, sizeof(command));
    }

private:
    bool send(const std::uint8_t* bytes, std::size_t count) {
        if (dry_) return true;
        if (fd_ < 0) return false;
        std::lock_guard<std::mutex> lock(mutex_);
        struct Packet {
            i2c_send_t header;
            std::uint8_t data[5];
        } packet{};
        packet.header.slave.addr = kRaspbotAddress;
        packet.header.slave.fmt = I2C_ADDRFMT_7BIT;
        packet.header.len = static_cast<unsigned>(count);
        packet.header.stop = 1;
        std::memcpy(packet.data, bytes, count);
        const int status = devctl(fd_, DCMD_I2C_SEND, &packet, sizeof(i2c_send_t) + count, nullptr);
        if (status != EOK) { errno = status; return false; }
        return true;
    }

    bool dry_;
    std::uint8_t forward_;
    int fd_ = -1;
    std::mutex mutex_;
};

// ----- shared state ---------------------------------------------------------------------------
struct Frame {
    std::vector<std::uint8_t> y, uv;
    std::size_t y_stride = 0, uv_stride = 0;
    int width = 0, height = 0;
    double capture_s = 0.;
    std::uint64_t seq = 0;
};

struct Shared {
    std::mutex frame_mutex;
    std::condition_variable frame_ready;
    Frame latest;                       // newest frame from the camera callback
    std::uint64_t frames = 0;

    std::mutex sonar_mutex;             // guards encoder (pushed by sonar thread, read by control)
    rl::SonarEncoder encoder;

    std::atomic<bool> driving{false};   // after the start stop, set by the control thread
    std::atomic<float> action{0.f};     // newest steering
    std::atomic<double> last_frame_s{0.};
    std::atomic<bool> failed{false};
    std::atomic<bool> stopping{false};

    double start_s = 0.;                // program start (log times are relative to it)
    std::atomic<unsigned> sonar_readings{0}, sonar_timeouts{0}, sonar_short{0}, sonar_beyond{0};
    std::atomic<unsigned> sonar_ipc_missed{0};   // --sonar-ipc: replies that skipped readings
};

void fail(Shared& shared, const char* what) {
    std::fprintf(stderr, "error: %s\n", what);
    shared.failed = true;
    shared.frame_ready.notify_all();
}

// Camera callback: copy the planes (the buffer is only valid during the call) and stamp the
// arrival time on CLOCK_MONOTONIC as the capture time (see README: camera latency).
void frame_callback(camera_handle_t, camera_buffer_t* buffer, void* context) {
    const double t = now_s();
    auto& shared = *static_cast<Shared*>(context);
    if (!buffer || !buffer->framebuf || buffer->frametype != CAMERA_FRAMETYPE_NV12) return;
    const auto& d = buffer->framedesc.nv12;
    if (!d.width || !d.height || d.width % 2 || d.height % 2 || d.stride < d.width ||
        d.uv_stride < d.width || d.uv_offset <= 0 ||
        d.width > static_cast<unsigned>(std::numeric_limits<int>::max()) ||
        d.height > static_cast<unsigned>(std::numeric_limits<int>::max())) return;
    std::lock_guard<std::mutex> lock(shared.frame_mutex);
    Frame& f = shared.latest;
    f.width = static_cast<int>(d.width);
    f.height = static_cast<int>(d.height);
    f.y_stride = d.stride;
    f.uv_stride = d.uv_stride;
    f.y.resize(static_cast<std::size_t>(d.stride)*d.height);
    f.uv.resize(static_cast<std::size_t>(d.uv_stride)*(d.height/2));
    std::memcpy(f.y.data(), buffer->framebuf, f.y.size());
    std::memcpy(f.uv.data(), buffer->framebuf + d.uv_offset, f.uv.size());
    f.capture_s = t;
    f.seq = ++shared.frames;
    shared.frame_ready.notify_one();
}

// ----- sonar thread ---------------------------------------------------------------------------
bool receive_edge(int channel, double* t) {
    const std::uint64_t timeout = kEdgeTimeoutNs;
    if (TimerTimeout(CLOCK_MONOTONIC, _NTO_TIMEOUT_RECEIVE, nullptr, &timeout, nullptr) == -1) return false;
    _pulse pulse{};
    if (MsgReceivePulse(channel, &pulse, sizeof(pulse), nullptr) == -1) return false;
    *t = now_s();
    return pulse.code == _PULSE_CODE_MINAVAIL && pulse.value.sival_int == kEchoEvent;
}

void drain_edges(int channel) {                   // drop edges left over from a timed-out reading
    for (;;) {
        const std::uint64_t zero = 0;
        if (TimerTimeout(CLOCK_MONOTONIC, _NTO_TIMEOUT_RECEIVE, nullptr, &zero, nullptr) == -1) return;
        _pulse pulse{};
        if (MsgReceivePulse(channel, &pulse, sizeof(pulse), nullptr) == -1) return;
    }
}

// One finished measurement (raw_cm NaN = timeout) -> counters, sonar_log, SonarEncoder.
// sonar_log (optional): one line per measurement: t_s (completion, from program start),
// raw_cm (before the 2 cm check; empty on timeout), status ok / timeout / short / beyond.
void record_reading(Shared& shared, FILE* sonar_log, double range_cm, double completion, double raw_cm) {
    const bool timeout = std::isnan(raw_cm);
    const bool too_short = !timeout && raw_cm < kMinRangeCm;
    const bool beyond = !timeout && !too_short && raw_cm > range_cm;
    const double distance_cm = (too_short || beyond) ? NAN : raw_cm;   // NaN = no reading, as SonarEncoder expects
    ++shared.sonar_readings;
    if (timeout) ++shared.sonar_timeouts;
    if (too_short) ++shared.sonar_short;
    if (beyond) ++shared.sonar_beyond;
    if (sonar_log) {
        if (timeout) std::fprintf(sonar_log, "%.6f,,timeout\n", completion - shared.start_s);
        else std::fprintf(sonar_log, "%.6f,%.2f,%s\n", completion - shared.start_s, raw_cm,
                          too_short ? "short" : (beyond ? "beyond" : "ok"));
    }
    std::lock_guard<std::mutex> lock(shared.sonar_mutex);
    shared.encoder.push(completion, distance_cm);
}

// --sonar-ipc: readings from sonar_server (include/sonar_ipc.hpp) instead of the GPIO. Each
// MsgSend returns the readings newer than the last one received; the server holds the reply until
// the next measurement, so this loop wakes once per reading. If the server stops, the car stops.
void sonar_ipc_loop(Shared& shared, int coid, FILE* sonar_log, double range_cm) {
    std::uint32_t last_seq = 0;
    while (!shared.stopping) {
        const sonar_ipc::Request request{sonar_ipc::kGetReadings, 0, last_seq};
        sonar_ipc::Reply reply{};
        if (MsgSend(coid, &request, sizeof(request), &reply, sizeof(reply)) == -1) {
            if (errno == EINTR) continue;
            fail(shared, "sonar_server connection lost");
            return;
        }
        if (last_seq != 0 && reply.last_seq - last_seq > reply.count) ++shared.sonar_ipc_missed;
        for (std::uint32_t i = 0; i < reply.count && i < sonar_ipc::kMaxReadings; ++i) {
            record_reading(shared, sonar_log, range_cm, reply.readings[i].completion_s, reply.readings[i].raw_cm);
        }
        last_seq = reply.last_seq;
    }
}

// Own HC-SR04 measurement (default; the same loop runs in sonar_server for --sonar-ipc).
void sonar_loop(Shared& shared, qnx_gpio::Client& gpio, int channel, FILE* sonar_log, double range_cm) {
    double next = now_s();
    while (!shared.stopping) {
        sleep_until(next);
        drain_edges(channel);
        const timespec pulse_width{0, 10'000L};
        if (!gpio.write(kTrigger, qnx_gpio::Level::high) || nanosleep(&pulse_width, nullptr) != 0 ||
            !gpio.write(kTrigger, qnx_gpio::Level::low)) {
            fail(shared, "ultrasonic trigger");
            return;
        }
        double rising = 0., falling = 0.;
        double raw_cm = NAN;
        if (receive_edge(channel, &rising) && receive_edge(channel, &falling) && falling > rising) {
            raw_cm = (falling - rising)*1e6*kSpeedOfSoundCmPerUs/2.0;
        }
        const double completion = std::isnan(raw_cm) ? now_s() : falling;
        record_reading(shared, sonar_log, range_cm, completion, raw_cm);
        next = std::fmax(next + kSonarPeriodS, completion);   // overrun: start right after
    }
}

// ----- motor thread ---------------------------------------------------------------------------
void motor_loop(Shared& shared, Motors& motors) {
    const rl::SteeringPwm pwm;                     // base 70, gain 30, 0..255 (training values)
    bool was_driving = false;
    double next = now_s();
    while (!shared.stopping) {
        next += kMotorPeriodS;
        sleep_until(next);
        const bool driving = shared.driving && !shared.failed;
        if (driving && now_s() - shared.last_frame_s > kFrameWatchdogS) {
            fail(shared, "no camera frame for 0.25 s while driving");
            break;
        }
        bool ok = true;
        if (driving) {
            const auto lr = pwm(shared.action.load());
            ok = motors.drive(lr[0], lr[1]);
        } else if (was_driving) {
            ok = motors.stop();
        }
        was_driving = driving;
        if (!ok) { fail(shared, "motor I2C write"); break; }
    }
    (void)motors.stop();
}

// ----- control (inference) thread ------------------------------------------------------------
struct Options {
    float direction = 0.f;
    std::string policy = "policy_avoid.bin";
    long unit = 3;
    double seconds = 30.;
    bool dry_run = false;
    std::uint8_t forward_bit = 1;
    std::string log = "avoid_log.csv";
    std::string sonar_log;              // empty: no per-measurement sonar log
    bool sonar_ipc = false;             // --sonar-ipc: readings from sonar_server
    double sonar_range_m = 1.0;         // readings beyond this count as no echo; 0 = sonar off
    double steer_scale = 1.0;           // wheels get clip(steer_scale * policy action)
    double trim = 0.0;                  // --trim: added to the wheel steering (straight-line trim)
    double steer_max = 1.0;             // --steer-max: |wheel steering| limit
    bool hsv = false;                   // --hsv: HSV label frames (O-8 policies)
    double encoder_range_m = 1.0;       // sonar observation scale the policy was trained with
    bool fixed = false;                 // --fixed-action: open-loop steering test
    bool steer_map = false;             // --steer-map: simulator-equivalent wheel steering
    float fixed_action = 0.f;
    long save_every = 0;
};

void control_loop(Shared& shared, rl::PolicyFusion& policy, const Options& opt, double start_s) {
    rl::Nv12PolicyFrame adapter;
    rl::HsvSegmenter hsv;
    rl::FrameStack stack;
    std::vector<std::uint8_t> small(rl::kFrameBytes), obs(rl::PolicyFusion::kInputBytes);
    const rl::SteeringPwm pwm;
    Frame frame;
    std::uint64_t seen = 0, frame_index = 0;
    FILE* log = std::fopen(opt.log.c_str(), "w");
    if (!log) { fail(shared, "cannot open log file"); return; }
    std::fprintf(log, "frame,capture_s,infer_ms,d0,d1,d2,v0,v1,v2,age,seen,direction,action,pwm_left,pwm_right,policy_action\n");
    while (!interrupted && !shared.stopping && !shared.failed) {
        {
            std::unique_lock<std::mutex> lock(shared.frame_mutex);
            if (!shared.frame_ready.wait_for(lock, std::chrono::seconds(2), [&] {
                    return shared.stopping || shared.failed || shared.latest.seq != seen; })) {
                fail(shared, "no camera frame for 2 s");
                break;
            }
            if (shared.stopping || shared.failed) break;
            std::swap(frame, shared.latest);       // take the newest; the callback refills
            seen = frame.seq;
            shared.latest.seq = seen;              // the swapped-in old buffers are not a new frame
        }
        const double t0 = now_s();
        if (!adapter(frame.y.data(), frame.y_stride, frame.uv.data(), frame.uv_stride,
                     frame.width, frame.height, small.data())) {
            fail(shared, "camera frame is not 2304x1296 NV12");
            break;
        }
        if (opt.hsv) hsv.apply(small.data());       // O-8: 4-color label frame, as in training
        if (!shared.driving) {
            if (frame.capture_s - start_s < kStartStopS) continue;   // wheels still stopped
            stack.reset(small.data());                               // first frame of the run
        } else {
            stack.push(small.data());
        }
        stack.observation(obs.data());
        float sonar[rl::PolicyFusion::kSonarMax];
        {
            std::lock_guard<std::mutex> lock(shared.sonar_mutex);
            const auto values = shared.encoder.encode(frame.capture_s);
            std::memcpy(sonar, values.data(), sizeof(float)*values.size());
        }
        sonar[rl::SonarEncoder::kValues] = opt.direction;
        const float policy_a = policy.act(obs.data(), sonar);
        const float mapped = opt.steer_map ? steer_map(policy_a) : policy_a;
        const float raw = opt.fixed ? opt.fixed_action : static_cast<float>(opt.steer_scale)*mapped;
        const float lim = static_cast<float>(opt.steer_max);
        const float a = std::fmax(-lim, std::fmin(lim, raw + static_cast<float>(opt.trim)));
        shared.action = a;
        shared.last_frame_s = frame.capture_s;
        shared.driving = true;
        const double infer_ms = (now_s() - t0)*1e3;
        const auto lr = pwm(a);
        std::fprintf(log, "%llu,%.6f,%.2f", static_cast<unsigned long long>(frame_index), frame.capture_s - start_s, infer_ms);
        for (int i = 0; i <= rl::SonarEncoder::kValues; ++i) std::fprintf(log, ",%.4f", sonar[i]);
        std::fprintf(log, ",%.4f,%d,%d,%.4f\n", a, lr[0], lr[1], policy_a);
        if (opt.save_every > 0 && frame_index % static_cast<std::uint64_t>(opt.save_every) == 0) {
            cv::Mat rgb(rl::kOutputSize, rl::kOutputSize, CV_8UC3, small.data()), bgr;
            cv::cvtColor(rgb, bgr, cv::COLOR_RGB2BGR);
            (void)cv::imwrite("policy_frame_" + std::to_string(frame_index) + ".png", bgr);
        }
        ++frame_index;
        if (frame.capture_s - start_s > kStartStopS + opt.seconds) break;   // time limit
    }
    std::fclose(log);
}

bool parse(int argc, char** argv, Options* opt) {
    if (argc < 2) return false;
    const std::string dir = argv[1];
    if (dir == "ccw") opt->direction = rl::PolicyFusion::kCcw;
    else if (dir == "cw") opt->direction = rl::PolicyFusion::kCw;
    else return false;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        const bool has = i + 1 < argc;
        if (a == "--dry-run") opt->dry_run = true;
        else if (a == "--policy" && has) opt->policy = argv[++i];
        else if (a == "--log" && has) opt->log = argv[++i];
        else if (a == "--sonar-log" && has) opt->sonar_log = argv[++i];
        else if (a == "--sonar-ipc") opt->sonar_ipc = true;
        else if (a == "--sonar-range" && has) opt->sonar_range_m = std::strtod(argv[++i], nullptr);
        else if (a == "--steer-scale" && has) opt->steer_scale = std::strtod(argv[++i], nullptr);
        else if (a == "--steer-map") opt->steer_map = true;
        else if (a == "--trim" && has) opt->trim = std::strtod(argv[++i], nullptr);
        else if (a == "--steer-max" && has) opt->steer_max = std::strtod(argv[++i], nullptr);
        else if (a == "--hsv") opt->hsv = true;
        else if (a == "--o8") { opt->hsv = true; opt->encoder_range_m = 0.6; opt->sonar_range_m = 0.6; }
        else if (a == "--fixed-action" && has) {
            opt->fixed = true;
            opt->fixed_action = static_cast<float>(std::strtod(argv[++i], nullptr));
        }
        else if (a == "--unit" && has) opt->unit = std::strtol(argv[++i], nullptr, 10);
        else if (a == "--seconds" && has) opt->seconds = std::strtod(argv[++i], nullptr);
        else if (a == "--save-every" && has) opt->save_every = std::strtol(argv[++i], nullptr, 10);
        else if (a == "--forward-bit" && has) {
            const long b = std::strtol(argv[++i], nullptr, 10);
            if (b != 0 && b != 1) return false;
            opt->forward_bit = static_cast<std::uint8_t>(b);
        } else return false;
    }
    return opt->unit > CAMERA_UNIT_NONE && opt->unit < CAMERA_UNIT_NUM_UNITS && opt->seconds > 0 &&
           opt->sonar_range_m >= 0 && opt->sonar_range_m <= 1.0 && opt->encoder_range_m > 0 && opt->encoder_range_m <= 1.0 && opt->steer_scale > 0 && opt->steer_scale <= 3.0 && std::fabs(opt->trim) <= 0.3 && opt->steer_max > 0 && opt->steer_max <= 1.0 &&
           opt->fixed_action >= -1.f && opt->fixed_action <= 1.f;
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    if (!parse(argc, argv, &opt)) {
        std::fprintf(stderr, "Usage: %s ccw|cw [--policy policy_avoid.bin] [--unit 3] [--seconds 30] [--dry-run]\n"
                             "       [--forward-bit 1] [--log avoid_log.csv] [--save-every N] [--sonar-log sonar_log.csv]\n"
                             "       [--sonar-range 1.0] [--steer-scale 1.0] [--trim 0] [--steer-max 1]\n"
                             "       [--steer-map] [--fixed-action A] [--hsv] [--o8] [--sonar-ipc]\n", argv[0]);
        return 1;
    }
    std::signal(SIGINT, interrupt);
    std::signal(SIGTERM, interrupt);

    // Policy first: without it the car must not move.
    rl::PolicyFusion policy;
    std::string error;
    if (!policy.load(opt.policy, &error)) {
        std::fprintf(stderr, "policy load failed (%s): %s\n", opt.policy.c_str(), error.c_str());
        return 1;
    }
    if (policy.sonar_inputs() != rl::SonarEncoder::kValues + 1) {
        std::fprintf(stderr, "%s has %d sonar inputs; this program needs the 9-input (direction) model\n",
                     opt.policy.c_str(), policy.sonar_inputs());
        return 1;
    }

    Motors motors(opt.dry_run, opt.forward_bit);
    if (!motors.open_device()) return 1;           // also sends the initial stop

    // Sonar: own HC-SR04 measurement (default) or readings from sonar_server (--sonar-ipc).
    int channel = -1, connection = -1, coid = -1;
    std::optional<qnx_gpio::Client> gpio;
    auto close_sonar = [&] {
        if (coid != -1) name_close(coid);
        if (connection != -1) ConnectDetach(connection);
        if (channel != -1) ChannelDestroy(channel);
    };
    if (opt.sonar_ipc) {
        coid = name_open(sonar_ipc::kName, 0);
        if (coid == -1) { std::perror("name_open raspbot_sonar (start sonar_server first)"); return 1; }
    } else {                                        // ultrasonic GPIO (as examples/ultrasonic_min.cpp)
        channel = ChannelCreate(_NTO_CHF_PRIVATE);
        if (channel == -1) { std::perror("ChannelCreate"); return 1; }
        connection = ConnectAttach(0, 0, channel, _NTO_SIDE_CHANNEL, 0);
        if (connection == -1) { std::perror("ConnectAttach"); close_sonar(); return 1; }
        gpio.emplace();
        if (!gpio->is_open() || !gpio->setup(kTrigger, qnx_gpio::Direction::output) ||
            !gpio->write(kTrigger, qnx_gpio::Level::low) ||
            !gpio->setup_with_pull(kEcho, qnx_gpio::Direction::input, qnx_gpio::Pull::off) ||
            !gpio->add_edge_event(kEcho, connection, qnx_gpio::Edge::both, kEchoEvent, kEchoPulsePriority)) {
            std::perror("initialize ultrasonic GPIO");
            close_sonar();
            return 1;
        }
    }

    // Camera (as examples/lane_preview.cpp); the adapter needs the 2304x1296 viewfinder.
    camera_handle_t handle = CAMERA_HANDLE_INVALID;
    if (camera_open(static_cast<camera_unit_t>(opt.unit), CAMERA_MODE_RO, &handle) != CAMERA_EOK ||
        handle == CAMERA_HANDLE_INVALID) {
        std::fprintf(stderr, "camera_open(unit %ld) failed\n", opt.unit);
        close_sonar();
        return 1;
    }
    int width = 0, height = 0;
    if (camera_get_vf_property(handle, CAMERA_IMGPROP_WIDTH, &width, CAMERA_IMGPROP_HEIGHT, &height) != CAMERA_EOK ||
        width != rl::Nv12PolicyFrame::kWidth || height != rl::Nv12PolicyFrame::kHeight) {
        std::fprintf(stderr, "viewfinder is %dx%d; the policy adapter needs %dx%d\n", width, height,
                     rl::Nv12PolicyFrame::kWidth, rl::Nv12PolicyFrame::kHeight);
        camera_close(handle);
        close_sonar();
        return 1;
    }

    FILE* sonar_log = nullptr;
    if (!opt.sonar_log.empty()) {
        sonar_log = std::fopen(opt.sonar_log.c_str(), "w");
        if (!sonar_log) {
            std::fprintf(stderr, "cannot open %s\n", opt.sonar_log.c_str());
            camera_close(handle);
            close_sonar();
            return 1;
        }
        std::fprintf(sonar_log, "t_s,raw_cm,status\n");
    }

    Shared shared;
    shared.encoder = rl::SonarEncoder(opt.encoder_range_m);
    const double start_s = now_s();
    shared.start_s = start_s;
    std::printf("avoid_drive: %s, policy %s, %s, %.0f s after a %.0f s stop, sonar range %.2f m. Ctrl+C stops.\n",
                argv[1], opt.policy.c_str(), opt.dry_run ? "DRY RUN (no motor commands)" : "MOTORS ON",
                opt.seconds, kStartStopS, opt.sonar_range_m);
    if (opt.hsv || opt.encoder_range_m != 1.0)
        std::printf("O-8 input: %s, sonar observation scale %.2f m\n", opt.hsv ? "HSV label frames" : "camera colors",
                    opt.encoder_range_m);
    if (opt.fixed) std::printf("FIXED ACTION %.2f (policy ignored)\n", opt.fixed_action);
    else {
        if (opt.steer_map) std::printf("steer map ON (policy steering -> simulator-equivalent wheel steering)\n");
        if (opt.steer_scale != 1.0) std::printf("steer scale %.2f\n", opt.steer_scale);
    }
    if (opt.trim != 0.0) std::printf("steer trim %+.3f\n", opt.trim);
    if (opt.steer_max != 1.0) std::printf("steer limit +-%.2f\n", opt.steer_max);
    std::fflush(stdout);
    std::thread sonar = opt.sonar_ipc
        ? std::thread(sonar_ipc_loop, std::ref(shared), coid, sonar_log, opt.sonar_range_m*100.)
        : std::thread(sonar_loop, std::ref(shared), std::ref(*gpio), channel, sonar_log, opt.sonar_range_m*100.);
    std::thread motor(motor_loop, std::ref(shared), std::ref(motors));
    std::thread control(control_loop, std::ref(shared), std::ref(policy), std::cref(opt), start_s);
    set_priority(sonar, kSonarPriority, "sonar");   // edge timestamps need the lowest latency (GPIO mode)
    set_priority(motor, kMotorPriority, "motor");
    set_priority(control, kControlPriority, "control");   // below the GPIO server (see constants)

    const bool camera_ok = camera_start_viewfinder(handle, frame_callback, nullptr, &shared) == CAMERA_EOK;
    if (!camera_ok) fail(shared, "camera_start_viewfinder");

    control.join();                                 // returns at the time limit or on failure
    shared.stopping = true;
    shared.frame_ready.notify_all();
    motor.join();                                   // sends the stop command
    sonar.join();
    (void)motors.stop();
    if (camera_ok) (void)camera_stop_viewfinder(handle);
    (void)camera_close(handle);
    close_sonar();
    if (sonar_log) std::fclose(sonar_log);
    std::printf("sonar: %u readings, %u timeouts, %u dropped below %.0f cm, %u beyond %.0f cm\n",
                shared.sonar_readings.load(), shared.sonar_timeouts.load(), shared.sonar_short.load(), kMinRangeCm,
                shared.sonar_beyond.load(), opt.sonar_range_m*100.);
    if (opt.sonar_ipc) std::printf("sonar from sonar_server (%u replies skipped readings)\n", shared.sonar_ipc_missed.load());
    std::printf("stopped (%s). log: %s\n", shared.failed ? "error" : (interrupted ? "Ctrl+C" : "time limit"),
                opt.log.c_str());
    return shared.failed ? 1 : 0;
}
