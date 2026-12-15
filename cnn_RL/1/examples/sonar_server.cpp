// HC-SR04 server: measures every 60 ms and hands the readings to other processes by QNX
// message passing (protocol: include/sonar_ipc.hpp).
//
//   measurement thread (SCHED_RR 22, echo edge pulses at 23): trigger -> echo edges -> ring buffer
//                                                             -> replies held for waiting clients
//   main thread: MsgReceive on the name "raspbot_sonar" (name_attach)
//
// The measurement is the same as avoid_drive's own sonar thread (pins, 60 ms period, 50 ms edge
// timeout, priorities), so the readings match what the policy was tested with. The server only
// reports the raw distance; the 2 cm / range checks stay in the client.
//
// Usage: sonar_server [--print]     (--print: print each reading)
// Start it before the client, e.g.  ./sonar_server &   ./avoid_drive ccw --o8 --sonar-ipc ...
// Ctrl+C (or kill) stops it.
#include "qnx_gpio.hpp"
#include "sonar_ipc.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <string>
#include <sys/dispatch.h>
#include <sys/neutrino.h>
#include <thread>
#include <time.h>
#include <unistd.h>
#include <vector>

namespace {

constexpr unsigned kTrigger = 23;                 // physical pin 16
constexpr unsigned kEcho = 24;                    // physical pin 18
constexpr int kEchoEvent = 1;
constexpr int kEchoPulsePriority = 23;            // as avoid_drive (see its constants)
constexpr int kSonarPriority = 22;
constexpr double kSonarPeriodS = 0.06;
constexpr std::uint64_t kEdgeTimeoutNs = 50'000'000ULL;
constexpr double kSpeedOfSoundCmPerUs = 0.0343;
constexpr std::uint32_t kHistory = 16;            // readings kept for clients that fall behind

using Rcvid = decltype(MsgReceive(0, nullptr, 0, nullptr));

std::atomic<bool> stopping{false};
void interrupt(int) { stopping = true; }

double now_s() {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    return static_cast<double>(t.tv_sec) + 1e-9*static_cast<double>(t.tv_nsec);
}

// ----- shared state: readings ring buffer + clients waiting for the next reading -------------
struct Waiting {
    Rcvid rcvid;
    std::uint32_t after_seq;
};

class Readings {
public:
    // Readings newer than after_seq (oldest first, at most kMaxReadings). False if there is none.
    bool collect(std::uint32_t after_seq, sonar_ipc::Reply* reply) const {
        reply->count = 0;
        reply->last_seq = seq_;
        if (seq_ == 0 || after_seq >= seq_) return false;
        std::uint32_t first = std::max(after_seq + 1, seq_ >= kHistory ? seq_ - kHistory + 1 : 1u);
        if (seq_ - first + 1 > sonar_ipc::kMaxReadings) first = seq_ - sonar_ipc::kMaxReadings + 1;
        for (std::uint32_t s = first; s <= seq_; ++s) reply->readings[reply->count++] = ring_[s % kHistory];
        return true;
    }

    // Called by the receive thread: reply now, or keep the client waiting for the next reading.
    void request(Rcvid rcvid, std::uint32_t after_seq) {
        std::lock_guard<std::mutex> lock(mutex_);
        sonar_ipc::Reply reply{};
        if (collect(after_seq, &reply)) MsgReply(rcvid, EOK, &reply, sizeof(reply));
        else waiting_.push_back({rcvid, after_seq});
    }

    // Called by the measurement thread: store the reading and answer every waiting client.
    void push(double completion_s, double raw_cm) {
        std::lock_guard<std::mutex> lock(mutex_);
        ++seq_;
        ring_[seq_ % kHistory] = {completion_s, raw_cm};
        for (const Waiting& w : waiting_) {
            sonar_ipc::Reply reply{};
            collect(w.after_seq, &reply);
            MsgReply(w.rcvid, EOK, &reply, sizeof(reply));   // fails harmlessly if the client is gone
        }
        waiting_.clear();
    }

    // On shutdown: unblock waiting clients with an error.
    void close() {
        std::lock_guard<std::mutex> lock(mutex_);
        for (const Waiting& w : waiting_) MsgError(w.rcvid, ESHUTDOWN);
        waiting_.clear();
    }

private:
    std::mutex mutex_;
    sonar_ipc::Reading ring_[kHistory]{};
    std::uint32_t seq_ = 0;             // number of readings so far (sequence of the newest)
    std::vector<Waiting> waiting_;
};

// ----- measurement thread (same as avoid_drive's sonar_loop) -----------------------------------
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

void measure_loop(Readings& readings, qnx_gpio::Client& gpio, int channel, bool print, std::atomic<bool>* failed) {
    double next = now_s();
    const double start = next;
    while (!stopping) {
        const timespec t{static_cast<time_t>(next), static_cast<long>((next - std::floor(next))*1e9)};
        while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &t, nullptr) == EINTR && !stopping) {}
        if (stopping) break;
        drain_edges(channel);
        const timespec pulse_width{0, 10'000L};
        if (!gpio.write(kTrigger, qnx_gpio::Level::high) || nanosleep(&pulse_width, nullptr) != 0 ||
            !gpio.write(kTrigger, qnx_gpio::Level::low)) {
            std::fprintf(stderr, "error: ultrasonic trigger\n");
            *failed = true;
            stopping = true;
            break;
        }
        double rising = 0., falling = 0., raw_cm = NAN;
        if (receive_edge(channel, &rising) && receive_edge(channel, &falling) && falling > rising) {
            raw_cm = (falling - rising)*1e6*kSpeedOfSoundCmPerUs/2.0;
        }
        const double completion = std::isnan(raw_cm) ? now_s() : falling;
        readings.push(completion, raw_cm);
        if (print) std::printf("%8.3f s  %s\n", completion - start,
                               std::isnan(raw_cm) ? "timeout" : (std::to_string(raw_cm) + " cm").c_str());
        next = std::fmax(next + kSonarPeriodS, completion);   // overrun: start right after
    }
}

}  // namespace

int main(int argc, char** argv) {
    const bool print = argc == 2 && std::strcmp(argv[1], "--print") == 0;
    if (argc > 2 || (argc == 2 && !print)) {
        std::fprintf(stderr, "Usage: %s [--print]\n", argv[0]);
        return 1;
    }
    std::signal(SIGINT, interrupt);
    std::signal(SIGTERM, interrupt);

    // GPIO (as avoid_drive / ultrasonic_min): echo edges arrive as pulses on a private channel.
    const int channel = ChannelCreate(_NTO_CHF_PRIVATE);
    if (channel == -1) { std::perror("ChannelCreate"); return 1; }
    const int connection = ConnectAttach(0, 0, channel, _NTO_SIDE_CHANNEL, 0);
    if (connection == -1) { std::perror("ConnectAttach"); ChannelDestroy(channel); return 1; }
    qnx_gpio::Client gpio;
    if (!gpio.is_open() || !gpio.setup(kTrigger, qnx_gpio::Direction::output) ||
        !gpio.write(kTrigger, qnx_gpio::Level::low) ||
        !gpio.setup_with_pull(kEcho, qnx_gpio::Direction::input, qnx_gpio::Pull::off) ||
        !gpio.add_edge_event(kEcho, connection, qnx_gpio::Edge::both, kEchoEvent, kEchoPulsePriority)) {
        std::perror("initialize ultrasonic GPIO");
        ConnectDetach(connection);
        ChannelDestroy(channel);
        return 1;
    }

    // Name for the clients (/dev/name/local/raspbot_sonar).
    name_attach_t* attach = name_attach(nullptr, sonar_ipc::kName, 0);
    if (!attach) {
        std::perror("name_attach (is another sonar_server running?)");
        ConnectDetach(connection);
        ChannelDestroy(channel);
        return 1;
    }

    Readings readings;
    std::atomic<bool> failed{false};
    // Ctrl+C must reach the main thread (blocked in MsgReceive), so the measurement thread is
    // started with SIGINT / SIGTERM blocked (threads inherit the mask).
    sigset_t stop_signals;
    sigemptyset(&stop_signals);
    sigaddset(&stop_signals, SIGINT);
    sigaddset(&stop_signals, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &stop_signals, nullptr);
    std::thread measure(measure_loop, std::ref(readings), std::ref(gpio), channel, print, &failed);
    pthread_sigmask(SIG_UNBLOCK, &stop_signals, nullptr);
    sched_param param{};
    param.sched_priority = kSonarPriority;
    if (pthread_setschedparam(measure.native_handle(), SCHED_RR, &param) != 0) {
        std::fprintf(stderr, "warning: could not set the measurement thread priority\n");
    }
    std::printf("sonar_server: serving \"%s\" (reading every %.0f ms). Ctrl+C stops.\n", sonar_ipc::kName,
                kSonarPeriodS*1000.);
    std::fflush(stdout);

    // Receive loop. name_attach channels also get connect messages and system pulses.
    union {
        _pulse pulse;
        std::uint16_t type;
        sonar_ipc::Request request;
    } msg;
    unsigned clients = 0;
    while (!stopping) {
        _msg_info info{};
        const Rcvid rcvid = MsgReceive(attach->chid, &msg, sizeof(msg), &info);
        if (rcvid == -1) {
            if (errno == EINTR) continue;           // Ctrl+C: the loop condition ends it
            std::perror("MsgReceive");
            break;
        }
        if (rcvid == 0) {                           // pulse
            if (msg.pulse.code == _PULSE_CODE_DISCONNECT) {   // a client closed its connection
                ConnectDetach(msg.pulse.scoid);
                if (clients) --clients;
            }
            continue;                               // _PULSE_CODE_UNBLOCK: the reply comes within 60 ms anyway
        }
        if (msg.type == _IO_CONNECT) {              // name_open()
            ++clients;
            std::printf("client connected (%u)\n", clients);
            std::fflush(stdout);
            MsgReply(rcvid, EOK, nullptr, 0);
            continue;
        }
        if (msg.type == sonar_ipc::kGetReadings && info.srcmsglen >= static_cast<decltype(info.srcmsglen)>(sizeof(sonar_ipc::Request))) {
            readings.request(rcvid, msg.request.after_seq);
            continue;
        }
        MsgError(rcvid, ENOSYS);                    // other _IO_* messages and unknown requests
    }

    stopping = true;
    measure.join();
    readings.close();
    name_detach(attach, 0);
    ConnectDetach(connection);
    ChannelDestroy(channel);
    std::printf("sonar_server stopped%s\n", failed ? " (error)" : "");
    return failed ? 1 : 0;
}
