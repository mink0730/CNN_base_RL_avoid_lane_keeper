#include "qnx_gpio.hpp"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <sys/neutrino.h>
#include <time.h>
#include <unistd.h>

namespace {

constexpr unsigned kTrigger = 23;  // physical pin 16
constexpr unsigned kEcho = 24;     // physical pin 18
constexpr int kEchoEvent = 1;
constexpr std::uint64_t kEdgeTimeoutNs = 50'000'000ULL;
constexpr double kSpeedOfSoundCmPerUs = 0.0343;

std::int64_t elapsed_nanoseconds(const timespec& start, const timespec& end) {
    return static_cast<std::int64_t>(end.tv_sec - start.tv_sec) * 1'000'000'000LL +
           static_cast<std::int64_t>(end.tv_nsec - start.tv_nsec);
}

bool receive_edge(int channel_id, timespec& timestamp) {
    const std::uint64_t timeout = kEdgeTimeoutNs;
    if (TimerTimeout(CLOCK_MONOTONIC, _NTO_TIMEOUT_RECEIVE,
                     nullptr, &timeout, nullptr) == -1) {
        return false;
    }

    _pulse pulse{};
    if (MsgReceivePulse(channel_id, &pulse, sizeof(pulse), nullptr) == -1) {
        return false;
    }
    if (pulse.code != _PULSE_CODE_MINAVAIL || pulse.value.sival_int != kEchoEvent) {
        errno = EPROTO;
        return false;
    }

    return clock_gettime(CLOCK_MONOTONIC, &timestamp) == 0;
}

}  // namespace

int main() {
    const int channel_id = ChannelCreate(_NTO_CHF_PRIVATE);
    if (channel_id == -1) {
        std::perror("ChannelCreate");
        return 1;
    }

    const int connection_id = ConnectAttach(0, 0, channel_id, _NTO_SIDE_CHANNEL, 0);
    if (connection_id == -1) {
        std::perror("ConnectAttach");
        ChannelDestroy(channel_id);
        return 1;
    }

    qnx_gpio::Client gpio;
    if (!gpio.is_open()) {
        std::perror("open /dev/gpio/msg");
        return 1;
    }

    if (!gpio.setup(kTrigger, qnx_gpio::Direction::output) ||
        !gpio.write(kTrigger, qnx_gpio::Level::low) ||
        !gpio.setup_with_pull(kEcho, qnx_gpio::Direction::input, qnx_gpio::Pull::off) ||
        !gpio.add_edge_event(kEcho, connection_id, qnx_gpio::Edge::both, kEchoEvent)) {
        std::perror("initialize ultrasonic GPIO");
        return 1;
    }

    timespec settle{0, 100'000'000L};
    (void)nanosleep(&settle, nullptr);

    if (!gpio.write(kTrigger, qnx_gpio::Level::high)) {
        std::perror("trigger high");
        return 1;
    }
    timespec pulse_width{0, 10'000L};
    (void)nanosleep(&pulse_width, nullptr);
    if (!gpio.write(kTrigger, qnx_gpio::Level::low)) {
        std::perror("trigger low");
        return 1;
    }

    timespec rising{};
    timespec falling{};
    if (!receive_edge(channel_id, rising) || !receive_edge(channel_id, falling)) {
        std::perror("echo edge timeout");
        return 1;
    }

    const double pulse_us = static_cast<double>(elapsed_nanoseconds(rising, falling)) / 1000.0;
    const double distance_cm = pulse_us * kSpeedOfSoundCmPerUs / 2.0;
    std::printf("Distance: %.2f cm\n", distance_cm);

    ConnectDetach(connection_id);
    ChannelDestroy(channel_id);
    return 0;
}

