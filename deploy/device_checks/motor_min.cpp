#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <devctl.h>
#include <fcntl.h>
#include <hw/i2c.h>
#include <time.h>
#include <unistd.h>

namespace {

constexpr const char* kI2cDevice = "/dev/i2c1";
constexpr unsigned kRaspbotAddress = 0x16;

// Match the reverse command that worked in ir_motor.
constexpr std::uint8_t kLeftDirection = 0;
constexpr std::uint8_t kRightDirection = 0;

constexpr std::uint8_t kTestPwm = 150;
constexpr long kRunNanoseconds = 300'000'000L;

bool i2c_send(int fd, const std::uint8_t* bytes, std::size_t count) {
    struct Packet {
        i2c_send_t header;
        std::uint8_t data[5];
    } packet{};

    if (count > sizeof(packet.data)) {
        errno = EINVAL;
        return false;
    }

    packet.header.slave.addr = kRaspbotAddress;
    packet.header.slave.fmt = I2C_ADDRFMT_7BIT;
    packet.header.len = static_cast<unsigned>(count);
    packet.header.stop = 1;
    std::memcpy(packet.data, bytes, count);

    const int status = devctl(fd, DCMD_I2C_SEND, &packet,
                              sizeof(i2c_send_t) + count, nullptr);
    if (status != EOK) {
        errno = status;
        return false;
    }
    return true;
}

bool stop_motors(int fd) {
    const std::uint8_t command[] = {0x02, 0x00};
    return i2c_send(fd, command, sizeof(command));
}

class StopOnExit {
public:
    explicit StopOnExit(int fd) : fd_(fd) {}
    ~StopOnExit() {
        (void)stop_motors(fd_);
        (void)close(fd_);
    }

private:
    int fd_;
};

}  // namespace

int main() {
    const int fd = open(kI2cDevice, O_RDWR);
    if (fd < 0) {
        std::perror("open /dev/i2c1");
        return 1;
    }

    StopOnExit safety_stop(fd);
    if (!stop_motors(fd)) {
        std::perror("initial motor stop");
        return 1;
    }

    const std::uint8_t drive[] = {
        0x01, kLeftDirection, kTestPwm, kRightDirection, kTestPwm
    };

    std::puts("motor_min: 1 s after initial stop, then reverse at PWM 150 for 0.3 s.");
    std::puts("Keep wheels off the floor.");
    std::fflush(stdout);
    const timespec stop_delay{1, 0};
    if (nanosleep(&stop_delay, nullptr) == -1) {
        std::perror("initial stop delay");
        return 1;
    }
    if (!i2c_send(fd, drive, sizeof(drive))) {
        std::perror("motor drive command");
        return 1;
    }

    timespec duration{0, kRunNanoseconds};
    (void)nanosleep(&duration, nullptr);

    if (!stop_motors(fd)) {
        std::perror("motor stop command");
        return 1;
    }

    std::puts("Motor test complete; stop command sent.");
    return 0;
}

