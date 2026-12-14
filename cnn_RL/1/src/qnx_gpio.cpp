#include "qnx_gpio.hpp"

#include <cerrno>
#include <cstddef>
#include <fcntl.h>
#include <sys/iomgr.h>
#include <sys/iomsg.h>
#include <sys/neutrino.h>
#include <unistd.h>

namespace {

constexpr unsigned kGpioCount = 28;
constexpr unsigned kRpiGpioIomgr = _IOMGR_PRIVATE_BASE + 35;

enum MessageSubtype : unsigned {
    kSetDirection = 0,
    kGetDirection,
    kWrite,
    kRead,
    kAddEvent,
    kPwmSetup,
    kPwmDuty,
    kSetPull,
};

struct GpioMessage {
    _io_msg header;
    unsigned gpio;
    unsigned value;
};

struct GpioEventMessage {
    _io_msg header;
    unsigned gpio;
    unsigned detect;
    sigevent event;
    unsigned match;
    unsigned reserved;
};

void initialize_header(_io_msg& header, unsigned subtype) {
    header.type = _IO_MSG;
    header.subtype = subtype;
    header.mgrid = kRpiGpioIomgr;
}

bool valid_gpio(unsigned gpio) {
    if (gpio < kGpioCount) {
        return true;
    }
    errno = EINVAL;
    return false;
}

}  // namespace

namespace qnx_gpio {

Client::Client() : fd_(open("/dev/gpio/msg", O_RDWR)) {}

Client::~Client() {
    if (fd_ >= 0) {
        close(fd_);
    }
}

bool Client::is_open() const {
    return fd_ >= 0;
}

bool Client::send(void* message, std::size_t size, bool receive_reply) {
    if (!is_open()) {
        errno = ENOTCONN;
        return false;
    }

    const int result = receive_reply
        ? MsgSend(fd_, message, size, message, size)
        : MsgSend(fd_, message, size, nullptr, 0);
    return result == 0;
}

bool Client::setup(unsigned gpio, Direction direction) {
    if (!valid_gpio(gpio)) {
        return false;
    }

    GpioMessage message{};
    initialize_header(message.header, kSetDirection);
    message.gpio = gpio;
    message.value = static_cast<unsigned>(direction);
    return send(&message, sizeof(message));
}

bool Client::setup_with_pull(unsigned gpio, Direction direction, Pull pull) {
    if (!setup(gpio, direction)) {
        return false;
    }

    GpioMessage message{};
    initialize_header(message.header, kSetPull);
    message.gpio = gpio;
    message.value = static_cast<unsigned>(pull);
    return send(&message, sizeof(message));
}

bool Client::write(unsigned gpio, Level level) {
    if (!valid_gpio(gpio)) {
        return false;
    }

    GpioMessage message{};
    initialize_header(message.header, kWrite);
    message.gpio = gpio;
    message.value = static_cast<unsigned>(level);
    return send(&message, sizeof(message));
}

bool Client::add_edge_event(unsigned gpio, int connection_id, Edge edge, int event_id, int pulse_priority) {
    if (!valid_gpio(gpio)) {
        return false;
    }

    GpioEventMessage message{};
    initialize_header(message.header, kAddEvent);
    message.gpio = gpio;
    message.detect = static_cast<unsigned>(edge);
    SIGEV_PULSE_INIT(&message.event, connection_id, pulse_priority, _PULSE_CODE_MINAVAIL, event_id);

    if (MsgRegisterEvent(&message.event, fd_) != 0) {
        return false;
    }
    return send(&message, sizeof(message));
}

}  // namespace qnx_gpio

