#include "qnx_gpio.hpp"

#include <cstdio>
#include <time.h>

namespace {

constexpr unsigned kBlueLed = 20;  // physical pin 38
constexpr unsigned kRedLed = 21;   // physical pin 40

void one_second() {
    timespec duration{1, 0};
    (void)nanosleep(&duration, nullptr);
}

}  // namespace

int main() {
    qnx_gpio::Client gpio;
    if (!gpio.is_open()) {
        std::perror("open /dev/gpio/msg");
        return 1;
    }

    if (!gpio.setup(kBlueLed, qnx_gpio::Direction::output) ||
        !gpio.setup(kRedLed, qnx_gpio::Direction::output) ||
        !gpio.write(kBlueLed, qnx_gpio::Level::low) ||
        !gpio.write(kRedLed, qnx_gpio::Level::low)) {
        std::perror("initialize LEDs");
        return 1;
    }

    std::puts("Red LED on for 1 s");
    if (!gpio.write(kRedLed, qnx_gpio::Level::high)) {
        std::perror("red LED on");
        return 1;
    }
    one_second();
    (void)gpio.write(kRedLed, qnx_gpio::Level::low);

    std::puts("Blue LED on for 1 s");
    if (!gpio.write(kBlueLed, qnx_gpio::Level::high)) {
        std::perror("blue LED on");
        return 1;
    }
    one_second();
    (void)gpio.write(kBlueLed, qnx_gpio::Level::low);

    return 0;
}

