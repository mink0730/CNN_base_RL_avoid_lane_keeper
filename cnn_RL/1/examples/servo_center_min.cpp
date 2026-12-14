#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <devctl.h>
#include <fcntl.h>
#include <hw/i2c.h>
#include <unistd.h>

namespace {

constexpr const char* kI2cDevice = "/dev/i2c1";
constexpr unsigned kRaspbotAddress = 0x16;
constexpr std::uint8_t kCenterAngle = 90;

bool set_servo(int fd, std::uint8_t servo_id, std::uint8_t angle) {
    struct Packet {
        i2c_send_t header;
        std::uint8_t data[3];
    } packet{};

    packet.header.slave.addr = kRaspbotAddress;
    packet.header.slave.fmt = I2C_ADDRFMT_7BIT;
    packet.header.len = sizeof(packet.data);
    packet.header.stop = 1;
    packet.data[0] = 0x03;
    packet.data[1] = servo_id;
    packet.data[2] = angle;

    return devctl(fd, DCMD_I2C_SEND, &packet,
                  sizeof(i2c_send_t) + sizeof(packet.data), nullptr) == EOK;
}

}  // namespace

int main() {
    const int fd = open(kI2cDevice, O_RDWR);
    if (fd < 0) {
        std::perror("open /dev/i2c1");
        return 1;
    }

    // S1/S2는 조향이 아니라 카메라 짐벌 서보다.
    if (!set_servo(fd, 1, kCenterAngle) || !set_servo(fd, 2, kCenterAngle)) {
        std::perror("set camera servos");
        close(fd);
        return 1;
    }

    close(fd);
    std::puts("Camera gimbal servos S1/S2 commanded to 90 degrees.");
    return 0;
}

