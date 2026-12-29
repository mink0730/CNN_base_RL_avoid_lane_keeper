#include "nv12_bitmap.hpp"

#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <camera/camera_api.h>
#include <time.h>

namespace {

constexpr const char* kPhotoPath = "/tmp/imx708_capture.bmp";
std::atomic<bool> frame_claimed{false};
std::atomic<bool> frame_received{false};
bool photo_saved = false;

void frame_callback(camera_handle_t, camera_buffer_t* buffer, void*) {
    if (buffer == nullptr || frame_claimed.exchange(true)) {
        return;
    }

    std::printf("Frame received: type=%d", static_cast<int>(buffer->frametype));
    if (buffer->frametype == CAMERA_FRAMETYPE_NV12) {
        const camera_frame_nv12_t& frame = buffer->framedesc.nv12;
        std::printf(", NV12 %ux%u, Y stride=%u, UV stride=%lld",
                    frame.width, frame.height, frame.stride,
                    static_cast<long long>(frame.uv_stride));
        photo_saved = save_nv12_bitmap(*buffer, kPhotoPath);
    }
    std::putchar('\n');
    frame_received.store(true);
}

void print_supported_cameras() {
    uint32_t count = 0;
    if (camera_get_supported_cameras(0, &count, nullptr) != CAMERA_EOK || count == 0) {
        std::puts("No supported camera units reported.");
        return;
    }

    camera_unit_t* units = new camera_unit_t[count];
    if (camera_get_supported_cameras(count, &count, units) == CAMERA_EOK) {
        std::printf("Supported camera units:");
        for (uint32_t i = 0; i < count; ++i) {
            std::printf(" %d", static_cast<int>(units[i]));
        }
        std::putchar('\n');
    }
    delete[] units;
}

}  // namespace

int main(int argc, char* argv[]) {
    long unit_number = 3;  // Pi 5 Camera Module 3 on camera connector 1
    if (argc == 2) {
        char* end = nullptr;
        errno = 0;
        unit_number = std::strtol(argv[1], &end, 10);
        if (errno != 0 || end == argv[1] || *end != '\0' ||
            unit_number <= CAMERA_UNIT_NONE || unit_number >= CAMERA_UNIT_NUM_UNITS) {
            std::fprintf(stderr, "Usage: %s [camera_unit]\n", argv[0]);
            return 1;
        }
    } else if (argc != 1) {
        std::fprintf(stderr, "Usage: %s [camera_unit]\n", argv[0]);
        return 1;
    }

    print_supported_cameras();

    camera_handle_t handle = CAMERA_HANDLE_INVALID;
    const camera_unit_t unit = static_cast<camera_unit_t>(unit_number);
    camera_error_t error = camera_open(unit, CAMERA_MODE_RO, &handle);
    if (error != CAMERA_EOK || handle == CAMERA_HANDLE_INVALID) {
        std::fprintf(stderr, "camera_open(unit %ld) failed: %d\n",
                     unit_number, static_cast<int>(error));
        return 1;
    }

    int width = 0;
    int height = 0;
    camera_frametype_t format = CAMERA_FRAMETYPE_UNSPECIFIED;
    error = camera_get_vf_property(handle,
                                   CAMERA_IMGPROP_WIDTH, &width,
                                   CAMERA_IMGPROP_HEIGHT, &height,
                                   CAMERA_IMGPROP_FORMAT, &format);
    if (error == CAMERA_EOK) {
        std::printf("Viewfinder configuration: %dx%d, format=%d\n",
                    width, height, static_cast<int>(format));
    }

    error = camera_start_viewfinder(handle, frame_callback, nullptr, nullptr);
    if (error != CAMERA_EOK) {
        std::fprintf(stderr, "camera_start_viewfinder failed: %d\n",
                     static_cast<int>(error));
        (void)camera_close(handle);
        return 1;
    }

    for (int i = 0; i < 50 && !frame_received.load(); ++i) {
        timespec delay{0, 100'000'000L};
        (void)nanosleep(&delay, nullptr);
    }

    const camera_error_t stop_error = camera_stop_viewfinder(handle);
    const camera_error_t close_error = camera_close(handle);

    if (!frame_received.load()) {
        std::fprintf(stderr, "Timed out waiting 5 s for an IMX708 frame.\n");
        return 1;
    }
    if (stop_error != CAMERA_EOK || close_error != CAMERA_EOK) {
        std::fprintf(stderr, "camera shutdown failed: stop=%d close=%d\n",
                     static_cast<int>(stop_error), static_cast<int>(close_error));
        return 1;
    }

    if (!photo_saved) {
        std::fprintf(stderr, "Could not save NV12 frame to %s\n", kPhotoPath);
        return 1;
    }
    std::printf("Photo saved: %s\n", kPhotoPath);
    return 0;
}