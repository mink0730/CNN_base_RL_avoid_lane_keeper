// Which viewfinder resolutions does the camera service deliver, and at what frame rate?
//
// For each requested size: set the viewfinder width/height, start the viewfinder, measure
// the delivered NV12 size and frame interval over ~2 s, save one frame as BMP, stop.
// Whether a smaller size keeps the FULL field of view (ISP downscale) or is a crop is decided
// afterwards on the PC by comparing the BMPs (raspbot_sim_v0/compare_camera_fov.py): keep the
// car still while this runs.
//
//   ./camera_resolution_probe [unit] [WxH ...]     default: 3 2304x1296 1152x648 960x540
#include "nv12_bitmap.hpp"

#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <camera/camera_api.h>
#include <time.h>

namespace {

struct Probe {
    std::atomic<int> frames{0};
    std::atomic<unsigned> width{0}, height{0};
    std::atomic<bool> saved{false};
    timespec first{}, last{};
    std::string path;
};

double seconds(const timespec& a, const timespec& b) {
    return (b.tv_sec - a.tv_sec) + (b.tv_nsec - a.tv_nsec) * 1e-9;
}

void frame_callback(camera_handle_t, camera_buffer_t* buffer, void* context) {
    auto* probe = static_cast<Probe*>(context);
    if (buffer == nullptr || buffer->frametype != CAMERA_FRAMETYPE_NV12) return;
    timespec now{};
    clock_gettime(CLOCK_MONOTONIC, &now);
    const int n = probe->frames.fetch_add(1);
    if (n == 0) {
        probe->first = now;
        probe->width = buffer->framedesc.nv12.width;
        probe->height = buffer->framedesc.nv12.height;
    }
    probe->last = now;
    if (n == 10 && !probe->saved.load()) probe->saved = save_nv12_bitmap(*buffer, probe->path.c_str());
}

void list_supported(camera_handle_t handle) {
    uint32_t count = 0;
    if (camera_get_supported_vf_resolutions(handle, 0, &count, nullptr) == CAMERA_EOK && count > 0) {
        std::vector<camera_res_t> res(count);
        if (camera_get_supported_vf_resolutions(handle, count, &count, res.data()) == CAMERA_EOK) {
            std::printf("Supported viewfinder resolutions (%u):", count);
            for (uint32_t i = 0; i < count; ++i) std::printf(" %ux%u", res[i].width, res[i].height);
            std::putchar('\n');
        }
    } else {
        std::puts("Supported viewfinder resolutions: not reported by the camera service");
    }
    count = 0;
    if (camera_get_supported_vf_frame_types(handle, 0, &count, nullptr) == CAMERA_EOK && count > 0) {
        std::vector<camera_frametype_t> types(count);
        if (camera_get_supported_vf_frame_types(handle, count, &count, types.data()) == CAMERA_EOK) {
            std::printf("Supported viewfinder frame types:");
            for (uint32_t i = 0; i < count; ++i) std::printf(" %d", static_cast<int>(types[i]));
            std::printf("   (NV12 = %d)\n", static_cast<int>(CAMERA_FRAMETYPE_NV12));
        }
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    long unit = 3;
    std::vector<std::pair<int, int>> sizes;
    for (int i = 1; i < argc; ++i) {
        int w = 0, h = 0;
        if (std::sscanf(argv[i], "%dx%d", &w, &h) == 2 && w > 0 && h > 0) sizes.emplace_back(w, h);
        else if (i == 1) unit = std::strtol(argv[i], nullptr, 10);
        else { std::fprintf(stderr, "Usage: %s [unit] [WxH ...]\n", argv[0]); return 1; }
    }
    if (sizes.empty()) sizes = {{2304, 1296}, {1152, 648}, {960, 540}};

    camera_handle_t handle = CAMERA_HANDLE_INVALID;
    // Read-write access is required to change viewfinder properties (the other examples use RO).
    camera_error_t error = camera_open(static_cast<camera_unit_t>(unit), CAMERA_MODE_RW, &handle);
    if (error != CAMERA_EOK) {
        std::fprintf(stderr, "camera_open(unit %ld, RW) failed: %d (another process using the camera?)\n",
                     unit, static_cast<int>(error));
        return 1;
    }
    int width = 0, height = 0;
    camera_frametype_t format = CAMERA_FRAMETYPE_UNSPECIFIED;
    if (camera_get_vf_property(handle, CAMERA_IMGPROP_WIDTH, &width, CAMERA_IMGPROP_HEIGHT, &height,
                               CAMERA_IMGPROP_FORMAT, &format) == CAMERA_EOK)
        std::printf("Current viewfinder: %dx%d, format=%d\n", width, height, static_cast<int>(format));
    list_supported(handle);

    for (const auto& [w, h] : sizes) {
        std::printf("\n== request %dx%d ==\n", w, h);
        error = camera_set_vf_property(handle, CAMERA_IMGPROP_WIDTH, w, CAMERA_IMGPROP_HEIGHT, h);
        if (error != CAMERA_EOK) {
            std::printf("camera_set_vf_property rejected: %d (%s)\n", static_cast<int>(error), std::strerror(error));
            continue;
        }
        Probe probe;
        probe.path = "/tmp/probe_" + std::to_string(w) + "x" + std::to_string(h) + ".bmp";
        error = camera_start_viewfinder(handle, frame_callback, nullptr, &probe);
        if (error != CAMERA_EOK) {
            std::printf("camera_start_viewfinder failed: %d\n", static_cast<int>(error));
            continue;
        }
        for (int i = 0; i < 25; ++i) { timespec d{0, 100'000'000L}; nanosleep(&d, nullptr); }   // ~2.5 s
        camera_stop_viewfinder(handle);
        const int n = probe.frames.load();
        if (n < 2) { std::printf("no frames received\n"); continue; }
        std::printf("delivered NV12 %ux%u, %d frames, %.1f FPS%s, saved %s\n", probe.width.load(),
                    probe.height.load(), n, (n - 1) / seconds(probe.first, probe.last),
                    (probe.width != unsigned(w) || probe.height != unsigned(h)) ? "  (size differs from request!)" : "",
                    probe.saved ? probe.path.c_str() : "(not saved)");
    }
    camera_close(handle);
    return 0;
}
