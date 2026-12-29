#include <camera/camera_api.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

volatile std::sig_atomic_t interrupted = 0;

void interrupt(int) {
    interrupted = 1;
}

struct Frame {
    cv::Mat y;
    cv::Mat uv;
};

struct Preview {
    std::mutex mutex;
    std::condition_variable ready;
    Frame latest;
    bool stopping = false;
    bool failed = false;
};

void frame_callback(camera_handle_t, camera_buffer_t* buffer, void* context) {
    if (!buffer || !buffer->framebuf || buffer->frametype != CAMERA_FRAMETYPE_NV12) {
        return;
    }
    const auto& desc = buffer->framedesc.nv12;
    if (!desc.width || !desc.height || desc.width % 2 || desc.height % 2 ||
        desc.width > std::numeric_limits<int>::max() ||
        desc.height > std::numeric_limits<int>::max() ||
        desc.stride < desc.width || desc.uv_stride < desc.width ||
        desc.uv_offset <= 0) {
        return;
    }

    auto& preview = *static_cast<Preview*>(context);
    try {
        const int width = static_cast<int>(desc.width);
        const int height = static_cast<int>(desc.height);
        Frame frame{
            cv::Mat(height, width, CV_8UC1, buffer->framebuf, desc.stride).clone(),
            cv::Mat(height / 2, width / 2, CV_8UC2,
                    buffer->framebuf + desc.uv_offset, desc.uv_stride).clone()
        };
        {
            std::lock_guard<std::mutex> lock(preview.mutex);
            preview.latest = std::move(frame);
        }
        preview.ready.notify_one();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Frame copy failed: %s\n", error.what());
        std::lock_guard<std::mutex> lock(preview.mutex);
        preview.failed = true;
    }
}

cv::Mat detect_lines(const cv::Mat& original) {
    cv::Mat mask = cv::Mat::zeros(original.size(), CV_8UC1);
    const int top = original.rows / 2;
    cv::Mat hsv;
    cv::cvtColor(original.rowRange(top, original.rows), hsv, cv::COLOR_BGR2HSV);

    cv::Mat white, yellow, candidates;
    cv::inRange(hsv, cv::Scalar(0, 0, 175), cv::Scalar(179, 65, 255), white);
    cv::inRange(hsv, cv::Scalar(15, 85, 120), cv::Scalar(40, 255, 255), yellow);
    cv::bitwise_or(white, yellow, candidates);
    const auto kernel = cv::getStructuringElement(cv::MORPH_RECT, {3, 3});
    cv::morphologyEx(candidates, candidates, cv::MORPH_OPEN, kernel);
    cv::morphologyEx(candidates, candidates, cv::MORPH_CLOSE, kernel);

    cv::Mat labels, stats, centroids;
    const int count = cv::connectedComponentsWithStats(candidates, labels, stats, centroids);
    std::vector<unsigned char> keep(count, 0);
    for (int index = 1; index < count; ++index) {
        const int* component = stats.ptr<int>(index);
        const int height = component[cv::CC_STAT_HEIGHT];
        const int width = component[cv::CC_STAT_WIDTH];
        if (component[cv::CC_STAT_AREA] >= 20 && height >= 8 && height >= width / 3) {
            keep[index] = 255;
        }
    }
    for (int row = 0; row < labels.rows; ++row) {
        const int* label = labels.ptr<int>(row);
        auto* pixels = mask.ptr<unsigned char>(top + row);
        for (int col = 0; col < labels.cols; ++col) {
            pixels[col] = keep[label[col]];
        }
    }
    return mask;
}

void run_preview(Preview& preview, const char* output) {
    using namespace std::chrono_literals;
    try {
        for (;;) {
            Frame frame;
            {
                std::unique_lock<std::mutex> lock(preview.mutex);
                if (!preview.ready.wait_for(lock, 5s, [&] {
                    return preview.stopping || !preview.latest.y.empty();
                })) {
                    std::fprintf(stderr, "No NV12 camera frame received for 5 seconds.\n");
                    preview.failed = true;
                    return;
                }
                if (preview.stopping) {
                    return;
                }
                frame = std::move(preview.latest);
            }

            cv::Mat original, mask_bgr, tint, overlay, comparison;
            cv::cvtColorTwoPlane(frame.y, frame.uv, original, cv::COLOR_YUV2BGR_NV12);
            const cv::Mat mask = detect_lines(original);
            cv::Mat green(original.size(), original.type(), cv::Scalar(0, 255, 0));
            cv::addWeighted(original, 0.55, green, 0.45, 0, tint);
            overlay = original.clone();
            tint.copyTo(overlay, mask);
            cv::cvtColor(mask, mask_bgr, cv::COLOR_GRAY2BGR);
            const cv::Mat panels[]{original, mask_bgr, overlay};
            cv::hconcat(panels, 3, comparison);

            const std::string pending = std::string(output) + ".tmp.jpg";
            if (!cv::imwrite(pending, comparison) || std::rename(pending.c_str(), output) != 0) {
                std::remove(pending.c_str());
                std::fprintf(stderr, "Could not write %s\n", output);
                break;
            }
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Preview failed: %s\n", error.what());
    }
    std::lock_guard<std::mutex> lock(preview.mutex);
    preview.failed = true;
}

}  // namespace

int main(int argc, char* argv[]) {
    using namespace std::chrono_literals;
    char* end = nullptr;
    errno = 0;
    const long unit = argc > 1 ? std::strtol(argv[1], &end, 10) : 3;
    if (argc > 3 || (end && (end == argv[1] || *end != '\0')) || errno ||
        unit <= CAMERA_UNIT_NONE || unit >= CAMERA_UNIT_NUM_UNITS) {
        std::fprintf(stderr, "Usage: %s [camera_unit] [output.jpg]\n", argv[0]);
        return 1;
    }

    std::signal(SIGINT, interrupt);
    std::signal(SIGTERM, interrupt);
    camera_handle_t handle = CAMERA_HANDLE_INVALID;
    auto error = camera_open(static_cast<camera_unit_t>(unit), CAMERA_MODE_RO, &handle);
    if (error != CAMERA_EOK || handle == CAMERA_HANDLE_INVALID) {
        std::fprintf(stderr, "camera_open failed: %d\n", static_cast<int>(error));
        return 1;
    }
    Preview preview;
    error = camera_start_viewfinder(handle, frame_callback, nullptr, &preview);
    if (error != CAMERA_EOK) {
        std::fprintf(stderr, "camera_start_viewfinder failed: %d\n", static_cast<int>(error));
        camera_close(handle);
        return 1;
    }

    const char* output = argc == 3 ? argv[2] : "lane_preview.jpg";
    std::printf("Updating %s (original | mask | overlay). Press Ctrl+C to stop.\n", output);
    std::thread worker(run_preview, std::ref(preview), output);
    while (!interrupted) {
        {
            std::lock_guard<std::mutex> lock(preview.mutex);
            if (preview.failed) {
                break;
            }
        }
        std::this_thread::sleep_for(100ms);
    }
    {
        std::lock_guard<std::mutex> lock(preview.mutex);
        preview.stopping = true;
    }
    preview.ready.notify_one();
    worker.join();
    const auto stop_error = camera_stop_viewfinder(handle);
    const auto close_error = camera_close(handle);
    if (stop_error != CAMERA_EOK || close_error != CAMERA_EOK) {
        std::fprintf(stderr, "Camera shutdown failed: stop=%d close=%d\n",
                     static_cast<int>(stop_error), static_cast<int>(close_error));
        return 1;
    }
    std::lock_guard<std::mutex> lock(preview.mutex);
    return preview.failed ? 1 : 0;
}
