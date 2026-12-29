#pragma once

#include <algorithm>
#include <camera/camera_api.h>
#include <cstdint>
#include <cstdio>
#include <vector>

inline bool save_nv12_bitmap(const camera_buffer_t& buffer, const char* path) {
    const auto& frame = buffer.framedesc.nv12;
    const unsigned width = frame.width;
    const unsigned height = frame.height;
    if (!buffer.framebuf || width == 0 || height == 0 ||
        width % 2 || height % 2 || frame.stride < width ||
        frame.uv_stride < width || frame.uv_offset < 0 ||
        width > 16384 || height > 16384) {
        return false;
    }

    const unsigned row_size = (width * 3 + 3) & ~3u;
    std::vector<unsigned char> row(row_size);
    unsigned char header[54]{'B', 'M'};
    const auto put_u32 = [&header](unsigned offset, std::uint32_t value) {
        for (unsigned byte = 0; byte < 4; ++byte) {
            header[offset + byte] = static_cast<unsigned char>(value >> (8 * byte));
        }
    };
    put_u32(2, sizeof(header) + row_size * height);
    put_u32(10, sizeof(header));
    put_u32(14, 40);
    put_u32(18, width);
    put_u32(22, height);
    header[26] = 1;
    header[28] = 24;
    put_u32(34, row_size * height);

    std::FILE* image = std::fopen(path, "wb");
    if (!image) {
        return false;
    }
    const auto channel = [](int value) {
        return static_cast<unsigned char>(std::clamp((value + 128) / 256, 0, 255));
    };
    bool ok = std::fwrite(header, 1, sizeof(header), image) == sizeof(header);
    for (unsigned y = height; ok && y > 0; --y) {
        const auto* luminance = buffer.framebuf + (y - 1) * frame.stride;
        const auto* chroma = buffer.framebuf + frame.uv_offset + ((y - 1) / 2) * frame.uv_stride;
        for (unsigned x = 0; x < width; ++x) {
            const int luma = 298 * std::max(0, static_cast<int>(luminance[x]) - 16);
            const int u = chroma[x & ~1u] - 128;
            const int v = chroma[(x & ~1u) + 1] - 128;
            row[3 * x] = channel(luma + 516 * u);
            row[3 * x + 1] = channel(luma - 100 * u - 208 * v);
            row[3 * x + 2] = channel(luma + 409 * v);
        }
        ok = std::fwrite(row.data(), 1, row.size(), image) == row.size();
    }
    const bool closed = std::fclose(image) == 0;
    if (!ok || !closed) {
        std::remove(path);
    }
    return ok && closed;
}
