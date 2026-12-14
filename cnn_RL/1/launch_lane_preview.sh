#!/bin/sh

set -eu

if [ "$#" -gt 2 ] || [ "${1-}" = "--help" ]; then
    printf 'Usage: sh %s [camera_unit] [output.jpg]\n' "$0"
    if [ "$#" -gt 2 ]; then
        exit 2
    fi
    exit 0
fi

script_dir=$(CDPATH= cd -P "$(dirname "$0")" && pwd)
binary="$script_dir/lane_preview"
if [ ! -x "$binary" ]; then
    binary="$script_dir/build/aarch64le/lane_preview"
fi
if [ ! -x "$binary" ]; then
    printf '%s\n' 'lane_preview is missing or not executable.' >&2
    printf '%s\n' 'Build with make lane_preview using the QNX SDK, then copy the binary next to this script and run chmod +x lane_preview.' >&2
    exit 1
fi

camera_unit=${1:-3}
output=${2:-"$script_dir/lane_preview.jpg"}
exec "$binary" "$camera_unit" "$output"
