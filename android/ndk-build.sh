#!/usr/bin/env bash
set -euo pipefail

NDK_DIR="${BACHI_NDK_DIR:-}"
if [[ -z "${NDK_DIR}" ]]; then
    if [[ -n "${ANDROID_HOME:-}" && -d "${ANDROID_HOME}/ndk" ]]; then
        NDK_DIR="$(ls -1d "${ANDROID_HOME}"/ndk/30.* "${ANDROID_HOME}"/ndk/29.* 2>/dev/null | sort -V | tail -n 1 || true)"
    fi
fi

if [[ -z "${NDK_DIR}" || ! -f "${NDK_DIR}/build/cmake/android.toolchain.cmake" ]]; then
    echo "ERROR: Could not find Android NDK r29+ with android.toolchain.cmake."
    echo "Set BACHI_NDK_DIR or install ndk;30.0.16248370 via sdkmanager."
    exit 1
fi

echo "Using Android NDK: ${NDK_DIR}"
BUILD_DIR="${1:-build-android}"

cmake -S . -B "${BUILD_DIR}" \
    -DCMAKE_TOOLCHAIN_FILE="${NDK_DIR}/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI=arm64-v8a \
    -DANDROID_PLATFORM=android-26 \
    -DANDROID_STL=c++_static \
    -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON \
    -DCMAKE_BUILD_TYPE=Release \
    -DBACHI_BUILD_CLI=ON \
    -DBACHI_BUILD_TESTS=OFF

cmake --build "${BUILD_DIR}" -j"$(nproc)"
echo "Android ARM64 build complete in ${BUILD_DIR}/"
