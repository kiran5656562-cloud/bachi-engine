#include "bachi/bachi_api.h"

#include <cstdio>
#include <cstring>

namespace {
bool is_power_of_two(uint32_t value) {
    return value != 0 && (value & (value - 1U)) == 0;
}
} // namespace

int main() {
    if (bachi_get_runtime_info(nullptr) != BACHI_ERR_INVALID_ARG) {
        std::fprintf(stderr, "FAIL: expected BACHI_ERR_INVALID_ARG for null info\n");
        return 1;
    }

    BachiRuntimeInfo info{};
    if (bachi_get_runtime_info(&info) != BACHI_OK) {
        std::fprintf(stderr, "FAIL: bachi_get_runtime_info failed\n");
        return 1;
    }
    if (info.abi_version != BACHI_ABI_VERSION) {
        std::fprintf(stderr, "FAIL: unexpected ABI version %u\n", info.abi_version);
        return 1;
    }
    if (info.page_size_bytes < 4096U || !is_power_of_two(info.page_size_bytes)) {
        std::fprintf(stderr, "FAIL: invalid page size %u\n", info.page_size_bytes);
        return 1;
    }
    if (info.cpu_cores_online < 1U) {
        std::fprintf(stderr, "FAIL: invalid CPU core count %u\n", info.cpu_cores_online);
        return 1;
    }
    if (std::strcmp(info.engine_version, "0.1.0-m1") != 0) {
        std::fprintf(stderr, "FAIL: unexpected engine version %s\n", info.engine_version);
        return 1;
    }

    bachi_engine_t* engine = bachi_engine_create();
    if (engine == nullptr) {
        std::fprintf(stderr, "FAIL: bachi_engine_create returned null\n");
        return 1;
    }

    char tiny_buf[4]{};
    if (bachi_engine_ping(engine, tiny_buf, sizeof(tiny_buf)) != BACHI_ERR_BUFFER_TOO_SMALL) {
        std::fprintf(stderr, "FAIL: expected BACHI_ERR_BUFFER_TOO_SMALL\n");
        bachi_engine_destroy(engine);
        return 1;
    }

    char msg[256]{};
    if (bachi_engine_ping(engine, msg, sizeof(msg)) != BACHI_OK) {
        std::fprintf(stderr, "FAIL: bachi_engine_ping failed\n");
        bachi_engine_destroy(engine);
        return 1;
    }
    if (std::strstr(msg, "Bachi Engine M1 ready") == nullptr) {
        std::fprintf(stderr, "FAIL: unexpected ping text: %s\n", msg);
        bachi_engine_destroy(engine);
        return 1;
    }

    bachi_engine_destroy(engine);
    bachi_engine_destroy(nullptr);
    std::printf("ALL BACHI ENGINE M1 TESTS PASSED.\n");
    return 0;
}
