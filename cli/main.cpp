#include "bachi/bachi_api.h"

#include <cstdio>

int main() {
    BachiRuntimeInfo info{};
    int info_status = bachi_get_runtime_info(&info);
    if (info_status != BACHI_OK) {
        std::fprintf(stderr, "bachi_get_runtime_info failed: %d\n", info_status);
        return 1;
    }

    std::printf("=== Bachi Engine CLI (Milestone M1) ===\n");
    std::printf("Engine Version : %s\n", info.engine_version);
    std::printf("ABI Version    : %u\n", info.abi_version);
    std::printf("Architecture   : %s\n", info.is_arm64 ? "ARM64 (aarch64)" : "Non-ARM64 Host");
    std::printf("OS Page Size   : %u bytes\n", info.page_size_bytes);
    std::printf("CPU Cores      : %u online\n", info.cpu_cores_online);
    std::printf("NEON           : %s\n", info.has_neon ? "yes" : "no");
    std::printf("ARMv8.2 SDOT   : %s\n", info.has_sdot ? "yes" : "no");

    bachi_engine_t* engine = bachi_engine_create();
    if (engine == nullptr) {
        std::fprintf(stderr, "Failed to create Bachi Engine instance.\n");
        return 1;
    }

    char status_msg[256]{};
    int ping_status = bachi_engine_ping(engine, status_msg, sizeof(status_msg));
    if (ping_status != BACHI_OK) {
        std::fprintf(stderr, "bachi_engine_ping failed: %d\n", ping_status);
        bachi_engine_destroy(engine);
        return 1;
    }

    std::printf("Engine Status  : %s\n", status_msg);
    bachi_engine_destroy(engine);
    return 0;
}
