#include "bachi/bachi_api.h"

#include <cstdio>
#include <cstring>
#include <new>
#include <unistd.h>

#if defined(__aarch64__) && defined(__linux__)
  #include <sys/auxv.h>
  #ifndef HWCAP_ASIMDDP
    #define HWCAP_ASIMDDP (1UL << 20)
  #endif
#endif

struct bachi_engine {
    uint32_t abi_version;
    uint32_t page_size_bytes;
    uint8_t has_sdot;
};

namespace {
uint32_t query_page_size() noexcept {
    long page = sysconf(_SC_PAGESIZE);
    return page <= 0 ? 4096U : static_cast<uint32_t>(page);
}

uint32_t query_online_cores() noexcept {
    long cores = sysconf(_SC_NPROCESSORS_ONLN);
    return cores <= 0 ? 1U : static_cast<uint32_t>(cores);
}

uint8_t query_sdot_support() noexcept {
#if defined(__aarch64__) && defined(__linux__)
    unsigned long hwcap = getauxval(AT_HWCAP);
    return (hwcap & HWCAP_ASIMDDP) ? 1U : 0U;
#else
    return 0U;
#endif
}
} // namespace

extern "C" {
int bachi_get_runtime_info(BachiRuntimeInfo* out_info) {
    if (out_info == nullptr) return BACHI_ERR_INVALID_ARG;

    std::memset(out_info, 0, sizeof(BachiRuntimeInfo));
    out_info->abi_version = BACHI_ABI_VERSION;
    out_info->page_size_bytes = query_page_size();
    out_info->cpu_cores_online = query_online_cores();

#if defined(__aarch64__) || defined(_M_ARM64)
    out_info->is_arm64 = 1U;
    out_info->has_neon = 1U;
#else
    out_info->is_arm64 = 0U;
    out_info->has_neon = 0U;
#endif
    out_info->has_sdot = query_sdot_support();
    std::snprintf(out_info->engine_version, sizeof(out_info->engine_version), "%s", "0.1.0-m1");
    return BACHI_OK;
}

bachi_engine_t* bachi_engine_create(void) {
    bachi_engine* instance = new (std::nothrow) bachi_engine{};
    if (instance == nullptr) return nullptr;
    instance->abi_version = BACHI_ABI_VERSION;
    instance->page_size_bytes = query_page_size();
    instance->has_sdot = query_sdot_support();
    return instance;
}

void bachi_engine_destroy(bachi_engine_t* engine) {
    delete engine;
}

int bachi_engine_ping(const bachi_engine_t* engine, char* out_buf, size_t out_cap) {
    if (engine == nullptr || out_buf == nullptr || out_cap == 0) return BACHI_ERR_INVALID_ARG;

    int written = std::snprintf(
        out_buf, out_cap,
        "Bachi Engine M1 ready (ABI v%u, page=%uB, sdot=%u, no model loaded)",
        engine->abi_version, engine->page_size_bytes,
        static_cast<unsigned int>(engine->has_sdot)
    );
    if (written < 0 || static_cast<size_t>(written) >= out_cap) return BACHI_ERR_BUFFER_TOO_SMALL;
    return BACHI_OK;
}
} // extern "C"
