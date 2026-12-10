#ifndef BACHI_API_H
#define BACHI_API_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
  #if defined(BACHI_EXPORTS)
    #define BACHI_API __declspec(dllexport)
  #else
    #define BACHI_API __declspec(dllimport)
  #endif
#elif defined(__GNUC__) || defined(__clang__)
  #define BACHI_API __attribute__((visibility("default")))
#else
  #define BACHI_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define BACHI_ABI_VERSION 1

typedef enum BachiStatus {
    BACHI_OK = 0,
    BACHI_ERR_INVALID_ARG = -1,
    BACHI_ERR_BUFFER_TOO_SMALL = -2,
    BACHI_ERR_OUT_OF_MEMORY = -3
} BachiStatus;

typedef struct BachiRuntimeInfo {
    uint32_t abi_version;
    uint32_t page_size_bytes;
    uint32_t cpu_cores_online;
    uint8_t is_arm64;
    uint8_t has_neon;
    uint8_t has_sdot;
    uint8_t reserved;
    char engine_version[32];
} BachiRuntimeInfo;

typedef struct bachi_engine bachi_engine_t;

BACHI_API int bachi_get_runtime_info(BachiRuntimeInfo* out_info);
BACHI_API bachi_engine_t* bachi_engine_create(void);
BACHI_API void bachi_engine_destroy(bachi_engine_t* engine);
BACHI_API int bachi_engine_ping(const bachi_engine_t* engine, char* out_buf, size_t out_cap);

#ifdef __cplusplus
}
#endif

#endif // BACHI_API_H
