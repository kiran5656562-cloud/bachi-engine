#include "bachi/tokenizer.hpp"

#include <cstdio>
#include <string>
#include <vector>

using bachi::tokenizer::decode_bytes;
using bachi::tokenizer::encode_bytes;
using bachi::tokenizer::is_valid_utf8;

int main() {
    std::string all_bytes;
    for (unsigned int value = 0; value < 256U; ++value) {
        all_bytes.push_back(static_cast<char>(static_cast<unsigned char>(value)));
    }
    const auto encoded = encode_bytes(all_bytes);
    if (encoded.size() != 256U) {
        std::fprintf(stderr, "FAIL: byte encoder returned wrong token count\n");
        return 1;
    }
    for (unsigned int value = 0; value < 256U; ++value) {
        if (encoded[value] != value) {
            std::fprintf(stderr, "FAIL: byte token mapping is not identity\n");
            return 1;
        }
    }

    std::string decoded = "must be replaced";
    if (!decode_bytes(encoded, decoded) || decoded != all_bytes) {
        std::fprintf(stderr, "FAIL: all-byte round trip failed\n");
        return 1;
    }

    const std::vector<std::string> samples = {
        "", "Hello Bachi AI!", "नमस्ते दुनिया", "বাংলা ভাষা",
        "Mixed हिन्दी English বাংলা", "🙂🚀", "e\xCC\x81"
    };
    for (const auto& sample : samples) {
        if (!is_valid_utf8(sample)) {
            std::fprintf(stderr, "FAIL: valid UTF-8 sample rejected\n");
            return 1;
        }
        std::string round_trip;
        if (!decode_bytes(encode_bytes(sample), round_trip) || round_trip != sample) {
            std::fprintf(stderr, "FAIL: multilingual byte round trip failed\n");
            return 1;
        }
    }

    if (is_valid_utf8(std::string("\xC0\xAF", 2)) ||
        is_valid_utf8(std::string("\xED\xA0\x80", 3)) ||
        is_valid_utf8(std::string("\xF4\x90\x80\x80", 4))) {
        std::fprintf(stderr, "FAIL: malformed UTF-8 accepted\n");
        return 1;
    }

    std::string unchanged = "sentinel";
    if (decode_bytes({0U, 256U}, unchanged) || unchanged != "sentinel") {
        std::fprintf(stderr, "FAIL: invalid token was not rejected safely\n");
        return 1;
    }

    std::printf("ALL BACHI TOKENIZER M3.1 TESTS PASSED.\n");
    return 0;
}
