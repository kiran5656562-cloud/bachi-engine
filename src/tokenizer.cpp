#include "bachi/tokenizer.hpp"

namespace bachi::tokenizer {

std::vector<TokenId> encode_bytes(std::string_view input) {
    std::vector<TokenId> result;
    result.reserve(input.size());
    for (unsigned char byte : input) {
        result.push_back(static_cast<TokenId>(byte));
    }
    return result;
}

bool decode_bytes(const std::vector<TokenId>& tokens, std::string& output) {
    std::string decoded;
    decoded.reserve(tokens.size());
    for (TokenId token : tokens) {
        if (token >= kByteTokenCount) {
            return false;
        }
        decoded.push_back(static_cast<char>(static_cast<unsigned char>(token)));
    }
    output.swap(decoded);
    return true;
}

bool is_valid_utf8(std::string_view input) noexcept {
    const auto* bytes = reinterpret_cast<const unsigned char*>(input.data());
    std::size_t i = 0;
    while (i < input.size()) {
        const unsigned char lead = bytes[i];
        if (lead <= 0x7FU) {
            ++i;
            continue;
        }

        std::size_t length = 0;
        std::uint32_t codepoint = 0;
        if (lead >= 0xC2U && lead <= 0xDFU) {
            length = 2;
            codepoint = lead & 0x1FU;
        } else if (lead >= 0xE0U && lead <= 0xEFU) {
            length = 3;
            codepoint = lead & 0x0FU;
        } else if (lead >= 0xF0U && lead <= 0xF4U) {
            length = 4;
            codepoint = lead & 0x07U;
        } else {
            return false;
        }

        if (i + length > input.size()) return false;
        for (std::size_t j = 1; j < length; ++j) {
            const unsigned char continuation = bytes[i + j];
            if ((continuation & 0xC0U) != 0x80U) return false;
            codepoint = (codepoint << 6U) | (continuation & 0x3FU);
        }

        if ((length == 3 && codepoint < 0x800U) ||
            (length == 4 && codepoint < 0x10000U) ||
            (codepoint >= 0xD800U && codepoint <= 0xDFFFU) ||
            codepoint > 0x10FFFFU) {
            return false;
        }
        i += length;
    }
    return true;
}

} // namespace bachi::tokenizer
