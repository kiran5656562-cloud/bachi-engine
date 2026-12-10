#ifndef BACHI_TOKENIZER_HPP
#define BACHI_TOKENIZER_HPP

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace bachi::tokenizer {

// M3.1 foundation: IDs 0..255 map one-to-one to UTF-8 bytes.
// Learned BPE tokens and vocabulary serialization arrive in later M3 steps.
using TokenId = std::uint32_t;

inline constexpr TokenId kByteTokenCount = 256;

std::vector<TokenId> encode_bytes(std::string_view input);
bool decode_bytes(const std::vector<TokenId>& tokens, std::string& output);
bool is_valid_utf8(std::string_view input) noexcept;

} // namespace bachi::tokenizer

#endif // BACHI_TOKENIZER_HPP
