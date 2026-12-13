#ifndef BACHI_BPE_HPP
#define BACHI_BPE_HPP

#include "bachi/tokenizer.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <filesystem>
#include <vector>

namespace bachi::tokenizer {

struct BpeMerge {
    TokenId left;
    TokenId right;
    TokenId result;
};

class BpeModel {
public:
    // Trains from UTF-8 text using ASCII-whitespace-preserving segments.
    // IDs 0..255 remain byte fallback; learned IDs start at 256.
    bool train(std::string_view corpus,
               std::size_t vocabulary_limit = 8192,
               std::uint64_t minimum_pair_frequency = 2);

    std::vector<TokenId> encode(std::string_view input) const;
    bool decode(const std::vector<TokenId>& tokens, std::string& output) const;

    bool save_vocab(const std::filesystem::path& path) const;
    bool load_vocab(const std::filesystem::path& path);

    std::size_t vocabulary_size() const noexcept;
    const std::vector<BpeMerge>& merges() const noexcept;

private:
    std::vector<BpeMerge> merges_;
    std::vector<std::string> expansions_;
    std::uint32_t pretokenizer_version_ = 1;
};

} // namespace bachi::tokenizer

#endif // BACHI_BPE_HPP
