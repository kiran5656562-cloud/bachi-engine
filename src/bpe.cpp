#include "bachi/bpe.hpp"

#include <algorithm>
#include <fstream>
#include <map>
#include <utility>

namespace bachi::tokenizer {
namespace {

using Sequence = std::vector<TokenId>;
using Pair = std::pair<TokenId, TokenId>;

bool is_ascii_whitespace(unsigned char c) {
    return c == 0x20U || c == 0x09U || c == 0x0AU ||
           c == 0x0DU || c == 0x0BU || c == 0x0CU;
}

std::vector<std::string_view> split_segments(std::string_view text) {
    std::vector<std::string_view> segments;
    if (text.empty()) return segments;
    std::size_t start = 0;
    bool whitespace = is_ascii_whitespace(static_cast<unsigned char>(text[0]));
    for (std::size_t i = 1; i < text.size(); ++i) {
        const bool current = is_ascii_whitespace(static_cast<unsigned char>(text[i]));
        if (current != whitespace) {
            segments.push_back(text.substr(start, i - start));
            start = i;
            whitespace = current;
        }
    }
    segments.push_back(text.substr(start));
    return segments;
}

constexpr std::size_t kMaxVocabulary = 65536;
constexpr std::size_t kMaxFileBytes = 1024 * 1024;
constexpr std::uint32_t kFormatVersion = 1;
constexpr std::uint32_t kPretokenizerVersion = 1;

void append_u32(std::string& out, std::uint32_t value) {
    for (unsigned int shift = 0; shift < 32; shift += 8)
        out.push_back(static_cast<char>((value >> shift) & 0xFFU));
}
bool read_u32(const std::string& data, std::size_t& offset, std::uint32_t& value) {
    if (offset > data.size() || data.size() - offset < 4) return false;
    value = 0;
    for (unsigned int shift = 0; shift < 32; shift += 8)
        value |= static_cast<std::uint32_t>(static_cast<unsigned char>(data[offset++])) << shift;
    return true;
}
std::uint32_t crc32(std::string_view data) {
    std::uint32_t crc = 0xFFFFFFFFU;
    for (unsigned char byte : data) {
        crc ^= byte;
        for (int bit = 0; bit < 8; ++bit)
            crc = (crc >> 1U) ^ (0xEDB88320U & (0U - (crc & 1U)));
    }
    return ~crc;
}
} // namespace

bool BpeModel::train(std::string_view corpus,
                     std::size_t vocabulary_limit,
                     std::uint64_t minimum_pair_frequency) {
    if (!is_valid_utf8(corpus) || vocabulary_limit < kByteTokenCount ||
        vocabulary_limit > kMaxVocabulary ||
        minimum_pair_frequency == 0) {
        return false;
    }

    std::vector<Sequence> sequences;
    for (std::string_view segment : split_segments(corpus)) {
        sequences.push_back(encode_bytes(segment));
    }

    std::vector<BpeMerge> new_merges;
    std::vector<std::string> new_expansions;
    new_expansions.reserve(vocabulary_limit);
    for (unsigned int i = 0; i < kByteTokenCount; ++i) {
        new_expansions.emplace_back(1, static_cast<char>(static_cast<unsigned char>(i)));
    }

    while (new_expansions.size() < vocabulary_limit) {
        std::map<Pair, std::uint64_t> frequencies;
        for (const auto& sequence : sequences) {
            for (std::size_t i = 1; i < sequence.size(); ++i) {
                ++frequencies[{sequence[i - 1], sequence[i]}];
            }
        }

        Pair best{0, 0};
        std::uint64_t best_count = 0;
        for (const auto& entry : frequencies) {
            if (entry.second > best_count) {
                best = entry.first;
                best_count = entry.second;
            }
            // std::map order provides lexicographic tie-breaking.
        }
        if (best_count < minimum_pair_frequency) break;

        const TokenId merged_id = static_cast<TokenId>(new_expansions.size());
        std::string expansion = new_expansions[best.first];
        expansion += new_expansions[best.second];
        new_expansions.push_back(std::move(expansion));
        new_merges.push_back({best.first, best.second, merged_id});

        for (auto& sequence : sequences) {
            Sequence replaced;
            replaced.reserve(sequence.size());
            for (std::size_t i = 0; i < sequence.size();) {
                if (i + 1 < sequence.size() &&
                    sequence[i] == best.first && sequence[i + 1] == best.second) {
                    replaced.push_back(merged_id);
                    i += 2;
                } else {
                    replaced.push_back(sequence[i]);
                    ++i;
                }
            }
            sequence.swap(replaced);
        }
    }

    merges_.swap(new_merges);
    expansions_.swap(new_expansions);
    return true;
}

std::vector<TokenId> BpeModel::encode(std::string_view input) const {
    std::vector<TokenId> result;
    const auto segments = pretokenizer_version_ == 2U
        ? std::vector<std::string_view>{input} : split_segments(input);
    for (std::string_view segment : segments) {
        Sequence sequence = encode_bytes(segment);
        for (const BpeMerge& merge : merges_) {
            Sequence replaced;
            replaced.reserve(sequence.size());
            for (std::size_t i = 0; i < sequence.size();) {
                if (i + 1 < sequence.size() &&
                    sequence[i] == merge.left && sequence[i + 1] == merge.right) {
                    replaced.push_back(merge.result);
                    i += 2;
                } else {
                    replaced.push_back(sequence[i]);
                    ++i;
                }
            }
            sequence.swap(replaced);
        }
        result.insert(result.end(), sequence.begin(), sequence.end());
    }
    return result;
}

bool BpeModel::decode(const std::vector<TokenId>& tokens, std::string& output) const {
    std::string decoded;
    for (TokenId token : tokens) {
        if (token >= expansions_.size()) return false;
        decoded += expansions_[token];
    }
    output.swap(decoded);
    return true;
}


bool BpeModel::save_vocab(const std::filesystem::path& path) const {
    if (expansions_.size() < kByteTokenCount || expansions_.size() > kMaxVocabulary ||
        merges_.size() != expansions_.size() - kByteTokenCount) return false;
    std::string data("BCHBPE1\0", 8);
    append_u32(data, kFormatVersion);
    append_u32(data, static_cast<std::uint32_t>(expansions_.size()));
    append_u32(data, static_cast<std::uint32_t>(merges_.size()));
    append_u32(data, pretokenizer_version_);
    for (const BpeMerge& merge : merges_) {
        append_u32(data, merge.left);
        append_u32(data, merge.right);
        append_u32(data, merge.result);
    }
    append_u32(data, crc32(data));
    if (data.size() > kMaxFileBytes) return false;
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) return false;
    file.write(data.data(), static_cast<std::streamsize>(data.size()));
    return file.good();
}

bool BpeModel::load_vocab(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) return false;
    const std::streamoff length = file.tellg();
    if (length < 24 || static_cast<std::uint64_t>(length) > kMaxFileBytes) return false;
    std::string data(static_cast<std::size_t>(length), '\0');
    file.seekg(0, std::ios::beg);
    file.read(data.data(), length);
    if (!file || data.compare(0, 8, std::string("BCHBPE1\0", 8)) != 0) return false;

    std::size_t offset = 8;
    std::uint32_t version = 0, vocab_size = 0, merge_count = 0, pretokenizer = 0;
    if (!read_u32(data, offset, version) || !read_u32(data, offset, vocab_size) ||
        !read_u32(data, offset, merge_count) || !read_u32(data, offset, pretokenizer)) return false;
    if (version != kFormatVersion || pretokenizer != kPretokenizerVersion ||
        vocab_size < kByteTokenCount || vocab_size > kMaxVocabulary ||
        merge_count != vocab_size - kByteTokenCount) return false;
    const std::size_t expected = 8U + 16U + static_cast<std::size_t>(merge_count) * 12U + 4U;
    if (data.size() != expected) return false;
    const std::size_t checksum_offset = data.size() - 4;
    std::size_t crc_offset = checksum_offset;
    std::uint32_t stored_crc = 0;
    if (!read_u32(data, crc_offset, stored_crc) ||
        stored_crc != crc32(std::string_view(data.data(), checksum_offset))) return false;

    std::vector<BpeMerge> new_merges;
    std::vector<std::string> new_expansions;
    new_merges.reserve(merge_count);
    new_expansions.reserve(vocab_size);
    for (unsigned int i = 0; i < kByteTokenCount; ++i)
        new_expansions.emplace_back(1, static_cast<char>(static_cast<unsigned char>(i)));
    for (std::uint32_t i = 0; i < merge_count; ++i) {
        BpeMerge merge{};
        if (!read_u32(data, offset, merge.left) || !read_u32(data, offset, merge.right) ||
            !read_u32(data, offset, merge.result)) return false;
        const TokenId expected_id = kByteTokenCount + i;
        if (merge.result != expected_id || merge.left >= expected_id || merge.right >= expected_id)
            return false;
        std::string expansion = new_expansions[merge.left];
        expansion += new_expansions[merge.right];
        new_expansions.push_back(std::move(expansion));
        new_merges.push_back(merge);
    }
    merges_.swap(new_merges);
    expansions_.swap(new_expansions);
    pretokenizer_version_ = pretokenizer;
    return true;
}

std::size_t BpeModel::vocabulary_size() const noexcept {
    return expansions_.size();
}

const std::vector<BpeMerge>& BpeModel::merges() const noexcept {
    return merges_;
}

} // namespace bachi::tokenizer
