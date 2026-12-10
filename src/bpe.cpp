#include "bachi/bpe.hpp"

#include <algorithm>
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

} // namespace

bool BpeModel::train(std::string_view corpus,
                     std::size_t vocabulary_limit,
                     std::uint64_t minimum_pair_frequency) {
    if (!is_valid_utf8(corpus) || vocabulary_limit < kByteTokenCount ||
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
    for (std::string_view segment : split_segments(input)) {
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

std::size_t BpeModel::vocabulary_size() const noexcept {
    return expansions_.size();
}

const std::vector<BpeMerge>& BpeModel::merges() const noexcept {
    return merges_;
}

} // namespace bachi::tokenizer
