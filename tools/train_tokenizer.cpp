#include "bachi/bpe.hpp"

#include <charconv>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <string_view>

namespace {
constexpr std::size_t kMaximumCorpusBytes = 16U * 1024U * 1024U;
constexpr std::size_t kMaximumVocabulary = 65536U;

bool parse_size(std::string_view text, std::size_t& value) {
    std::uint64_t parsed = 0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), parsed);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size() ||
        parsed > kMaximumVocabulary) return false;
    value = static_cast<std::size_t>(parsed);
    return true;
}
}

int main(int argc, char** argv) {
    if (argc < 3 || argc > 4) {
        std::cerr << "Usage: bachi_tokenizer_train <corpus.txt> <output.bpe> [vocab_limit]\n";
        return 2;
    }

    std::size_t vocabulary_limit = 8192;
    if (argc == 4 && !parse_size(argv[3], vocabulary_limit)) {
        std::cerr << "Invalid vocabulary limit (allowed: 256..65536).\n";
        return 2;
    }
    if (vocabulary_limit < 256) {
        std::cerr << "Vocabulary limit must be at least 256.\n";
        return 2;
    }

    std::ifstream input(argv[1], std::ios::binary | std::ios::ate);
    if (!input) {
        std::cerr << "Cannot open corpus file.\n";
        return 1;
    }
    const std::streamoff length = input.tellg();
    if (length < 0 || static_cast<std::uint64_t>(length) > kMaximumCorpusBytes) {
        std::cerr << "Corpus exceeds the 16 MiB training input limit.\n";
        return 1;
    }
    std::string corpus(static_cast<std::size_t>(length), '\0');
    input.seekg(0, std::ios::beg);
    input.read(corpus.data(), length);
    if (!input && !corpus.empty()) {
        std::cerr << "Failed to read corpus file.\n";
        return 1;
    }

    bachi::tokenizer::BpeModel model;
    if (!model.train(corpus, vocabulary_limit, 2)) {
        std::cerr << "Training failed: corpus must be valid UTF-8 and settings must be valid.\n";
        return 1;
    }
    if (!model.save_vocab(argv[2])) {
        std::cerr << "Failed to save .bpe vocabulary.\n";
        return 1;
    }

    std::cout << "Bachi tokenizer training complete.\n"
              << "Corpus bytes: " << corpus.size() << "\n"
              << "Vocabulary tokens: " << model.vocabulary_size() << "\n"
              << "Learned merges: " << model.merges().size() << "\n"
              << "Output: " << argv[2] << "\n";
    return 0;
}
