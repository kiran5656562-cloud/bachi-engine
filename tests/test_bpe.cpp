#include "bachi/bpe.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

int main() {
    using bachi::tokenizer::BpeModel;

    const std::string corpus =
        "hello hello hello world world\n"
        "नमस्ते नमस्ते दुनिया\n"
        "বাংলা বাংলা ভাষা 🙂🙂";

    BpeModel model;
    if (!model.train(corpus, 512, 2)) {
        std::fprintf(stderr, "FAIL: BPE training rejected valid corpus\n");
        return 1;
    }
    if (model.vocabulary_size() <= 256 || model.merges().empty()) {
        std::fprintf(stderr, "FAIL: BPE did not learn any merges\n");
        return 1;
    }

    const std::string sample = "hello world\nनमस्ते বাংলা 🙂";
    std::string decoded;
    if (!model.decode(model.encode(sample), decoded) || decoded != sample) {
        std::fprintf(stderr, "FAIL: BPE multilingual round trip failed\n");
        return 1;
    }

    BpeModel second;
    if (!second.train(corpus, 512, 2) ||
        second.merges().size() != model.merges().size()) {
        std::fprintf(stderr, "FAIL: deterministic training size mismatch\n");
        return 1;
    }
    for (std::size_t i = 0; i < model.merges().size(); ++i) {
        const auto& a = model.merges()[i];
        const auto& b = second.merges()[i];
        if (a.left != b.left || a.right != b.right || a.result != b.result) {
            std::fprintf(stderr, "FAIL: training merge order is nondeterministic\n");
            return 1;
        }
    }

    if (model.train(std::string("\xC0\xAF", 2), 512, 2)) {
        std::fprintf(stderr, "FAIL: malformed UTF-8 corpus accepted\n");
        return 1;
    }

    std::string unchanged = "sentinel";
    if (model.decode({999999U}, unchanged) || unchanged != "sentinel") {
        std::fprintf(stderr, "FAIL: invalid token was not rejected safely\n");
        return 1;
    }

    std::printf("ALL BACHI BPE M3.2 TESTS PASSED.\n");
    return 0;
}
