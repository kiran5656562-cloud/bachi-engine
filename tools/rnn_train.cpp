#include "bachi/bpe.hpp"
#include "bachi/rnn.hpp"
#include <algorithm>
#include <charconv>
#include <fstream>
#include <iostream>
#include <cmath>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

static bool evaluate(const bachi::training::TinyRnnModel& model,
                     const std::vector<std::size_t>& ids, double& mean_loss) {
    if (ids.size() < 2) return false;
    double total = 0.0;
    std::size_t count = 0;
    std::vector<float> logits;
    for (std::size_t target = 1; target < ids.size(); ++target) {
        const std::size_t begin = target > 64 ? target - 64 : 0;
        std::vector<std::size_t> context(
            ids.begin() + static_cast<std::ptrdiff_t>(begin),
            ids.begin() + static_cast<std::ptrdiff_t>(target));
        if (!model.predict_next(context, logits) || ids[target] >= logits.size()) return false;
        const float maximum = *std::max_element(logits.begin(), logits.end());
        double denominator = 0.0;
        for (float value : logits) denominator += std::exp(static_cast<double>(value - maximum));
        if (!(denominator > 0.0) || !std::isfinite(denominator)) return false;
        total += static_cast<double>(maximum) + std::log(denominator) - logits[ids[target]];
        ++count;
    }
    mean_loss = total / static_cast<double>(count);
    return std::isfinite(mean_loss);
}

static bool number(std::string_view s, std::size_t& n, std::size_t max) {
    std::uint64_t x = 0;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), x);
    if (r.ec != std::errc{} || r.ptr != s.data() + s.size() || x == 0 || x > max) return false;
    n = static_cast<std::size_t>(x);
    return true;
}

int main(int argc, char** argv) {
    if (argc < 4 || argc > 8) {
        std::cerr << "Usage: bachi_rnn_train corpus.txt tokenizer.bpe model.brnn [vocab=512] [hidden=32] [epochs=3] [validation.txt]\n";
        return 2;
    }
    std::size_t vocab = 512, hidden = 32, epochs = 3;
    if ((argc > 4 && !number(argv[4], vocab, 8192)) ||
        (argc > 5 && !number(argv[5], hidden, 4096)) ||
        (argc > 6 && !number(argv[6], epochs, 100)) || vocab < 256) return 2;

    std::ifstream in(argv[1], std::ios::binary | std::ios::ate);
    if (!in) { std::cerr << "Could not open corpus file.\n"; return 1; }
    const auto n = in.tellg();
    if (n <= 0 || n > 16 * 1024 * 1024) {
        std::cerr << "Corpus must be between 1 byte and 16 MiB.\n";
        return 1;
    }
    std::string corpus(static_cast<std::size_t>(n), '\0');
    in.seekg(0);
    in.read(corpus.data(), n);
    if (!in) { std::cerr << "Could not read corpus.\n"; return 1; }

    bachi::tokenizer::BpeModel tok;
    if (!tok.train(corpus, vocab, 2)) { std::cerr << "Tokenizer training failed.\n"; return 1; }
    if (!tok.save_vocab(argv[2])) { std::cerr << "Could not save tokenizer.\n"; return 1; }
    const auto ids = tok.encode(corpus);
    if (ids.size() < 2) { std::cerr << "Corpus produced fewer than two tokens.\n"; return 1; }

    std::vector<std::size_t> validation_ids;
    if (argc > 7) {
        std::ifstream validation_in(argv[7], std::ios::binary | std::ios::ate);
        if (!validation_in) { std::cerr << "Could not open validation corpus.\n"; return 1; }
        const auto validation_size = validation_in.tellg();
        if (validation_size <= 0 || validation_size > 16 * 1024 * 1024) {
            std::cerr << "Validation corpus must be between 1 byte and 16 MiB.\n";
            return 1;
        }
        std::string validation_text(static_cast<std::size_t>(validation_size), '\0');
        validation_in.seekg(0);
        validation_in.read(validation_text.data(), validation_size);
        if (!validation_in) { std::cerr << "Could not read validation corpus.\n"; return 1; }
        validation_ids = tok.encode(validation_text);
        if (validation_ids.size() < 2) {
            std::cerr << "Validation corpus produced fewer than two tokens.\n";
            return 1;
        }
    }

    const std::uint64_t v = static_cast<std::uint64_t>(tok.vocabulary_size());
    const std::uint64_t h = static_cast<std::uint64_t>(hidden);
    const std::uint64_t parameters = 2U * v * h + h * h + 2U * h + v;
    const std::uint64_t checkpoint_bytes = parameters * sizeof(float);
    // Conservative estimate: weights, Adam moments, gradients, gradient
    // tensors, plus bounded BPTT activations.
    const std::uint64_t activation_bytes = 2U * 65U * (v + h) * sizeof(float);
    const std::uint64_t estimated_peak = parameters * 5U * sizeof(float) + activation_bytes;
    constexpr std::uint64_t kTrainingMemoryBudget = 5ULL * 1024ULL * 1024ULL * 1024ULL;

    std::cout << "Tokenizer vocabulary: " << v << "\n"
              << "Encoded corpus tokens: " << ids.size() << "\n"
              << "RNN parameters: " << parameters << "\n"
              << "Checkpoint size: " << checkpoint_bytes << " bytes ("
              << (checkpoint_bytes / (1024.0 * 1024.0)) << " MiB)\n"
              << "Estimated training peak: " << estimated_peak << " bytes ("
              << (estimated_peak / (1024.0 * 1024.0)) << " MiB)\n";
    if (estimated_peak > kTrainingMemoryBudget) {
        std::cerr << "Refusing training: estimated peak exceeds the 5 GiB safety budget.\n";
        return 1;
    }

    bachi::training::TinyRnnModel model;
    if (!bachi::training::TinyRnnModel::create(tok.vocabulary_size(), hidden, 0xBAC41ULL, model)) {
        std::cerr << "RNN model initialization failed.\n";
        return 1;
    }
    if (!validation_ids.empty()) {
        double validation_loss = 0.0;
        if (!evaluate(model, validation_ids, validation_loss)) {
            std::cerr << "Initial validation evaluation failed.\n";
            return 1;
        }
        std::cout << "initial validation loss " << validation_loss << "\n";
    }
    for (std::size_t e = 0; e < epochs; ++e) {
        double sum = 0.0;
        std::size_t steps = 0;
        for (std::size_t start = 0; start + 1 < ids.size();) {
            const auto end = std::min(ids.size(), start + 65);
            std::vector<std::size_t> seq(ids.begin() + static_cast<std::ptrdiff_t>(start),
                                         ids.begin() + static_cast<std::ptrdiff_t>(end));
            float loss = 0.0F;
            if (!model.train_step(seq, loss)) {
                std::cerr << "RNN training step failed at epoch " << (e + 1)
                          << ", token offset " << start << ", sequence length " << seq.size() << ".\n";
                return 1;
            }
            sum += loss;
            ++steps;
            if (end == ids.size()) break;
            start = end - 1;
        }
        std::cout << "epoch " << (e + 1) << " train_loss " << sum / static_cast<double>(steps)
                  << " steps " << steps;
        if (!validation_ids.empty()) {
            double validation_loss = 0.0;
            if (!evaluate(model, validation_ids, validation_loss)) {
                std::cerr << "\nValidation evaluation failed at epoch " << (e + 1) << ".\n";
                return 1;
            }
            std::cout << " validation_loss " << validation_loss;
        }
        std::cout << "\n";
    }
    if (!model.save_weights(argv[3])) { std::cerr << "Could not save RNN checkpoint.\n"; return 1; }
    std::cout << "RNN checkpoint saved; updates=" << model.training_steps() << "\n";
    return 0;
}
