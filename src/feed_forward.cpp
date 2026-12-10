#include "bachi/feed_forward.hpp"

#include <utility>

namespace bachi::nn {

bool FeedForward::create(const Tensor& first_weights, const Tensor& first_bias,
                         const Tensor& second_weights, const Tensor& second_bias,
                         FeedForward& output) {
    Linear first;
    Linear second;
    if (!Linear::create(first_weights, first_bias, first) ||
        !Linear::create(second_weights, second_bias, second) ||
        first.output_features() != second.input_features()) return false;

    FeedForward candidate;
    candidate.first_ = std::move(first);
    candidate.second_ = std::move(second);
    output = std::move(candidate);
    return true;
}

std::size_t FeedForward::input_features() const noexcept {
    return first_.input_features();
}

std::size_t FeedForward::hidden_features() const noexcept {
    return first_.output_features();
}

bool FeedForward::forward(const Tensor& input, Tensor& output) const {
    Tensor hidden;
    Tensor activated;
    if (!first_.forward(input, hidden) || !gelu(hidden, activated)) return false;
    return second_.forward(activated, output);
}

} // namespace bachi::nn
