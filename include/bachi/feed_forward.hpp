#ifndef BACHI_FEED_FORWARD_HPP
#define BACHI_FEED_FORWARD_HPP

#include "bachi/layers.hpp"

namespace bachi::nn {

// Two-layer position-wise feed-forward network: Linear -> GELU -> Linear.
// Inputs may be [features] or [batch, features].
class FeedForward {
public:
    static bool create(const Tensor& first_weights, const Tensor& first_bias,
                       const Tensor& second_weights, const Tensor& second_bias,
                       FeedForward& output);

    std::size_t input_features() const noexcept;
    std::size_t hidden_features() const noexcept;
    bool forward(const Tensor& input, Tensor& output) const;

private:
    Linear first_;
    Linear second_;
};

} // namespace bachi::nn

#endif
