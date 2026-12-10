#ifndef BACHI_LAYERS_HPP
#define BACHI_LAYERS_HPP
#include "bachi/tensor.hpp"
#include <cstddef>
namespace bachi::nn {
// Fully connected layer. Weights: [output_features, input_features].
// Bias: [output_features]. Parameters are supplied explicitly.
class Linear {
public:
    static bool create(const Tensor& weights, const Tensor& bias, Linear& output);
    std::size_t input_features() const noexcept;
    std::size_t output_features() const noexcept;
    // Accepts [features] or [batch, features]; output preserves input rank.
    bool forward(const Tensor& input, Tensor& output) const;
private:
    Tensor weights_;
    Tensor bias_;
    Tensor weights_transposed_view() const;
};
}
#endif
