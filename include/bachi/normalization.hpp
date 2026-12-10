#ifndef BACHI_NORMALIZATION_HPP
#define BACHI_NORMALIZATION_HPP

#include "bachi/tensor.hpp"

namespace bachi::nn {

// RMS normalization over the final dimension. Scale is [features].
// Supports [features] and [batch, features]. No mean subtraction or bias.
class RmsNorm {
public:
    static bool create(const Tensor& scale, float epsilon, RmsNorm& output);
    std::size_t features() const noexcept;
    bool forward(const Tensor& input, Tensor& output) const;

private:
    Tensor scale_;
    float epsilon_ = 0.0F;
};

} // namespace bachi::nn

#endif
