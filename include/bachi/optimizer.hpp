#ifndef BACHI_OPTIMIZER_HPP
#define BACHI_OPTIMIZER_HPP

#include "bachi/tensor.hpp"

#include <cstddef>

namespace bachi::training {

using bachi::nn::Tensor;

// AdamW optimizer for one contiguous tensor parameter.
class AdamW {
public:
    static bool create(float learning_rate, float beta1, float beta2,
                       float epsilon, float weight_decay, AdamW& output);

    bool step(Tensor& parameter, const Tensor& gradient);
    std::size_t steps() const noexcept;

private:
    float learning_rate_ = 0.0F;
    float beta1_ = 0.0F;
    float beta2_ = 0.0F;
    float epsilon_ = 0.0F;
    float weight_decay_ = 0.0F;
    std::size_t steps_ = 0;
    Tensor first_moment_;
    Tensor second_moment_;
};

} // namespace bachi::training

#endif
