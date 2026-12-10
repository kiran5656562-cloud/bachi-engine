#ifndef BACHI_LOSS_HPP
#define BACHI_LOSS_HPP
#include "bachi/tensor.hpp"
#include <cstddef>
#include <vector>
namespace bachi::training {
using bachi::nn::Tensor;
bool softmax_cross_entropy(const Tensor& logits, const std::vector<std::size_t>& labels, float& loss, Tensor& gradient);
bool mean_squared_error(const Tensor& prediction, const Tensor& target, float& loss, Tensor& gradient);
}
#endif
