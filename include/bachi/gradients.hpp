#ifndef BACHI_GRADIENTS_HPP
#define BACHI_GRADIENTS_HPP
#include "bachi/tensor.hpp"
#include <cstddef>
#include <vector>
namespace bachi::training {
using bachi::nn::Tensor;
bool linear_backward(const Tensor& input,const Tensor& gradient_output,const Tensor& weights,Tensor& gradient_input,Tensor& gradient_weights,Tensor& gradient_bias);
bool embedding_lookup(const Tensor& table,const std::vector<std::size_t>& ids,Tensor& output);
bool embedding_backward(const std::vector<std::size_t>& ids,const Tensor& gradient_output,std::size_t vocabulary_size,Tensor& gradient_table);
}
#endif
