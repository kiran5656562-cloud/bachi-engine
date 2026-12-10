#include "bachi/layers.hpp"
#include <cmath>
#include <utility>
#include <vector>
namespace bachi::nn {
bool Linear::create(const Tensor& weights, const Tensor& bias, Linear& output) {
    if (weights.shape().size() != 2 || bias.shape().size() != 1 ||
        weights.shape()[0] != bias.shape()[0] || weights.empty() || bias.empty()) return false;
    Linear candidate;
    candidate.weights_ = weights;
    candidate.bias_ = bias;
    output = std::move(candidate);
    return true;
}
std::size_t Linear::input_features() const noexcept {
    return weights_.shape().size() == 2 ? weights_.shape()[1] : 0;
}
std::size_t Linear::output_features() const noexcept {
    return weights_.shape().size() == 2 ? weights_.shape()[0] : 0;
}
Tensor Linear::weights_transposed_view() const {
    const std::size_t out = output_features(), in = input_features();
    std::vector<float> transposed(in * out);
    for (std::size_t row = 0; row < out; ++row)
        for (std::size_t column = 0; column < in; ++column)
            transposed[column * out + row] = weights_.values()[row * in + column];
    Tensor result;
    if (!Tensor::from_data({in, out}, transposed, result)) return Tensor{};
    return result;
}
bool Linear::forward(const Tensor& input, Tensor& output) const {
    if (weights_.empty() || bias_.empty() || input.empty()) return false;
    const auto& shape = input.shape();
    const bool vector_input = shape.size() == 1;
    if ((!vector_input && shape.size() != 2) || shape.back() != input_features()) return false;
    const std::size_t batch = vector_input ? 1 : shape[0];
    const std::size_t features = input_features(), outputs = output_features();
    if (batch == 0 || outputs == 0 || batch > Tensor::kMaxElements / outputs) return false;
    Tensor matrix_input;
    if (vector_input) {
        if (!Tensor::from_data({1, features}, input.values(), matrix_input)) return false;
    } else matrix_input = input;
    const Tensor transposed = weights_transposed_view();
    if (transposed.empty()) return false;
    Tensor product;
    if (!matmul(matrix_input, transposed, product)) return false;
    std::vector<float> values(product.values());
    for (std::size_t row = 0; row < batch; ++row)
        for (std::size_t column = 0; column < outputs; ++column) {
            const std::size_t index = row * outputs + column;
            values[index] += bias_.values()[column];
            if (!std::isfinite(values[index])) return false;
        }
    if (vector_input) return Tensor::from_data({outputs}, values, output);
    return Tensor::from_data({batch, outputs}, values, output);
}
}
