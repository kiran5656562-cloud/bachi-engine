#include "bachi/tensor.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace bachi::nn {
namespace {

bool checked_element_count(const std::vector<std::size_t>& shape,
                           std::size_t& count) noexcept {
    if (shape.empty() || shape.size() > 4) return false;
    count = 1;
    for (std::size_t dimension : shape) {
        if (dimension == 0 || count > Tensor::kMaxElements / dimension) return false;
        count *= dimension;
    }
    return count <= Tensor::kMaxElements;
}

bool all_finite(const std::vector<float>& values) noexcept {
    return std::all_of(values.begin(), values.end(),
                       [](float value) { return std::isfinite(value); });
}

} // namespace

bool Tensor::create(const std::vector<std::size_t>& shape, Tensor& output) {
    std::size_t count = 0;
    if (!checked_element_count(shape, count)) return false;
    Tensor candidate;
    candidate.shape_ = shape;
    candidate.values_.assign(count, 0.0F);
    output = std::move(candidate);
    return true;
}

bool Tensor::from_data(const std::vector<std::size_t>& shape,
                       const std::vector<float>& values,
                       Tensor& output) {
    std::size_t count = 0;
    if (!checked_element_count(shape, count) || values.size() != count ||
        !all_finite(values)) return false;
    Tensor candidate;
    candidate.shape_ = shape;
    candidate.values_ = values;
    output = std::move(candidate);
    return true;
}

bool Tensor::from_data(const std::vector<std::size_t>& shape,
                       std::vector<float>&& values,
                       Tensor& output) {
    std::size_t count = 0;
    if (!checked_element_count(shape, count) || values.size() != count ||
        !all_finite(values)) return false;
    Tensor candidate;
    candidate.shape_ = shape;
    candidate.values_ = std::move(values);
    output = std::move(candidate);
    return true;
}

const std::vector<std::size_t>& Tensor::shape() const noexcept { return shape_; }
const std::vector<float>& Tensor::values() const noexcept { return values_; }
std::vector<float>& Tensor::mutable_values() noexcept { return values_; }
std::size_t Tensor::size() const noexcept { return values_.size(); }
bool Tensor::empty() const noexcept { return values_.empty(); }

bool add(const Tensor& left, const Tensor& right, Tensor& output) {
    if (left.empty() || left.shape() != right.shape()) return false;
    std::vector<float> values(left.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = left.values()[i] + right.values()[i];
        if (!std::isfinite(values[i])) return false;
    }
    return Tensor::from_data(left.shape(), values, output);
}

bool matmul(const Tensor& left, const Tensor& right, Tensor& output) {
    if (left.shape().size() != 2 || right.shape().size() != 2 ||
        left.shape()[1] != right.shape()[0]) return false;

    const std::size_t rows = left.shape()[0];
    const std::size_t inner = left.shape()[1];
    const std::size_t columns = right.shape()[1];
    if (rows > Tensor::kMaxElements / columns ||
        rows * columns > Tensor::kMaxElements) return false;

    std::vector<float> values(rows * columns, 0.0F);
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t column = 0; column < columns; ++column) {
            float sum = 0.0F;
            for (std::size_t k = 0; k < inner; ++k) {
                sum += left.values()[row * inner + k] *
                       right.values()[k * columns + column];
            }
            if (!std::isfinite(sum)) return false;
            values[row * columns + column] = sum;
        }
    }
    return Tensor::from_data({rows, columns}, values, output);
}

bool relu(const Tensor& input, Tensor& output) {
    if (input.empty()) return false;
    std::vector<float> values(input.values());
    for (float& value : values) value = std::max(0.0F, value);
    return Tensor::from_data(input.shape(), values, output);
}


bool gelu(const Tensor& input, Tensor& output) {
    if (input.empty()) return false;
    constexpr double kSqrtTwoOverPi = 0.7978845608028654;
    constexpr double kGeluCubic = 0.044715;
    std::vector<float> values(input.values());
    for (float& value : values) {
        const double x = static_cast<double>(value);
        const double inner = kSqrtTwoOverPi * (x + kGeluCubic * x * x * x);
        const double result = 0.5 * x * (1.0 + std::tanh(inner));
        if (!std::isfinite(result) || std::fabs(result) > 1.0e+30) return false;
        value = static_cast<float>(result);
    }
    return Tensor::from_data(input.shape(), values, output);
}

bool silu(const Tensor& input, Tensor& output) {
    if (input.empty()) return false;
    std::vector<float> values(input.values());
    for (float& value : values) {
        const double x = static_cast<double>(value);
        const double result = x / (1.0 + std::exp(-x));
        if (!std::isfinite(result) || std::fabs(result) > 1.0e+30) return false;
        value = static_cast<float>(result);
    }
    return Tensor::from_data(input.shape(), values, output);
}

bool softmax_last_axis(const Tensor& input, Tensor& output) {
    if (input.empty() || input.shape().empty()) return false;
    const std::size_t width = input.shape().back();
    if (width == 0 || input.size() % width != 0) return false;

    std::vector<float> values(input.values());
    for (std::size_t offset = 0; offset < values.size(); offset += width) {
        const auto begin = values.begin() + static_cast<std::ptrdiff_t>(offset);
        const auto end = begin + static_cast<std::ptrdiff_t>(width);
        const float maximum = *std::max_element(begin, end);
        double denominator = 0.0;
        for (std::size_t i = 0; i < width; ++i) {
            const double exponent = std::exp(static_cast<double>(values[offset + i] - maximum));
            values[offset + i] = static_cast<float>(exponent);
            denominator += exponent;
        }
        if (!(denominator > 0.0) || !std::isfinite(denominator)) return false;
        for (std::size_t i = 0; i < width; ++i)
            values[offset + i] = static_cast<float>(values[offset + i] / denominator);
    }
    return Tensor::from_data(input.shape(), values, output);
}

} // namespace bachi::nn
