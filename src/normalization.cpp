#include "bachi/normalization.hpp"

#include <cmath>
#include <utility>
#include <vector>

namespace bachi::nn {

bool RmsNorm::create(const Tensor& scale, float epsilon, RmsNorm& output) {
    if (scale.shape().size() != 1 || scale.empty() ||
        !std::isfinite(epsilon) || epsilon <= 0.0F) return false;
    RmsNorm candidate;
    candidate.scale_ = scale;
    candidate.epsilon_ = epsilon;
    output = std::move(candidate);
    return true;
}

std::size_t RmsNorm::features() const noexcept {
    return scale_.shape().size() == 1 ? scale_.shape()[0] : 0;
}

bool RmsNorm::forward(const Tensor& input, Tensor& output) const {
    if (scale_.empty() || input.empty() || input.shape().empty() ||
        input.shape().back() != features()) return false;

    const std::size_t width = features();
    const std::size_t rows = input.size() / width;
    std::vector<float> values(input.values());

    for (std::size_t row = 0; row < rows; ++row) {
        const std::size_t offset = row * width;
        double square_sum = 0.0;
        for (std::size_t column = 0; column < width; ++column) {
            const double value = static_cast<double>(input.values()[offset + column]);
            square_sum += value * value;
        }
        const double mean_square = square_sum / static_cast<double>(width);
        const double inverse_rms = 1.0 / std::sqrt(mean_square + epsilon_);
        if (!std::isfinite(inverse_rms)) return false;

        for (std::size_t column = 0; column < width; ++column) {
            const double normalized =
                static_cast<double>(input.values()[offset + column]) *
                inverse_rms * static_cast<double>(scale_.values()[column]);
            if (!std::isfinite(normalized) ||
                std::fabs(normalized) > static_cast<double>(1.0e+30F)) return false;
            values[offset + column] = static_cast<float>(normalized);
        }
    }
    return Tensor::from_data(input.shape(), values, output);
}

} // namespace bachi::nn
