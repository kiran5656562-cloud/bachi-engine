#include "bachi/positional_encoding.hpp"

#include <cmath>
#include <vector>

namespace bachi::nn {

bool apply_rotary_embedding(const Tensor& input, Tensor& output,
                            std::size_t position_offset, float base) {
    const auto& shape = input.shape();
    if ((shape.size() != 2 && shape.size() != 3) || input.empty() ||
        !std::isfinite(base) || base <= 1.0F) return false;

    const std::size_t sequence = shape[0];
    const std::size_t dimension = shape.back();
    if (dimension == 0 || dimension % 2 != 0) return false;
    const std::size_t heads = shape.size() == 3 ? shape[1] : 1;
    const std::size_t pairs = dimension / 2;
    std::vector<float> values(input.values());

    for (std::size_t pos = 0; pos < sequence; ++pos) {
        if (position_offset > static_cast<std::size_t>(-1) - pos) return false;
        const double position = static_cast<double>(position_offset + pos);
        for (std::size_t head = 0; head < heads; ++head) {
            const std::size_t row_offset = (pos * heads + head) * dimension;
            for (std::size_t pair = 0; pair < pairs; ++pair) {
                const double exponent = static_cast<double>(2 * pair) /
                                        static_cast<double>(dimension);
                const double frequency = 1.0 /
                    std::pow(static_cast<double>(base), exponent);
                const double angle = position * frequency;
                const double cosine = std::cos(angle);
                const double sine = std::sin(angle);
                const double even = input.values()[row_offset + 2 * pair];
                const double odd = input.values()[row_offset + 2 * pair + 1];
                const double rotated_even = even * cosine - odd * sine;
                const double rotated_odd = even * sine + odd * cosine;
                if (!std::isfinite(rotated_even) || !std::isfinite(rotated_odd))
                    return false;
                values[row_offset + 2 * pair] = static_cast<float>(rotated_even);
                values[row_offset + 2 * pair + 1] = static_cast<float>(rotated_odd);
            }
        }
    }
    return Tensor::from_data(shape, values, output);
}

} // namespace bachi::nn
