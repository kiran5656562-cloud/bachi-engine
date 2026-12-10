#include "bachi/attention.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace bachi::nn {

bool scaled_dot_product_attention(const Tensor& query, const Tensor& key,
                                  const Tensor& value, Tensor& output,
                                  bool causal) {
    if (query.shape().size() != 2 || key.shape().size() != 2 ||
        value.shape().size() != 2 || query.empty() || key.empty() ||
        value.empty()) return false;

    const std::size_t query_length = query.shape()[0];
    const std::size_t key_length = key.shape()[0];
    const std::size_t head_dim = query.shape()[1];
    const std::size_t value_dim = value.shape()[1];

    if (head_dim == 0 || value_dim == 0 || key.shape()[1] != head_dim ||
        value.shape()[0] != key_length ||
        (causal && query_length != key_length) ||
        query_length > Tensor::kMaxElements / value_dim) return false;

    const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
    std::vector<float> result(query_length * value_dim, 0.0F);
    std::vector<double> scores(key_length);

    for (std::size_t q = 0; q < query_length; ++q) {
        double maximum = -std::numeric_limits<double>::infinity();
        const std::size_t allowed = causal ? q + 1 : key_length;
        for (std::size_t k = 0; k < allowed; ++k) {
            double dot = 0.0;
            for (std::size_t d = 0; d < head_dim; ++d)
                dot += static_cast<double>(query.values()[q * head_dim + d]) *
                       static_cast<double>(key.values()[k * head_dim + d]);
            scores[k] = dot * scale;
            maximum = std::max(maximum, scores[k]);
        }

        double denominator = 0.0;
        for (std::size_t k = 0; k < allowed; ++k) {
            scores[k] = std::exp(scores[k] - maximum);
            denominator += scores[k];
        }
        if (!(denominator > 0.0) || !std::isfinite(denominator)) return false;

        for (std::size_t d = 0; d < value_dim; ++d) {
            double sum = 0.0;
            for (std::size_t k = 0; k < allowed; ++k)
                sum += (scores[k] / denominator) *
                       static_cast<double>(value.values()[k * value_dim + d]);
            if (!std::isfinite(sum) || std::fabs(sum) > 1.0e+30) return false;
            result[q * value_dim + d] = static_cast<float>(sum);
        }
    }
    return Tensor::from_data({query_length, value_dim}, result, output);
}

} // namespace bachi::nn
