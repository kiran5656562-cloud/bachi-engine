#include "bachi/attention.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace bachi::nn {
namespace {

bool attention_heads(const Tensor& query, const Tensor& key, const Tensor& value,
                    Tensor& output, bool causal, std::size_t window_size,
                    bool grouped) {
    if (query.shape().size() != 3 || key.shape().size() != 3 ||
        value.shape().size() != 3 || query.empty() || key.empty() ||
        value.empty()) return false;

    const std::size_t query_length = query.shape()[0];
    const std::size_t query_heads = query.shape()[1];
    const std::size_t key_length = key.shape()[0];
    const std::size_t kv_heads = key.shape()[1];
    const std::size_t head_dim = query.shape()[2];
    const std::size_t value_dim = value.shape()[2];

    if (query_length == 0 || query_heads == 0 || key_length == 0 ||
        kv_heads == 0 || head_dim == 0 || value_dim == 0 ||
        key.shape()[2] != head_dim || value.shape()[0] != key_length ||
        value.shape()[1] != kv_heads ||
        (!grouped && query_heads != kv_heads) ||
        (grouped && query_heads % kv_heads != 0) ||
        (causal && query_length != key_length) ||
        query_heads > Tensor::kMaxElements / value_dim ||
        query_length > Tensor::kMaxElements / (query_heads * value_dim))
        return false;

    const std::size_t heads_per_kv = query_heads / kv_heads;
    const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
    std::vector<float> result(query_length * query_heads * value_dim, 0.0F);
    std::vector<double> scores(key_length);

    for (std::size_t q = 0; q < query_length; ++q) {
        const std::size_t allowed_end = causal ? q + 1 : key_length;
        const std::size_t allowed_begin =
            (causal && window_size > 0 && allowed_end > window_size)
                ? allowed_end - window_size : 0;
        for (std::size_t h = 0; h < query_heads; ++h) {
            const std::size_t kh = grouped ? h / heads_per_kv : h;
            double maximum = -std::numeric_limits<double>::infinity();
            for (std::size_t k = allowed_begin; k < allowed_end; ++k) {
                double dot = 0.0;
                const std::size_t qbase = (q * query_heads + h) * head_dim;
                const std::size_t kbase = (k * kv_heads + kh) * head_dim;
                for (std::size_t d = 0; d < head_dim; ++d)
                    dot += static_cast<double>(query.values()[qbase + d]) *
                           static_cast<double>(key.values()[kbase + d]);
                scores[k] = dot * scale;
                maximum = std::max(maximum, scores[k]);
            }

            double denominator = 0.0;
            for (std::size_t k = allowed_begin; k < allowed_end; ++k) {
                scores[k] = std::exp(scores[k] - maximum);
                denominator += scores[k];
            }
            if (!(denominator > 0.0) || !std::isfinite(denominator)) return false;

            for (std::size_t d = 0; d < value_dim; ++d) {
                double sum = 0.0;
                for (std::size_t k = allowed_begin; k < allowed_end; ++k) {
                    const std::size_t vbase = (k * kv_heads + kh) * value_dim;
                    sum += (scores[k] / denominator) *
                           static_cast<double>(value.values()[vbase + d]);
                }
                if (!std::isfinite(sum) || std::fabs(sum) > 1.0e+30) return false;
                result[(q * query_heads + h) * value_dim + d] =
                    static_cast<float>(sum);
            }
        }
    }
    return Tensor::from_data({query_length, query_heads, value_dim}, result, output);
}

} // namespace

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

bool multi_head_attention(const Tensor& query, const Tensor& key,
                          const Tensor& value, Tensor& output, bool causal) {
    return attention_heads(query, key, value, output, causal, 0, false);
}

bool grouped_query_attention(const Tensor& query, const Tensor& key,
                             const Tensor& value, Tensor& output,
                             bool causal, std::size_t window_size) {
    return attention_heads(query, key, value, output, causal, window_size, true);
}

} // namespace bachi::nn
