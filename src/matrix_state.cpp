#include "bachi/matrix_state.hpp"

#include <cmath>
#include <utility>
#include <vector>

namespace bachi::nn {

bool gated_matrix_state_recurrence(
    const Tensor& query, const Tensor& key, const Tensor& value,
    const Tensor& decay, const Tensor& beta, const Tensor& initial_state,
    Tensor& output, Tensor& final_state) {
    if (query.shape().size() != 2 || key.shape().size() != 2 ||
        value.shape().size() != 2 || decay.shape().size() != 1 ||
        beta.shape().size() != 1 || initial_state.shape().size() != 2 ||
        query.empty() || key.empty() || value.empty() ||
        decay.empty() || beta.empty() || initial_state.empty()) return false;

    const std::size_t sequence = query.shape()[0];
    const std::size_t key_dim = query.shape()[1];
    const std::size_t value_dim = value.shape()[1];
    if (sequence == 0 || key_dim == 0 || value_dim == 0 ||
        key.shape()[0] != sequence || key.shape()[1] != key_dim ||
        value.shape()[0] != sequence || decay.shape()[0] != sequence ||
        beta.shape()[0] != sequence ||
        initial_state.shape()[0] != key_dim ||
        initial_state.shape()[1] != value_dim ||
        key_dim > Tensor::kMaxElements / value_dim ||
        sequence > Tensor::kMaxElements / value_dim) return false;

    std::vector<double> state(initial_state.size());
    for (std::size_t i = 0; i < state.size(); ++i)
        state[i] = static_cast<double>(initial_state.values()[i]);
    std::vector<float> outputs(sequence * value_dim, 0.0F);

    for (std::size_t t = 0; t < sequence; ++t) {
        const double d = decay.values()[t];
        const double b = beta.values()[t];
        if (!std::isfinite(d) || !std::isfinite(b) || d < 0.0 || d > 1.0 ||
            b < 0.0 || b > 1.0) return false;

        for (std::size_t i = 0; i < key_dim; ++i) {
            const double ki = static_cast<double>(key.values()[t * key_dim + i]);
            for (std::size_t j = 0; j < value_dim; ++j) {
                const std::size_t index = i * value_dim + j;
                state[index] = d * state[index] + b * ki *
                    static_cast<double>(value.values()[t * value_dim + j]);
                if (!std::isfinite(state[index]) ||
                    std::fabs(state[index]) > 1.0e+30) return false;
            }
        }

        for (std::size_t j = 0; j < value_dim; ++j) {
            double sum = 0.0;
            for (std::size_t i = 0; i < key_dim; ++i)
                sum += static_cast<double>(query.values()[t * key_dim + i]) *
                       state[i * value_dim + j];
            if (!std::isfinite(sum) || std::fabs(sum) > 1.0e+30) return false;
            outputs[t * value_dim + j] = static_cast<float>(sum);
        }
    }

    std::vector<float> final_values(state.size());
    for (std::size_t i = 0; i < state.size(); ++i)
        final_values[i] = static_cast<float>(state[i]);

    Tensor output_candidate, state_candidate;
    if (!Tensor::from_data({sequence, value_dim}, outputs, output_candidate) ||
        !Tensor::from_data({key_dim, value_dim}, final_values, state_candidate))
        return false;
    output = std::move(output_candidate);
    final_state = std::move(state_candidate);
    return true;
}

} // namespace bachi::nn
