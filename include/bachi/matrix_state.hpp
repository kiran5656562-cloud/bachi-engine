#ifndef BACHI_MATRIX_STATE_HPP
#define BACHI_MATRIX_STATE_HPP

#include "bachi/tensor.hpp"

namespace bachi::nn {

// Gated matrix-state recurrence.
// Q/K: [sequence, key_dim], V: [sequence, value_dim].
// decay/beta: [sequence], initial/final state: [key_dim, value_dim].
// State update: S_t = decay_t*S_(t-1) + beta_t*k_t*v_t^T.
// Output: y_t = q_t^T*S_t.
bool gated_matrix_state_recurrence(
    const Tensor& query, const Tensor& key, const Tensor& value,
    const Tensor& decay, const Tensor& beta, const Tensor& initial_state,
    Tensor& output, Tensor& final_state);

} // namespace bachi::nn

#endif
