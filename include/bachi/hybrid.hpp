#ifndef BACHI_HYBRID_HPP
#define BACHI_HYBRID_HPP
#include "bachi/tensor.hpp"
#include <cstddef>
namespace bachi::nn {
// Composes the two M4 sequence-mixing paths. Inputs are already projected:
// attention Q [T,Hq,D], K/V [T,Hkv,D]; recurrence Q/K [T,K], V [T,H].
// The caller supplies per-position decay/beta gates and the initial matrix state.
// Rotary position encoding is applied to attention Q/K before causal sliding-window GQA.
// Both branch outputs must have matching hidden width and are added.
bool hybrid_sequence_mixer(const Tensor& query,const Tensor& key,const Tensor& value,
 const Tensor& recurrence_query,const Tensor& recurrence_key,const Tensor& recurrence_value,
 const Tensor& decay,const Tensor& beta,const Tensor& initial_state,
 Tensor& output,std::size_t window_size=0,std::size_t position_offset=0);
}
#endif
