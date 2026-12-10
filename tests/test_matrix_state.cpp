#include "bachi/matrix_state.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    using bachi::nn::Tensor;
    Tensor q,k,v,decay,beta,state,out,final_state;
    if (!Tensor::from_data({2,1},{3,2},q) ||
        !Tensor::from_data({2,1},{1,1},k) ||
        !Tensor::from_data({2,1},{2,4},v) ||
        !Tensor::from_data({2},{0,0.5F},decay) ||
        !Tensor::from_data({2},{1,0.5F},beta) ||
        !Tensor::from_data({1,1},{0},state) ||
        !bachi::nn::gated_matrix_state_recurrence(q,k,v,decay,beta,state,out,final_state) ||
        out.shape()!=std::vector<std::size_t>({2,1}) ||
        std::fabs(out.values()[0]-6.0F)>1.0e-6F ||
        std::fabs(out.values()[1]-6.0F)>1.0e-6F ||
        std::fabs(final_state.values()[0]-3.0F)>1.0e-6F) {
        std::fprintf(stderr,"FAIL: gated matrix-state recurrence\n");
        return 1;
    }

    Tensor invalid_gate;
    if (!Tensor::from_data({2},{1,1.5F},invalid_gate) ||
        bachi::nn::gated_matrix_state_recurrence(q,k,v,decay,invalid_gate,state,out,final_state)) {
        std::fprintf(stderr,"FAIL: invalid gate accepted\n");
        return 1;
    }
    std::puts("ALL BACHI MATRIX-STATE RECURRENCE TESTS PASSED.");
    return 0;
}
