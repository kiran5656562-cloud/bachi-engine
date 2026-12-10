#include "bachi/positional_encoding.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    using bachi::nn::Tensor;
    Tensor input, output;
    if (!Tensor::from_data({2,2},{1,0,1,0},input) ||
        !bachi::nn::apply_rotary_embedding(input,output) ||
        output.shape()!=std::vector<std::size_t>({2,2}) ||
        std::fabs(output.values()[0]-1.0F)>1.0e-6F ||
        std::fabs(output.values()[1])>1.0e-6F ||
        std::fabs(output.values()[2]-std::cos(1.0F))>1.0e-5F ||
        std::fabs(output.values()[3]-std::sin(1.0F))>1.0e-5F) {
        std::fprintf(stderr,"FAIL: basic rotary positions\n");
        return 1;
    }

    Tensor heads;
    if (!Tensor::from_data({1,2,2},{1,0,0,1},heads) ||
        !bachi::nn::apply_rotary_embedding(heads,output,1) ||
        output.shape()!=std::vector<std::size_t>({1,2,2}) ||
        std::fabs(output.values()[0]-std::cos(1.0F))>1.0e-5F ||
        std::fabs(output.values()[1]-std::sin(1.0F))>1.0e-5F) {
        std::fprintf(stderr,"FAIL: multi-head rotary positions\n");
        return 1;
    }

    if (bachi::nn::apply_rotary_embedding(input,output,0,1.0F)) {
        std::fprintf(stderr,"FAIL: invalid rotary base accepted\n");
        return 1;
    }
    std::puts("ALL BACHI M4.8 ROTARY POSITION TESTS PASSED.");
    return 0;
}
