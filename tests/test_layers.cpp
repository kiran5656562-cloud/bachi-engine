#include "bachi/layers.hpp"
#include <cstdio>
#include <vector>
int main() {
    using bachi::nn::Linear; using bachi::nn::Tensor;
    Tensor weights, bias, input, output;
    if (!Tensor::from_data({2,3},{1,2,3,-1,0,1},weights) ||
        !Tensor::from_data({2},{0.5F,-0.5F},bias)) return 1;
    Linear layer;
    if (!Linear::create(weights,bias,layer) || layer.input_features()!=3 ||
        layer.output_features()!=2) return 1;
    if (!Tensor::from_data({3},{1,2,3},input) || !layer.forward(input,output) ||
        output.shape()!=std::vector<std::size_t>({2}) ||
        output.values()!=std::vector<float>({14.5F,1.5F})) {
        std::fprintf(stderr,"FAIL: vector forward pass\n"); return 1;
    }
    Tensor batch;
    if (!Tensor::from_data({2,3},{1,2,3,0,1,0},batch) || !layer.forward(batch,output) ||
        output.shape()!=std::vector<std::size_t>({2,2}) ||
        output.values()!=std::vector<float>({14.5F,1.5F,2.5F,-0.5F})) {
        std::fprintf(stderr,"FAIL: batch forward pass\n"); return 1;
    }
    Tensor wrong;
    if (!Tensor::from_data({4},{1,2,3,4},wrong) || layer.forward(wrong,output)) return 1;
    Tensor bad_bias;
    if (!Tensor::from_data({1},{0},bad_bias) || Linear::create(weights,bad_bias,layer)) return 1;
    std::puts("ALL BACHI M4.2 LINEAR LAYER TESTS PASSED.");
    return 0;
}
