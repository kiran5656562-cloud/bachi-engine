#include "bachi/optimizer.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    using bachi::nn::Tensor;
    using bachi::training::AdamW;
    AdamW optimizer;
    Tensor parameter, gradient;
    if (!AdamW::create(0.1F,0.9F,0.999F,1.0e-8F,0.0F,optimizer) ||
        !Tensor::from_data({2},{1.0F,-1.0F},parameter) ||
        !Tensor::from_data({2},{0.5F,-0.5F},gradient) ||
        !optimizer.step(parameter,gradient) || optimizer.steps()!=1 ||
        !(parameter.values()[0] < 1.0F) ||
        !(parameter.values()[1] > -1.0F)) {
        std::fprintf(stderr,"FAIL: first AdamW update\n");
        return 1;
    }

    const auto before=parameter.values();
    Tensor bad;
    if (!Tensor::from_data({1},{1.0F},bad) ||
        optimizer.step(parameter,bad) || optimizer.steps()!=1 ||
        parameter.values()!=before) {
        std::fprintf(stderr,"FAIL: invalid gradient changed parameter\n");
        return 1;
    }

    AdamW invalid;
    if (AdamW::create(0.0F,0.9F,0.999F,1.0e-8F,0.0F,invalid)) {
        std::fprintf(stderr,"FAIL: invalid optimizer config accepted\n");
        return 1;
    }
    std::puts("ALL BACHI M5.1 ADAMW TESTS PASSED.");
    return 0;
}
