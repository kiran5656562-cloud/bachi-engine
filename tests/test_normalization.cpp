#include "bachi/normalization.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

namespace {
bool near(float a, float b, float epsilon = 1.0e-5F) {
    return std::fabs(a - b) <= epsilon;
}
}

int main() {
    using bachi::nn::RmsNorm;
    using bachi::nn::Tensor;

    Tensor scale, input, output;
    if (!Tensor::from_data({2}, {1.0F, 1.0F}, scale) ||
        !Tensor::from_data({2}, {3.0F, 4.0F}, input)) return 1;

    RmsNorm norm;
    if (!RmsNorm::create(scale, 1.0e-6F, norm) || norm.features() != 2 ||
        !norm.forward(input, output) ||
        output.shape() != std::vector<std::size_t>({2}) ||
        !near(output.values()[0], 3.0F / std::sqrt(12.5F + 1.0e-6F)) ||
        !near(output.values()[1], 4.0F / std::sqrt(12.5F + 1.0e-6F))) {
        std::fprintf(stderr, "FAIL: vector RMS normalization\n");
        return 1;
    }

    Tensor batch;
    if (!Tensor::from_data({2, 2}, {3, 4, 0, 2}, batch) ||
        !norm.forward(batch, output) ||
        output.shape() != std::vector<std::size_t>({2, 2}) ||
        !near(output.values()[0], 3.0F / std::sqrt(12.5F + 1.0e-6F)) ||
        !near(output.values()[3], 2.0F / std::sqrt(2.0F + 1.0e-6F))) {
        std::fprintf(stderr, "FAIL: batched RMS normalization\n");
        return 1;
    }

    RmsNorm invalid;
    if (RmsNorm::create(scale, 0.0F, invalid) ||
        RmsNorm::create(scale, -1.0F, invalid)) {
        std::fprintf(stderr, "FAIL: invalid epsilon accepted\n");
        return 1;
    }

    Tensor wrong;
    if (!Tensor::from_data({3}, {1, 2, 3}, wrong) || norm.forward(wrong, output)) {
        std::fprintf(stderr, "FAIL: invalid input shape accepted\n");
        return 1;
    }

    std::puts("ALL BACHI M4.3 RMS NORM TESTS PASSED.");
    return 0;
}
