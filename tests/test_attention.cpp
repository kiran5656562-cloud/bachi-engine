#include "bachi/attention.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

namespace {
bool near(float a, float b, float epsilon = 1.0e-5F) {
    return std::fabs(a - b) <= epsilon;
}
}

int main() {
    using bachi::nn::Tensor;
    Tensor query, key, value, output;
    if (!Tensor::from_data({2, 2}, {0, 0, 0, 0}, query) ||
        !Tensor::from_data({2, 2}, {0, 0, 0, 0}, key) ||
        !Tensor::from_data({2, 2}, {1, 0, 0, 1}, value)) return 1;

    if (!bachi::nn::scaled_dot_product_attention(query, key, value, output) ||
        output.shape() != std::vector<std::size_t>({2, 2}) ||
        !near(output.values()[0], 0.5F) || !near(output.values()[1], 0.5F) ||
        !near(output.values()[2], 0.5F) || !near(output.values()[3], 0.5F)) {
        std::fprintf(stderr, "FAIL: non-causal attention\n");
        return 1;
    }

    if (!bachi::nn::scaled_dot_product_attention(query, key, value, output, true) ||
        !near(output.values()[0], 1.0F) || !near(output.values()[1], 0.0F) ||
        !near(output.values()[2], 0.5F) || !near(output.values()[3], 0.5F)) {
        std::fprintf(stderr, "FAIL: causal attention mask\n");
        return 1;
    }

    Tensor wrong_key;
    if (!Tensor::from_data({2, 3}, {0,0,0,0,0,0}, wrong_key) ||
        bachi::nn::scaled_dot_product_attention(query, wrong_key, value, output)) {
        std::fprintf(stderr, "FAIL: invalid attention dimensions accepted\n");
        return 1;
    }

    std::puts("ALL BACHI M4.5 ATTENTION TESTS PASSED.");
    return 0;
}
