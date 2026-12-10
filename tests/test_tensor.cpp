#include "bachi/tensor.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace {
bool near(float a, float b, float epsilon = 1.0e-5F) {
    return std::fabs(a - b) <= epsilon;
}
}

int main() {
    using bachi::nn::Tensor;

    Tensor a, b, output;
    if (!Tensor::from_data({2, 2}, {1.0F, 2.0F, 3.0F, 4.0F}, a) ||
        !Tensor::from_data({2, 2}, {5.0F, 6.0F, 7.0F, 8.0F}, b)) {
        std::fprintf(stderr, "FAIL: valid tensor construction\n");
        return 1;
    }

    if (!bachi::nn::add(a, b, output) ||
        output.shape() != std::vector<std::size_t>({2, 2}) ||
        output.values() != std::vector<float>({6.0F, 8.0F, 10.0F, 12.0F})) {
        std::fprintf(stderr, "FAIL: elementwise addition\n");
        return 1;
    }

    Tensor lhs, rhs;
    if (!Tensor::from_data({2, 3}, {1, 2, 3, 4, 5, 6}, lhs) ||
        !Tensor::from_data({3, 2}, {7, 8, 9, 10, 11, 12}, rhs) ||
        !bachi::nn::matmul(lhs, rhs, output) ||
        output.shape() != std::vector<std::size_t>({2, 2}) ||
        output.values() != std::vector<float>({58, 64, 139, 154})) {
        std::fprintf(stderr, "FAIL: matrix multiplication\n");
        return 1;
    }

    Tensor activation;
    if (!Tensor::from_data({4}, {-2.0F, -0.5F, 0.0F, 3.0F}, activation) ||
        !bachi::nn::relu(activation, output) ||
        output.values() != std::vector<float>({0.0F, 0.0F, 0.0F, 3.0F})) {
        std::fprintf(stderr, "FAIL: ReLU activation\n");
        return 1;
    }

    Tensor nonlinear;
    if (!Tensor::from_data({3}, {-2.0F, 0.0F, 2.0F}, nonlinear) ||
        !bachi::nn::gelu(nonlinear, output) || !near(output.values()[1], 0.0F) ||
        !bachi::nn::silu(nonlinear, output) || !near(output.values()[1], 0.0F) ||
        !near(output.values()[2], 1.761594F, 1.0e-4F)) {
        std::fprintf(stderr, "FAIL: GELU/SiLU activations\n");
        return 1;
    }

    Tensor logits;
    if (!Tensor::from_data({2, 3}, {1000.0F, 1001.0F, 1002.0F, 1.0F, 1.0F, 1.0F}, logits) ||
        !bachi::nn::softmax_last_axis(logits, output)) {
        std::fprintf(stderr, "FAIL: stable softmax\n");
        return 1;
    }
    const auto& probabilities = output.values();
    if (!near(probabilities[0] + probabilities[1] + probabilities[2], 1.0F) ||
        !near(probabilities[3], 1.0F / 3.0F) ||
        !near(probabilities[4], 1.0F / 3.0F) ||
        !near(probabilities[5], 1.0F / 3.0F)) {
        std::fprintf(stderr, "FAIL: softmax normalization\n");
        return 1;
    }

    if (bachi::nn::matmul(a, a, output) == false ||
        output.values().size() != 4) {
        std::fprintf(stderr, "FAIL: valid square matmul\n");
        return 1;
    }
    if (Tensor::create({2, 0}, output) ||
        Tensor::create({Tensor::kMaxElements, 2}, output) ||
        Tensor::from_data({2}, {1.0F}, output) ||
        Tensor::from_data({1}, {std::numeric_limits<float>::infinity()}, output)) {
        std::fprintf(stderr, "FAIL: invalid tensor shape/data accepted\n");
        return 1;
    }

    Tensor mismatch;
    if (!Tensor::from_data({1, 3}, {1, 2, 3}, mismatch)) return 1;
    const auto before = output.values();
    if (bachi::nn::add(a, mismatch, output) || output.values() != before) {
        std::fprintf(stderr, "FAIL: failed operation modified output\n");
        return 1;
    }

    std::printf("ALL BACHI M4.1 TENSOR TESTS PASSED.\n");
    return 0;
}
