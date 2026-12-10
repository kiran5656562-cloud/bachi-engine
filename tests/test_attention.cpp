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

    Tensor mhq, mhk, mhv;
    if (!Tensor::from_data({2,2,1},{0,0,0,0},mhq) ||
        !Tensor::from_data({2,2,1},{0,0,0,0},mhk) ||
        !Tensor::from_data({2,2,1},{1,3,5,7},mhv) ||
        !bachi::nn::multi_head_attention(mhq,mhk,mhv,output,true) ||
        output.shape()!=std::vector<std::size_t>({2,2,1}) ||
        !near(output.values()[0],1) || !near(output.values()[1],3) ||
        !near(output.values()[2],3) || !near(output.values()[3],5)) {
        std::fprintf(stderr,"FAIL: multi-head attention\n");
        return 1;
    }

    Tensor gq, gk, gv;
    if (!Tensor::from_data({2,2,1},{0,0,0,0},gq) ||
        !Tensor::from_data({2,1,1},{0,0},gk) ||
        !Tensor::from_data({2,1,1},{2,4},gv) ||
        !bachi::nn::grouped_query_attention(gq,gk,gv,output,true) ||
        output.shape()!=std::vector<std::size_t>({2,2,1}) ||
        !near(output.values()[0],2) || !near(output.values()[1],2) ||
        !near(output.values()[2],3) || !near(output.values()[3],3)) {
        std::fprintf(stderr,"FAIL: grouped-query attention\n");
        return 1;
    }

    if (!bachi::nn::grouped_query_attention(gq,gk,gv,output,true,1) ||
        !near(output.values()[2],4) || !near(output.values()[3],4)) {
        std::fprintf(stderr,"FAIL: sliding-window grouped-query attention\n");
        return 1;
    }

    Tensor bad_heads, bad_kv, bad_values;
    if (!Tensor::from_data({2,3,1},{0,0,0,0,0,0},bad_heads) ||
        !Tensor::from_data({2,2,1},{0,0,0,0},bad_kv) ||
        !Tensor::from_data({2,2,1},{1,2,3,4},bad_values) ||
        bachi::nn::grouped_query_attention(bad_heads,bad_kv,bad_values,output,true)) {
        std::fprintf(stderr,"FAIL: invalid query/KV head ratio accepted\n");
        return 1;
    }

    std::puts("ALL BACHI M4.5/M4.7/M4.9 ATTENTION TESTS PASSED.");
    return 0;
}
