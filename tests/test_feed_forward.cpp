#include "bachi/feed_forward.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    using bachi::nn::FeedForward;
    using bachi::nn::Tensor;
    Tensor w1, b1, w2, b2, input, output;
    if (!Tensor::from_data({2,2},{1,0,0,1},w1) ||
        !Tensor::from_data({2},{0,0},b1) ||
        !Tensor::from_data({2,2},{1,0,0,1},w2) ||
        !Tensor::from_data({2},{0,0},b2) ||
        !Tensor::from_data({2},{1,0},input)) return 1;

    FeedForward network;
    if (!FeedForward::create(w1,b1,w2,b2,network) ||
        network.input_features()!=2 || network.hidden_features()!=2 ||
        !network.forward(input,output) ||
        output.shape()!=std::vector<std::size_t>({2}) ||
        std::fabs(output.values()[0]-0.841192F)>1.0e-4F ||
        std::fabs(output.values()[1])>1.0e-6F) {
        std::fprintf(stderr,"FAIL: feed-forward vector pass\n");
        return 1;
    }

    Tensor bad;
    if (!Tensor::from_data({3,2},{1,0,0,1,1,1},bad)) return 1;
    if (!network.forward(bad,output) ||
        output.shape()!=std::vector<std::size_t>({3,2})) {
        std::fprintf(stderr,"FAIL: feed-forward batch pass\n");
        return 1;
    }
    std::puts("ALL BACHI M4.6 FEED-FORWARD TESTS PASSED.");
    return 0;
}
