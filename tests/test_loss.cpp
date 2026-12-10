#include "bachi/loss.hpp"
#include <cmath>
#include <cstdio>
#include <vector>
int main() {
 using bachi::nn::Tensor; using namespace bachi::training;
 Tensor logits,grad; float loss=-1.0F;
 if(!Tensor::from_data({2,3},{2,0,-1,0,2,-1},logits)||!softmax_cross_entropy(logits,{0,1},loss,grad)||!(loss>0)||grad.shape()!=std::vector<std::size_t>({2,3})) return 1;
 for(std::size_t r=0;r<2;++r) { double s=0; for(std::size_t c=0;c<3;++c)s+=grad.values()[r*3+c]; if(std::fabs(s)>1e-6)return 2; }
 const float prior=loss; if(softmax_cross_entropy(logits,{9,1},loss,grad)||loss!=prior)return 3;
 Tensor p,t,g; if(!Tensor::from_data({2},{1,3},p)||!Tensor::from_data({2},{0,1},t)||!mean_squared_error(p,t,loss,g)||std::fabs(loss-2.5F)>1e-6F||std::fabs(g.values()[0]-1)>1e-6F||std::fabs(g.values()[1]-2)>1e-6F)return 4;
 std::puts("ALL BACHI M5 LOSS TESTS PASSED."); return 0;
}
