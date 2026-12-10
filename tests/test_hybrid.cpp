#include "bachi/hybrid.hpp"
#include <cmath>
#include <cstdio>
#include <vector>
int main() {
 using bachi::nn::Tensor;using bachi::nn::hybrid_sequence_mixer;
 Tensor q,k,v,rq,rk,rv,decay,beta,state,out;
 if(!Tensor::from_data({2,1,2},{1,0,0,1},q)||
    !Tensor::from_data({2,1,2},{1,0,0,1},k)||
    !Tensor::from_data({2,1,2},{1,2,3,4},v)||
    !Tensor::from_data({2,2},{1,0,0,1},rq)||
    !Tensor::from_data({2,2},{1,0,0,1},rk)||
    !Tensor::from_data({2,2},{1,1,1,1},rv)||
    !Tensor::from_data({2},{1,1},decay)||
    !Tensor::from_data({2},{1,1},beta)||
    !Tensor::from_data({2,2},{0,0,0,0},state)||
    !hybrid_sequence_mixer(q,k,v,rq,rk,rv,decay,beta,state,out,0,0)||
    out.shape()!=std::vector<std::size_t>({2,2})) {
  std::fprintf(stderr,"FAIL: hybrid sequence mixer forward\n");return 1;
 }
 for(float x:out.values())if(!std::isfinite(x))return 2;
 std::puts("ALL BACHI M4 HYBRID MIXER TESTS PASSED.");return 0;
}
