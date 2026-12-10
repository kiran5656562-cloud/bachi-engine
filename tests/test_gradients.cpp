#include "bachi/gradients.hpp"
#include <cstdio>
#include <vector>
int main() {
 using bachi::nn::Tensor; using namespace bachi::training;
 Tensor x,w,g,dx,dw,db;
 if(!Tensor::from_data({2,2},{1,2,3,4},x)||!Tensor::from_data({2,2},{1,0,0,1},w)||!Tensor::from_data({2,2},{1,2,3,4},g)||!linear_backward(x,g,w,dx,dw,db)||dx.values()!=g.values()||dw.values()!=std::vector<float>({10,14,14,20})||db.values()!=std::vector<float>({4,6}))return 1;
 Tensor table,lookup,gradtable;
 if(!Tensor::from_data({3,2},{1,2,3,4,5,6},table)||!embedding_lookup(table,{2,0,2},lookup)||lookup.values()!=std::vector<float>({5,6,1,2,5,6})||!Tensor::from_data({3,2},{1,1,2,2,3,3},g)||!embedding_backward({2,0,2},g,3,gradtable)||gradtable.values()!=std::vector<float>({2,2,0,0,4,4}))return 2;
 std::puts("ALL BACHI M5 GRADIENT TESTS PASSED."); return 0;
}
