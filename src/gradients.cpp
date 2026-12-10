#include "bachi/gradients.hpp"
#include <cmath>
#include <utility>
#include <vector>
namespace bachi::training {
bool linear_backward(const Tensor& input,const Tensor& go,const Tensor& weights,Tensor& dx,Tensor& dw,Tensor& db) {
 if(input.empty()||weights.empty()||go.empty()||weights.shape().size()!=2) return false;
 const bool vec=input.shape().size()==1;
 if(!vec&&input.shape().size()!=2) return false;
 const std::size_t batch=vec?1:input.shape()[0], in=input.shape().back(), out=weights.shape()[0];
 if(in!=weights.shape()[1]||batch==0||go.shape()!=(vec?std::vector<std::size_t>{out}:std::vector<std::size_t>{batch,out})) return false;
 std::vector<float> vx(batch*in,0.0F),vw(out*in,0.0F),vb(out,0.0F);
 for(std::size_t b=0;b<batch;++b) for(std::size_t o=0;o<out;++o) {
  const float g=go.values()[b*out+o]; vb[o]+=g;
  for(std::size_t i=0;i<in;++i) { vw[o*in+i]+=g*input.values()[b*in+i]; vx[b*in+i]+=g*weights.values()[o*in+i]; }
 }
 for(float x:vx) if(!std::isfinite(x)) return false;
 for(float x:vw) if(!std::isfinite(x)) return false;
 for(float x:vb) if(!std::isfinite(x)) return false;
 Tensor a,b,c;
 if(!Tensor::from_data(vec?std::vector<std::size_t>{in}:std::vector<std::size_t>{batch,in},vx,a)||!Tensor::from_data({out,in},vw,b)||!Tensor::from_data({out},vb,c)) return false;
 dx=std::move(a); dw=std::move(b); db=std::move(c); return true;
}
bool embedding_lookup(const Tensor& table,const std::vector<std::size_t>& ids,Tensor& output) {
 if(table.empty()||table.shape().size()!=2||ids.empty()||ids.size()>Tensor::kMaxElements/table.shape()[1]) return false;
 const std::size_t vocab=table.shape()[0],width=table.shape()[1]; std::vector<float> v(ids.size()*width);
 for(std::size_t r=0;r<ids.size();++r) { if(ids[r]>=vocab) return false; for(std::size_t c=0;c<width;++c) v[r*width+c]=table.values()[ids[r]*width+c]; }
 return Tensor::from_data({ids.size(),width},v,output);
}
bool embedding_backward(const std::vector<std::size_t>& ids,const Tensor& go,std::size_t vocab,Tensor& grad) {
 if(ids.empty()||go.empty()||go.shape().size()!=2||go.shape()[0]!=ids.size()||vocab==0||vocab>Tensor::kMaxElements/go.shape()[1]) return false;
 const std::size_t width=go.shape()[1]; std::vector<float> v(vocab*width,0.0F);
 for(std::size_t r=0;r<ids.size();++r) { if(ids[r]>=vocab) return false; for(std::size_t c=0;c<width;++c) v[ids[r]*width+c]+=go.values()[r*width+c]; }
 return Tensor::from_data({vocab,width},v,grad);
}
}
