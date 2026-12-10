#include "bachi/loss.hpp"
#include <algorithm>
#include <cmath>
#include <vector>
#include <utility>
namespace bachi::training {
bool softmax_cross_entropy(const Tensor& logits, const std::vector<std::size_t>& labels, float& loss, Tensor& gradient) {
 if (logits.empty() || logits.shape().size()!=2 || logits.shape()[0]!=labels.size() || logits.shape()[1]<2) return false;
 const std::size_t batch=logits.shape()[0], classes=logits.shape()[1];
 std::vector<float> values(logits.size(),0.0F); double total=0.0;
 for(std::size_t row=0;row<batch;++row) {
  if(labels[row]>=classes) return false;
  const std::size_t off=row*classes;
  auto begin=logits.values().begin()+static_cast<std::ptrdiff_t>(off);
  const float maximum=*std::max_element(begin,begin+static_cast<std::ptrdiff_t>(classes));
  double denom=0.0;
  for(std::size_t c=0;c<classes;++c) denom+=std::exp(static_cast<double>(logits.values()[off+c]-maximum));
  if(!(denom>0.0)||!std::isfinite(denom)) return false;
  total+=static_cast<double>(maximum)+std::log(denom)-logits.values()[off+labels[row]];
  for(std::size_t c=0;c<classes;++c) {
   const double p=std::exp(static_cast<double>(logits.values()[off+c]-maximum))/denom;
   values[off+c]=static_cast<float>((p-(c==labels[row]?1.0:0.0))/static_cast<double>(batch));
  }
 }
 const double mean=total/static_cast<double>(batch);
 if(!std::isfinite(mean)||mean>1.0e30) return false;
 Tensor candidate; if(!Tensor::from_data(logits.shape(),values,candidate)) return false;
 loss=static_cast<float>(mean); gradient=std::move(candidate); return true;
}
bool mean_squared_error(const Tensor& prediction,const Tensor& target,float& loss,Tensor& gradient) {
 if(prediction.empty()||prediction.shape()!=target.shape()) return false;
 std::vector<float> values(prediction.size()); double sum=0.0;
 const double scale=2.0/static_cast<double>(prediction.size());
 for(std::size_t i=0;i<prediction.size();++i) {
  const double d=static_cast<double>(prediction.values()[i])-target.values()[i];
  sum+=d*d; values[i]=static_cast<float>(scale*d);
 }
 const double mean=sum/static_cast<double>(prediction.size());
 if(!std::isfinite(mean)||mean>1.0e30) return false;
 Tensor candidate; if(!Tensor::from_data(prediction.shape(),values,candidate)) return false;
 loss=static_cast<float>(mean); gradient=std::move(candidate); return true;
}
}
