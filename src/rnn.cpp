#include "bachi/rnn.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
namespace bachi::training {
namespace {
std::uint64_t rng_next(std::uint64_t& s){s^=s>>12U;s^=s<<25U;s^=s>>27U;return s*2685821657736338717ULL;}
float rand_weight(std::uint64_t& s,float scale){return static_cast<float>((static_cast<double>(rng_next(s)>>11U)/9007199254740992.0*2.0-1.0)*scale);}
void put32(std::string& s,std::uint32_t v){for(unsigned i=0;i<4;++i)s.push_back(static_cast<char>(v>>(8U*i)));}
void put64(std::string& s,std::uint64_t v){for(unsigned i=0;i<8;++i)s.push_back(static_cast<char>(v>>(8U*i)));}
bool get32(const std::string& s,std::size_t& p,std::uint32_t& v){if(p>s.size()||s.size()-p<4)return false;v=0;for(unsigned i=0;i<4;++i)v|=static_cast<std::uint32_t>(static_cast<unsigned char>(s[p++]))<<(8U*i);return true;}
bool get64(const std::string& s,std::size_t& p,std::uint64_t& v){if(p>s.size()||s.size()-p<8)return false;v=0;for(unsigned i=0;i<8;++i)v|=static_cast<std::uint64_t>(static_cast<unsigned char>(s[p++]))<<(8U*i);return true;}
std::uint32_t crc32(const std::string& s){std::uint32_t c=0xffffffffU;for(unsigned char b:s){c^=b;for(int i=0;i<8;++i)c=(c>>1U)^(0xedb88320U&(0U-(c&1U)));}return ~c;}
void putfloat(std::string& s,float f){std::uint32_t b=0;std::memcpy(&b,&f,4);put32(s,b);}
bool getfloat(const std::string& s,std::size_t& p,float& f){std::uint32_t b=0;if(!get32(s,p,b))return false;std::memcpy(&f,&b,4);return std::isfinite(f);}
bool make_optimizer(AdamW& o,float decay){return AdamW::create(0.002F,0.9F,0.999F,1.0e-8F,decay,o);}
constexpr std::size_t kMaxBytes=64U*1024U*1024U;
}
bool TinyRnnModel::create(std::size_t vocab,std::size_t hidden,std::uint64_t seed,TinyRnnModel& output){
 if(vocab<2||vocab>8192||hidden==0||hidden>512||vocab>Tensor::kMaxElements/hidden||hidden>Tensor::kMaxElements/hidden)return false;
 if(seed==0)seed=0x9e3779b97f4a7c15ULL;
 const float emb_scale=1.0F/std::sqrt(static_cast<float>(hidden));
 const float rec_scale=1.0F/std::sqrt(static_cast<float>(hidden));
 const float out_scale=1.0F/std::sqrt(static_cast<float>(hidden));
 std::vector<float> e(vocab*hidden),r(hidden*hidden),hb(hidden,0.0F),ow(vocab*hidden),ob(vocab,0.0F);
 for(float& x:e)x=rand_weight(seed,emb_scale);
 for(float& x:r)x=rand_weight(seed,rec_scale);
 for(float& x:ow)x=rand_weight(seed,out_scale);
 TinyRnnModel m;
 if(!Tensor::from_data({vocab,hidden},e,m.embeddings_)||!Tensor::from_data({hidden,hidden},r,m.recurrent_weights_)||
    !Tensor::from_data({hidden},hb,m.hidden_bias_)||!Tensor::from_data({vocab,hidden},ow,m.output_weights_)||
    !Tensor::from_data({vocab},ob,m.output_bias_)||!make_optimizer(m.embedding_optimizer_,0.01F)||
    !make_optimizer(m.recurrent_optimizer_,0.01F)||!make_optimizer(m.hidden_bias_optimizer_,0.0F)||
    !make_optimizer(m.output_optimizer_,0.01F)||!make_optimizer(m.output_bias_optimizer_,0.0F))return false;
 m.vocabulary_size_=vocab;m.hidden_size_=hidden;output=std::move(m);return true;
}
bool TinyRnnModel::train_step(const std::vector<std::size_t>& seq,float& loss){
 if(vocabulary_size_<2||hidden_size_==0||seq.size()<2||seq.size()>257||training_steps_==std::numeric_limits<std::size_t>::max())return false;
 const std::size_t steps=seq.size()-1,h=hidden_size_,v=vocabulary_size_;
 for(auto id:seq)if(id>=v)return false;
 std::vector<float> states((steps+1)*h,0.0F),pre(steps*h,0.0F),logits(steps*v,0.0F);
 for(std::size_t t=0;t<steps;++t){
  for(std::size_t j=0;j<h;++j){
   double z=hidden_bias_.values()[j]+embeddings_.values()[seq[t]*h+j];
   for(std::size_t k=0;k<h;++k)z+=static_cast<double>(recurrent_weights_.values()[j*h+k])*states[t*h+k];
   if(!std::isfinite(z)||std::fabs(z)>30.0)return false;
   pre[t*h+j]=static_cast<float>(z);states[(t+1)*h+j]=std::tanh(static_cast<float>(z));
  }
  for(std::size_t c=0;c<v;++c){double z=output_bias_.values()[c];for(std::size_t j=0;j<h;++j)z+=static_cast<double>(output_weights_.values()[c*h+j])*states[(t+1)*h+j];if(!std::isfinite(z)||std::fabs(z)>1.0e30)return false;logits[t*v+c]=static_cast<float>(z);}
 }
 std::vector<float> ge(v*h,0.0F),gr(h*h,0.0F),ghb(h,0.0F),go(v*h,0.0F),gob(v,0.0F),dh_next(h,0.0F);
 double total_loss=0.0;
 for(std::size_t t=0;t<steps;++t){
  const std::size_t off=t*v;float mx=*std::max_element(logits.begin()+static_cast<std::ptrdiff_t>(off),logits.begin()+static_cast<std::ptrdiff_t>(off+v));
  double denom=0.0;for(std::size_t c=0;c<v;++c)denom+=std::exp(static_cast<double>(logits[off+c]-mx));
  if(!(denom>0.0)||!std::isfinite(denom))return false;
  total_loss+=static_cast<double>(mx)+std::log(denom)-logits[off+seq[t+1]];
  for(std::size_t c=0;c<v;++c){const float g=static_cast<float>((std::exp(static_cast<double>(logits[off+c]-mx))/denom-(c==seq[t+1]?1.0:0.0))/static_cast<double>(steps));gob[c]+=g;for(std::size_t j=0;j<h;++j)go[c*h+j]+=g*states[(t+1)*h+j];}
 }
 for(std::size_t rev=steps;rev>0;--rev){
  const std::size_t t=rev-1;
  std::vector<float> dh(dh_next);
  for(std::size_t j=0;j<h;++j)for(std::size_t c=0;c<v;++c)dh[j]+=output_weights_.values()[c*h+j]*static_cast<float>((std::exp(static_cast<double>(logits[t*v+c]-*std::max_element(logits.begin()+static_cast<std::ptrdiff_t>(t*v),logits.begin()+static_cast<std::ptrdiff_t>((t+1)*v))))/0.0));
  // Recompute the softmax gradient for this position and add its output-path gradient.
  float mx=*std::max_element(logits.begin()+static_cast<std::ptrdiff_t>(t*v),logits.begin()+static_cast<std::ptrdiff_t>((t+1)*v));
  double denom=0.0;for(std::size_t c=0;c<v;++c)denom+=std::exp(static_cast<double>(logits[t*v+c]-mx));
  std::fill(dh.begin(),dh.end(),0.0F);
  for(std::size_t c=0;c<v;++c){const float g=static_cast<float>((std::exp(static_cast<double>(logits[t*v+c]-mx))/denom-(c==seq[t+1]?1.0:0.0))/static_cast<double>(steps));for(std::size_t j=0;j<h;++j)dh[j]+=output_weights_.values()[c*h+j]*g;}
  for(std::size_t j=0;j<h;++j){const float a=states[(t+1)*h+j];const float dz=(dh[j]+dh_next[j])*(1.0F-a*a);ghb[j]+=dz;ge[seq[t]*h+j]+=dz;for(std::size_t k=0;k<h;++k)gr[j*h+k]+=dz*states[t*h+k];}
  std::fill(dh_next.begin(),dh_next.end(),0.0F);
  for(std::size_t k=0;k<h;++k)for(std::size_t j=0;j<h;++j)dh_next[k]+=recurrent_weights_.values()[j*h+k]*(dh[j]+(dh_next[j]))*(1.0F-states[(t+1)*h+j]*states[(t+1)*h+j]);
 }
 const double mean=total_loss/static_cast<double>(steps);if(!std::isfinite(mean)||mean>1.0e30)return false;
 // Global gradient clipping keeps recurrent training stable on small CPU experiments.
 double norm2=0.0;for(const auto* g:{&ge,&gr,&ghb,&go,&gob})for(float x:*g)norm2+=static_cast<double>(x)*x;
 if(!std::isfinite(norm2))return false;const float scale=norm2>1.0?static_cast<float>(1.0/std::sqrt(norm2)):1.0F;
 auto clip=[scale](std::vector<float>& a){for(float& x:a)x*=scale;};clip(ge);clip(gr);clip(ghb);clip(go);clip(gob);
 Tensor te,tr,th,tow,tob;
 if(!Tensor::from_data({v,h},ge,te)||!Tensor::from_data({h,h},gr,tr)||!Tensor::from_data({h},ghb,th)||!Tensor::from_data({v,h},go,tow)||!Tensor::from_data({v},gob,tob))return false;
 TinyRnnModel candidate=*this;
 if(!candidate.embedding_optimizer_.step(candidate.embeddings_,te)||!candidate.recurrent_optimizer_.step(candidate.recurrent_weights_,tr)||
    !candidate.hidden_bias_optimizer_.step(candidate.hidden_bias_,th)||!candidate.output_optimizer_.step(candidate.output_weights_,tow)||
    !candidate.output_bias_optimizer_.step(candidate.output_bias_,tob))return false;
 ++candidate.training_steps_;*this=std::move(candidate);loss=static_cast<float>(mean);return true;
}
bool TinyRnnModel::predict_next(const std::vector<std::size_t>& context,std::vector<float>& logits)const{
 if(context.empty()||context.size()>4096||vocabulary_size_<2||hidden_size_==0)return false;
 const std::size_t h=hidden_size_,v=vocabulary_size_;std::vector<float> state(h,0.0F);
 for(std::size_t id:context){if(id>=v)return false;std::vector<float> next(h);for(std::size_t j=0;j<h;++j){double z=hidden_bias_.values()[j]+embeddings_.values()[id*h+j];for(std::size_t k=0;k<h;++k)z+=static_cast<double>(recurrent_weights_.values()[j*h+k])*state[k];if(!std::isfinite(z)||std::fabs(z)>30.0)return false;next[j]=std::tanh(static_cast<float>(z));}state.swap(next);}
 std::vector<float> result(v);for(std::size_t c=0;c<v;++c){double z=output_bias_.values()[c];for(std::size_t j=0;j<h;++j)z+=static_cast<double>(output_weights_.values()[c*h+j])*state[j];if(!std::isfinite(z)||std::fabs(z)>1.0e30)return false;result[c]=static_cast<float>(z);}logits.swap(result);return true;
}
bool TinyRnnModel::save_weights(const std::filesystem::path& path)const{
 if(vocabulary_size_<2||hidden_size_==0)return false;std::string d("BCHRNN1\0",8);put32(d,1);put64(d,vocabulary_size_);put64(d,hidden_size_);
 for(const Tensor* t:{&embeddings_,&recurrent_weights_,&hidden_bias_,&output_weights_,&output_bias_})for(float x:t->values())putfloat(d,x);
 put32(d,crc32(d));if(d.size()>kMaxBytes)return false;const auto tmp=path.string()+".tmp";std::ofstream f(tmp,std::ios::binary|std::ios::trunc);if(!f)return false;f.write(d.data(),static_cast<std::streamsize>(d.size()));f.close();if(!f){std::remove(tmp.c_str());return false;}std::error_code ec;std::filesystem::rename(tmp,path,ec);if(ec){std::filesystem::remove(tmp);return false;}return true;
}
bool TinyRnnModel::load_weights(const std::filesystem::path& path){
 std::ifstream f(path,std::ios::binary|std::ios::ate);if(!f)return false;auto n=f.tellg();if(n<32||static_cast<std::uint64_t>(n)>kMaxBytes)return false;std::string d(static_cast<std::size_t>(n),'\0');f.seekg(0);f.read(d.data(),n);if(!f||d.compare(0,8,std::string("BCHRNN1\0",8))!=0)return false;
 std::size_t p=8;std::uint32_t ver=0,crc=0;std::uint64_t v=0,h=0;if(!get32(d,p,ver)||!get64(d,p,v)||!get64(d,p,h)||ver!=1||v<2||v>8192||h==0||h>512||v>Tensor::kMaxElements/h||h>Tensor::kMaxElements/h)return false;
 const std::uint64_t count=2*v*h+h*h+h+v;const std::uint64_t expected=8+4+8+8+count*4+4;if(expected!=d.size())return false;std::size_t cp=d.size()-4,crp=cp;if(!get32(d,crp,crc)||crc!=crc32(d.substr(0,cp)))return false;
 auto readvec=[&](std::size_t count,std::vector<float>& a){a.resize(count);for(float& x:a)if(!getfloat(d,p,x))return false;return true;};
 std::vector<float> e,r,hb,ow,ob;if(!readvec(v*h,e)||!readvec(h*h,r)||!readvec(h,hb)||!readvec(v*h,ow)||!readvec(v,ob))return false;
 TinyRnnModel m;if(!Tensor::from_data({static_cast<std::size_t>(v),static_cast<std::size_t>(h)},e,m.embeddings_)||!Tensor::from_data({static_cast<std::size_t>(h),static_cast<std::size_t>(h)},r,m.recurrent_weights_)||!Tensor::from_data({static_cast<std::size_t>(h)},hb,m.hidden_bias_)||!Tensor::from_data({static_cast<std::size_t>(v),static_cast<std::size_t>(h)},ow,m.output_weights_)||!Tensor::from_data({static_cast<std::size_t>(v)},ob,m.output_bias_)||!make_optimizer(m.embedding_optimizer_,0.01F)||!make_optimizer(m.recurrent_optimizer_,0.01F)||!make_optimizer(m.hidden_bias_optimizer_,0.0F)||!make_optimizer(m.output_optimizer_,0.01F)||!make_optimizer(m.output_bias_optimizer_,0.0F))return false;
 m.vocabulary_size_=static_cast<std::size_t>(v);m.hidden_size_=static_cast<std::size_t>(h);*this=std::move(m);return true;
}
std::size_t TinyRnnModel::vocabulary_size()const noexcept{return vocabulary_size_;}
std::size_t TinyRnnModel::hidden_size()const noexcept{return hidden_size_;}
std::size_t TinyRnnModel::training_steps()const noexcept{return training_steps_;}
}
