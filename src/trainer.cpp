#include "bachi/trainer.hpp"
#include "bachi/gradients.hpp"
#include "bachi/loss.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <system_error>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
namespace bachi::training {
namespace {
std::uint64_t next_random(std::uint64_t& state) {
 state^=state>>12U; state^=state<<25U; state^=state>>27U;
 return state*2685821657736338717ULL;
}
float random_weight(std::uint64_t& state,float scale) {
 const double unit=static_cast<double>(next_random(state)>>11U)*(1.0/9007199254740992.0);
 return static_cast<float>((unit*2.0-1.0)*scale);
}
void append_u32(std::string& s,std::uint32_t v) { for(unsigned i=0;i<4;++i)s.push_back(static_cast<char>((v>>(i*8U))&255U)); }
void append_u64(std::string& s,std::uint64_t v) { for(unsigned i=0;i<8;++i)s.push_back(static_cast<char>((v>>(i*8U))&255U)); }
bool read_u32(const std::string& s,std::size_t& p,std::uint32_t& v) { if(p>s.size()||s.size()-p<4)return false; v=0; for(unsigned i=0;i<4;++i)v|=static_cast<std::uint32_t>(static_cast<unsigned char>(s[p++]))<<(i*8U); return true; }
bool read_u64(const std::string& s,std::size_t& p,std::uint64_t& v) { if(p>s.size()||s.size()-p<8)return false; v=0; for(unsigned i=0;i<8;++i)v|=static_cast<std::uint64_t>(static_cast<unsigned char>(s[p++]))<<(i*8U); return true; }
std::uint32_t crc32(const std::string& s) { std::uint32_t c=0xffffffffU; for(unsigned char b:s){c^=b;for(int i=0;i<8;++i)c=(c>>1U)^(0xedb88320U&(0U-(c&1U)));}return ~c; }
void append_float(std::string& s,float f) { std::uint32_t bits=0; std::memcpy(&bits,&f,sizeof(bits)); append_u32(s,bits); }
bool read_float(const std::string& s,std::size_t& p,float& f) { std::uint32_t bits=0;if(!read_u32(s,p,bits))return false;std::memcpy(&f,&bits,sizeof(f));return std::isfinite(f); }
constexpr std::size_t kMaxCheckpointBytes=64U*1024U*1024U;
}
bool TinyBigramModel::create(std::size_t vocab,std::size_t hidden,std::uint64_t seed,TinyBigramModel& output) {
 if(vocab<2||vocab>65536||hidden==0||hidden>4096||vocab>Tensor::kMaxElements/hidden)return false;
 if(seed==0)seed=0x9e3779b97f4a7c15ULL;
 const float scale=std::sqrt(2.0F/static_cast<float>(hidden+vocab));
 std::vector<float> e(vocab*hidden),w(vocab*hidden),b(vocab,0.0F);
 for(float& x:e)x=random_weight(seed,scale);
 for(float& x:w)x=random_weight(seed,scale);
 TinyBigramModel candidate;
 if(!Tensor::from_data({vocab,hidden},e,candidate.embeddings_)||
    !Tensor::from_data({vocab,hidden},w,candidate.output_weights_)||
    !Tensor::from_data({vocab},b,candidate.output_bias_)||
    !AdamW::create(0.003F,0.9F,0.999F,1.0e-8F,0.01F,candidate.embedding_optimizer_)||
    !AdamW::create(0.003F,0.9F,0.999F,1.0e-8F,0.01F,candidate.weight_optimizer_)||
    !AdamW::create(0.003F,0.9F,0.999F,1.0e-8F,0.0F,candidate.bias_optimizer_))return false;
 candidate.vocabulary_size_=vocab;candidate.hidden_size_=hidden;output=std::move(candidate);return true;
}
bool TinyBigramModel::train_step(const std::vector<std::size_t>& sequence,float& loss) {
 if(vocabulary_size_<2||hidden_size_==0||sequence.size()<2||sequence.size()>4097||
    training_steps_==std::numeric_limits<std::size_t>::max())return false;
 const std::size_t batch=sequence.size()-1;
 if(batch>Tensor::kMaxElements/vocabulary_size_)return false;
 std::vector<std::size_t> inputs(sequence.begin(),sequence.end()-1),labels(sequence.begin()+1,sequence.end());
 for(std::size_t id:sequence)if(id>=vocabulary_size_)return false;
 std::vector<float> logits(batch*vocabulary_size_,0.0F);
 for(std::size_t r=0;r<batch;++r) {
  const std::size_t id=inputs[r];
  for(std::size_t c=0;c<vocabulary_size_;++c) {
   double sum=output_bias_.values()[c];
   for(std::size_t h=0;h<hidden_size_;++h)
    sum+=static_cast<double>(embeddings_.values()[id*hidden_size_+h])*output_weights_.values()[c*hidden_size_+h];
   if(!std::isfinite(sum)||std::fabs(sum)>1.0e30)return false;
   logits[r*vocabulary_size_+c]=static_cast<float>(sum);
  }
 }
 Tensor logits_tensor,grad_logits;
 if(!Tensor::from_data({batch,vocabulary_size_},logits,logits_tensor))return false;
 float candidate_loss=0.0F;
 if(!softmax_cross_entropy(logits_tensor,labels,candidate_loss,grad_logits))return false;
 std::vector<float> grad_w(vocabulary_size_*hidden_size_,0.0F),grad_b(vocabulary_size_,0.0F),grad_e(batch*hidden_size_,0.0F);
 for(std::size_t r=0;r<batch;++r) {
  const std::size_t id=inputs[r];
  for(std::size_t c=0;c<vocabulary_size_;++c) {
   const float g=grad_logits.values()[r*vocabulary_size_+c];grad_b[c]+=g;
   for(std::size_t h=0;h<hidden_size_;++h) {
    grad_w[c*hidden_size_+h]+=g*embeddings_.values()[id*hidden_size_+h];
    grad_e[r*hidden_size_+h]+=g*output_weights_.values()[c*hidden_size_+h];
   }
  }
 }
 Tensor ge,gw,gb;
 if(!Tensor::from_data({batch,hidden_size_},grad_e,ge)||
    !Tensor::from_data({vocabulary_size_,hidden_size_},grad_w,gw)||
    !Tensor::from_data({vocabulary_size_},grad_b,gb))return false;
 Tensor gtable;
 if(!embedding_backward(inputs,ge,vocabulary_size_,gtable))return false;
 TinyBigramModel candidate=*this;
 if(!candidate.embedding_optimizer_.step(candidate.embeddings_,gtable)||
    !candidate.weight_optimizer_.step(candidate.output_weights_,gw)||
    !candidate.bias_optimizer_.step(candidate.output_bias_,gb))return false;
 ++candidate.training_steps_;*this=std::move(candidate);loss=candidate_loss;return true;
}
bool TinyBigramModel::predict_next(std::size_t id,std::vector<float>& logits) const {
 if(id>=vocabulary_size_||vocabulary_size_==0||hidden_size_==0)return false;
 std::vector<float> result(vocabulary_size_);
 for(std::size_t c=0;c<vocabulary_size_;++c) {
  double sum=output_bias_.values()[c];
  for(std::size_t h=0;h<hidden_size_;++h)sum+=static_cast<double>(embeddings_.values()[id*hidden_size_+h])*output_weights_.values()[c*hidden_size_+h];
  if(!std::isfinite(sum)||std::fabs(sum)>1.0e30) return false;
  result[c]=static_cast<float>(sum);
 }
 logits.swap(result);return true;
}
bool TinyBigramModel::save_weights(const std::filesystem::path& path) const {
 if(vocabulary_size_<2||hidden_size_==0||embeddings_.empty()||output_weights_.empty()||output_bias_.empty())return false;
 std::string data("BCHBIG1\0",8);append_u32(data,1);append_u64(data,vocabulary_size_);append_u64(data,hidden_size_);
 for(float x:embeddings_.values())append_float(data,x);
 for(float x:output_weights_.values())append_float(data,x);
 for(float x:output_bias_.values())append_float(data,x);
 append_u32(data,crc32(data));if(data.size()>kMaxCheckpointBytes)return false;
 const auto temp=path.string()+".tmp";std::ofstream f(temp,std::ios::binary|std::ios::trunc);if(!f)return false;
 f.write(data.data(),static_cast<std::streamsize>(data.size()));f.close();if(!f){std::remove(temp.c_str());return false;}
 std::error_code ec;std::filesystem::rename(temp,path,ec);if(ec){std::filesystem::remove(temp);return false;}return true;
}
bool TinyBigramModel::load_weights(const std::filesystem::path& path) {
 std::ifstream f(path,std::ios::binary|std::ios::ate);if(!f)return false;const auto n=f.tellg();
 if(n<28||static_cast<std::uint64_t>(n)>kMaxCheckpointBytes)return false;
 std::string data(static_cast<std::size_t>(n),'\0');f.seekg(0);f.read(data.data(),n);if(!f||data.compare(0,8,std::string("BCHBIG1\0",8))!=0)return false;
 std::size_t p=8;std::uint32_t version=0,stored=0;std::uint64_t vocab=0,hidden=0;
 if(!read_u32(data,p,version)||!read_u64(data,p,vocab)||!read_u64(data,p,hidden)||version!=1||vocab<2||vocab>65536||hidden==0||hidden>4096||vocab>Tensor::kMaxElements/hidden)return false;
 const std::uint64_t count=2*vocab*hidden+vocab;const std::uint64_t expected=8+4+8+8+count*4+4;
 if(expected!=data.size()) return false;
 std::size_t crcpos=data.size()-4,readpos=crcpos;
 if(!read_u32(data,readpos,stored)||stored!=crc32(data.substr(0,crcpos)))return false;
 std::vector<float> e(vocab*hidden),w(vocab*hidden),b(vocab);
 for(float& x:e)if(!read_float(data,p,x))return false;
 for(float& x:w)if(!read_float(data,p,x))return false;
 for(float& x:b)if(!read_float(data,p,x))return false;
 TinyBigramModel candidate;
 if(!Tensor::from_data({static_cast<std::size_t>(vocab),static_cast<std::size_t>(hidden)},e,candidate.embeddings_)||
    !Tensor::from_data({static_cast<std::size_t>(vocab),static_cast<std::size_t>(hidden)},w,candidate.output_weights_)||
    !Tensor::from_data({static_cast<std::size_t>(vocab)},b,candidate.output_bias_)||
    !AdamW::create(0.003F,0.9F,0.999F,1.0e-8F,0.01F,candidate.embedding_optimizer_)||
    !AdamW::create(0.003F,0.9F,0.999F,1.0e-8F,0.01F,candidate.weight_optimizer_)||
    !AdamW::create(0.003F,0.9F,0.999F,1.0e-8F,0.0F,candidate.bias_optimizer_))return false;
 candidate.vocabulary_size_=static_cast<std::size_t>(vocab);candidate.hidden_size_=static_cast<std::size_t>(hidden);*this=std::move(candidate);return true;
}
std::size_t TinyBigramModel::vocabulary_size()const noexcept{return vocabulary_size_;}
std::size_t TinyBigramModel::hidden_size()const noexcept{return hidden_size_;}
std::size_t TinyBigramModel::training_steps()const noexcept{return training_steps_;}
const Tensor& TinyBigramModel::embeddings()const noexcept{return embeddings_;}
const Tensor& TinyBigramModel::output_weights()const noexcept{return output_weights_;}
const Tensor& TinyBigramModel::output_bias()const noexcept{return output_bias_;}
}
