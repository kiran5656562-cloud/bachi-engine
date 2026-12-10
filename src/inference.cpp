#include "bachi/inference.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>
#include <vector>
namespace bachi::inference {
namespace {
std::uint64_t random_next(std::uint64_t& s) noexcept { s^=s>>12U;s^=s<<25U;s^=s>>27U;return s*2685821657736338717ULL; }
double random_unit(std::uint64_t& s) noexcept { return static_cast<double>(random_next(s)>>11U)*(1.0/9007199254740992.0); }
bool valid_config(const GenerationConfig& c,std::size_t v) noexcept {
 return c.max_new_tokens>0&&c.max_new_tokens<=4096&&std::isfinite(c.temperature)&&c.temperature>=0.0F&&c.temperature<=5.0F&&(c.top_k==0||(c.top_k>=1&&c.top_k<=v))&&std::isfinite(c.top_p)&&c.top_p>0.0F&&c.top_p<=1.0F&&std::isfinite(c.repetition_penalty)&&c.repetition_penalty>=1.0F&&c.repetition_penalty<=4.0F;
}
bool choose_token(std::vector<float>& logits,const std::vector<std::size_t>& history,const GenerationConfig& c,std::uint64_t& rng,std::size_t& selected) {
 if(logits.empty())return false;
 if(c.repetition_penalty>1.0F){std::vector<unsigned char> seen(logits.size(),0);for(std::size_t id:history)if(id<seen.size())seen[id]=1;for(std::size_t i=0;i<logits.size();++i)if(seen[i])logits[i]=logits[i]>=0.0F?logits[i]/c.repetition_penalty:logits[i]*c.repetition_penalty;}
 if(c.temperature==0.0F){selected=static_cast<std::size_t>(std::distance(logits.begin(),std::max_element(logits.begin(),logits.end())));return true;}
 for(float& x:logits){x/=c.temperature;if(!std::isfinite(x))return false;}
 std::vector<std::size_t> order(logits.size());std::iota(order.begin(),order.end(),0U);
 const std::size_t limit=c.top_k==0?order.size():c.top_k;
 std::partial_sort(order.begin(),order.begin()+static_cast<std::ptrdiff_t>(limit),order.end(),[&](std::size_t a,std::size_t b){return logits[a]>logits[b]||(logits[a]==logits[b]&&a<b);});
 if(c.top_k!=0&&order.size()>c.top_k)order.resize(c.top_k);
 const float maximum=logits[order.front()];std::vector<double> p(order.size());double total=0.0;
 for(std::size_t i=0;i<order.size();++i){p[i]=std::exp(static_cast<double>(logits[order[i]]-maximum));total+=p[i];}
 if(!std::isfinite(total)||total<=0.0)return false;
 for(double& x:p)x/=total;
 if(c.top_p<1.0F&&order.size()>1){double sum=0.0;std::size_t keep=0;do{sum+=p[keep];++keep;}while(keep<p.size()&&sum<c.top_p);order.resize(keep);p.resize(keep);double retained=std::accumulate(p.begin(),p.end(),0.0);if(retained<=0.0||!std::isfinite(retained))return false;for(double& x:p)x/=retained;}
 const double draw=random_unit(rng);double cumulative=0.0;
 for(std::size_t i=0;i<p.size();++i){cumulative+=p[i];if(draw<cumulative||i+1==p.size()){selected=order[i];return true;}}
 return false;
}
}
bool InferenceEngine::load(const std::filesystem::path& vp,const std::filesystem::path& mp) {
 tokenizer::BpeModel t;training::TinyBigramModel m;
 if(!t.load_vocab(vp)||!m.load_weights(mp)||t.vocabulary_size()!=m.vocabulary_size())return false;
 tokenizer_=std::move(t);model_=std::move(m);loaded_=true;return true;
}
bool InferenceEngine::generate(const std::string& prompt,const GenerationConfig& c,std::string& output) const {
 if(!loaded_||prompt.empty()||!valid_config(c,model_.vocabulary_size()))return false;
 const auto encoded=tokenizer_.encode(prompt);if(encoded.empty()||encoded.size()>4096)return false;
 std::vector<std::size_t> history(encoded.begin(),encoded.end());std::uint64_t rng=c.seed==0?0x9e3779b97f4a7c15ULL:c.seed;
 for(std::size_t i=0;i<c.max_new_tokens;++i){std::vector<float> logits;if(!model_.predict_next(history.back(),logits))return false;std::size_t next=0;if(!choose_token(logits,history,c,rng,next)||next>=model_.vocabulary_size())return false;history.push_back(next);}
 std::vector<tokenizer::TokenId> ids;ids.reserve(history.size()-encoded.size());for(std::size_t i=encoded.size();i<history.size();++i)ids.push_back(static_cast<tokenizer::TokenId>(history[i]));
 std::string suffix;if(!tokenizer_.decode(ids,suffix))return false;std::string result=prompt+suffix;output.swap(result);return true;
}
bool InferenceEngine::loaded()const noexcept{return loaded_;}
std::size_t InferenceEngine::vocabulary_size()const noexcept{return loaded_?model_.vocabulary_size():0;}
}
