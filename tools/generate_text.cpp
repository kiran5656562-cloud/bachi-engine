#include "bachi/inference.hpp"
#include <charconv>
#include <cstdint>
#include <limits>
#include <iostream>
#include <string_view>
namespace {
bool parse_size(std::string_view s,std::size_t& v){unsigned long long n=0;auto r=std::from_chars(s.data(),s.data()+s.size(),n);if(r.ec!=std::errc{}||r.ptr!=s.data()+s.size()||n==0||n>4096)return false;v=static_cast<std::size_t>(n);return true;}
bool parse_seed(std::string_view s,std::uint64_t& v){std::uint64_t n=0;auto r=std::from_chars(s.data(),s.data()+s.size(),n);if(r.ec!=std::errc{}||r.ptr!=s.data()+s.size())return false;v=n;return true;}
bool parse_float(std::string_view s,float& v){auto r=std::from_chars(s.data(),s.data()+s.size(),v);return r.ec==std::errc{}&&r.ptr==s.data()+s.size();}
}
int main(int argc,char** argv){
 if(argc<4||argc>7){std::cerr<<"Usage: bachi_generate <tokenizer.bpe> <model.bmdl> <prompt> [new_tokens=64] [temperature=0.8] [seed=12345]\n";return 2;}
 bachi::inference::GenerationConfig c;if((argc>4&&!parse_size(argv[4],c.max_new_tokens))||(argc>5&&!parse_float(argv[5],c.temperature))||(argc>6&&!parse_seed(argv[6],c.seed))){std::cerr<<"Invalid generation settings.\n";return 2;}
 bachi::inference::InferenceEngine engine;if(!engine.load(argv[1],argv[2])){std::cerr<<"Could not load tokenizer/model pair (format or vocabulary mismatch).\n";return 1;}
 std::string output;if(!engine.generate(argv[3],c,output)){std::cerr<<"Generation failed (check prompt and settings).\n";return 1;}std::cout<<output<<"\n";return 0;
}
