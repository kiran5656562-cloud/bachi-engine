#include "bachi/bpe.hpp"
#include "bachi/rnn.hpp"
#include <algorithm>
#include <charconv>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>
int main(int argc,char** argv){
 if(argc<4||argc>5){std::cerr<<"Usage: bachi_rnn_generate tokenizer.bpe model.brnn prompt [new_tokens=64]\n";return 2;}
 std::size_t count=64;if(argc==5){std::uint64_t x=0;std::string_view s=argv[4];auto r=std::from_chars(s.data(),s.data()+s.size(),x);if(r.ec!=std::errc{}||r.ptr!=s.data()+s.size()||x==0||x>512)return 2;count=static_cast<std::size_t>(x);}
 bachi::tokenizer::BpeModel tok;if(!tok.load_vocab(argv[1]))return 1;bachi::training::TinyRnnModel model;if(!model.load_weights(argv[2])||model.vocabulary_size()!=tok.vocabulary_size())return 1;
 auto encoded=tok.encode(argv[3]);if(encoded.empty()||encoded.size()>4096)return 1;std::vector<std::size_t> ctx(encoded.begin(),encoded.end());std::vector<bachi::tokenizer::TokenId> out;
 for(std::size_t i=0;i<count;++i){std::vector<float> logits;if(!model.predict_next(ctx,logits))return 1;auto it=std::max_element(logits.begin(),logits.end());auto id=static_cast<std::size_t>(std::distance(logits.begin(),it));if(id>=model.vocabulary_size())return 1;ctx.push_back(id);out.push_back(static_cast<bachi::tokenizer::TokenId>(id));}
 std::string suffix;if(!tok.decode(out,suffix))return 1;std::cout<<argv[3]<<suffix<<"\n";return 0;
}