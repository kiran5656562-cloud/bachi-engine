#include "bachi/bpe.hpp"
#include "bachi/rnn.hpp"
#include <algorithm>
#include <charconv>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>
static bool number(std::string_view s,std::size_t& n,std::size_t max){std::uint64_t x=0;auto r=std::from_chars(s.data(),s.data()+s.size(),x);if(r.ec!=std::errc{}||r.ptr!=s.data()+s.size()||x==0||x>max)return false;n=static_cast<std::size_t>(x);return true;}
int main(int argc,char** argv){
 if(argc<4||argc>7){std::cerr<<"Usage: bachi_rnn_train corpus.txt tokenizer.bpe model.brnn [vocab=512] [hidden=32] [epochs=3]\n";return 2;}
 std::size_t vocab=512,hidden=32,epochs=3;
 if((argc>4&&!number(argv[4],vocab,8192))||(argc>5&&!number(argv[5],hidden,256))||(argc>6&&!number(argv[6],epochs,100))||vocab<256)return 2;
 std::ifstream in(argv[1],std::ios::binary|std::ios::ate);if(!in)return 1;auto n=in.tellg();if(n<=0||n>16*1024*1024)return 1;
 std::string corpus(static_cast<std::size_t>(n),'\0');in.seekg(0);in.read(corpus.data(),n);if(!in)return 1;
 bachi::tokenizer::BpeModel tok;if(!tok.train(corpus,vocab,2)||!tok.save_vocab(argv[2]))return 1;auto ids=tok.encode(corpus);if(ids.size()<2)return 1;
 bachi::training::TinyRnnModel model;if(!bachi::training::TinyRnnModel::create(tok.vocabulary_size(),hidden,0xBAC41ULL,model))return 1;
 for(std::size_t e=0;e<epochs;++e){double sum=0;std::size_t steps=0;for(std::size_t start=0;start+1<ids.size();){auto end=std::min(ids.size(),start+65);std::vector<std::size_t> seq(ids.begin()+static_cast<std::ptrdiff_t>(start),ids.begin()+static_cast<std::ptrdiff_t>(end));float loss=0;if(!model.train_step(seq,loss))return 1;sum+=loss;++steps;if(end==ids.size())break;start=end-1;}std::cout<<"epoch "<<e+1<<" loss "<<sum/steps<<" steps "<<steps<<"\n";}
 if(!model.save_weights(argv[3])) return 1;
 std::cout<<"RNN checkpoint saved; updates="<<model.training_steps()<<"\n";
 return 0;
}