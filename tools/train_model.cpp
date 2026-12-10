#include "bachi/bpe.hpp"
#include "bachi/trainer.hpp"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

namespace {
constexpr std::size_t kMaximumCorpusBytes=16U*1024U*1024U;
bool parse_size(std::string_view text,std::size_t& value,std::size_t maximum) {
 std::uint64_t parsed=0;
 const auto result=std::from_chars(text.data(),text.data()+text.size(),parsed);
 if(result.ec!=std::errc{}||result.ptr!=text.data()+text.size()||parsed>maximum)return false;
 value=static_cast<std::size_t>(parsed);return true;
}
}
int main(int argc,char** argv) {
 if(argc<4||argc>7) {
  std::cerr<<"Usage: bachi_train <corpus.txt> <tokenizer.bpe> <model.bmdl> [vocab=512] [hidden=32] [epochs=3]\n";
  return 2;
 }
 std::size_t vocab=512,hidden=32,epochs=3;
 if((argc>4&&!parse_size(argv[4],vocab,65536))||
    (argc>5&&!parse_size(argv[5],hidden,4096))||
    (argc>6&&!parse_size(argv[6],epochs,1000))||
    vocab<256||hidden==0||epochs==0) {
  std::cerr<<"Invalid settings: vocab 256..65536, hidden 1..4096, epochs 1..1000.\n";return 2;
 }
 std::ifstream input(argv[1],std::ios::binary|std::ios::ate);
 if(!input){std::cerr<<"Cannot open corpus file.\n";return 1;}
 const std::streamoff length=input.tellg();
 if(length<=0||static_cast<std::uint64_t>(length)>kMaximumCorpusBytes){std::cerr<<"Corpus must be 1 byte..16 MiB.\n";return 1;}
 std::string corpus(static_cast<std::size_t>(length),'\0');
 input.seekg(0);input.read(corpus.data(),length);
 if(!input){std::cerr<<"Failed to read corpus.\n";return 1;}

 bachi::tokenizer::BpeModel tokenizer;
 if(!tokenizer.train(corpus,vocab,2)||!tokenizer.save_vocab(argv[2])) {
  std::cerr<<"Tokenizer training or save failed (check UTF-8 and paths).\n";return 1;
 }
 const auto tokens=tokenizer.encode(corpus);
 if(tokens.size()<2){std::cerr<<"Corpus produced fewer than two tokens.\n";return 1;}
 bachi::training::TinyBigramModel model;
 if(!bachi::training::TinyBigramModel::create(tokenizer.vocabulary_size(),hidden,0xBac41ULL,model)) {
  std::cerr<<"Could not allocate model parameters within engine limits.\n";return 1;
 }
 constexpr std::size_t chunk=257;
 double last_loss=0.0;
 for(std::size_t epoch=0;epoch<epochs;++epoch) {
  double total=0.0;std::size_t steps=0;
  for(std::size_t start=0;start+1<tokens.size();) {
   const std::size_t end=std::min(tokens.size(),start+chunk);
   std::vector<std::size_t> batch(tokens.begin()+static_cast<std::ptrdiff_t>(start),
                                  tokens.begin()+static_cast<std::ptrdiff_t>(end));
   float loss=0.0F;
   if(!model.train_step(batch,loss)){std::cerr<<"Training step failed.\n";return 1;}
   total+=loss;++steps;
   if(end==tokens.size())break;
   start=end-1;
  }
  last_loss=total/static_cast<double>(steps);
  std::cout<<"Epoch "<<(epoch+1)<<"/"<<epochs<<" mean_loss="<<last_loss<<" steps="<<steps<<"\n";
 }
 if(!model.save_weights(argv[3])){std::cerr<<"Could not save model weights.\n";return 1;}
 std::cout<<"Training finished.\nTokens: "<<tokens.size()<<"\nVocabulary: "<<tokenizer.vocabulary_size()
          <<"\nHidden width: "<<hidden<<"\nTraining steps: "<<model.training_steps()
          <<"\nFinal mean loss: "<<last_loss<<"\nTokenizer: "<<argv[2]<<"\nModel: "<<argv[3]<<"\n";
 return 0;
}
