#include "bachi/inference.hpp"
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>
int main(){
 using namespace bachi;const auto d=std::filesystem::temp_directory_path();const auto vp=d/"bachi-m6-test.bpe";const auto mp=d/"bachi-m6-test.bmdl";const std::string corpus="abababababababababababababababab";
 tokenizer::BpeModel tok;if(!tok.train(corpus,256,2)||!tok.save_vocab(vp)){std::fprintf(stderr,"FAIL tokenizer setup\n");return 1;}
 const auto ids=tok.encode(corpus);std::vector<std::size_t> seq(ids.begin(),ids.end());training::TinyBigramModel model;
 if(!training::TinyBigramModel::create(tok.vocabulary_size(),8,123,model)){std::fprintf(stderr,"FAIL model setup\n");return 2;}
 float loss=0;for(int i=0;i<80;++i)if(!model.train_step(seq,loss)){std::fprintf(stderr,"FAIL train\n");return 3;}
 if(!model.save_weights(mp)){std::fprintf(stderr,"FAIL model save\n");return 4;}
 inference::InferenceEngine engine;if(!engine.load(vp,mp)||!engine.loaded()||engine.vocabulary_size()!=tok.vocabulary_size()){std::fprintf(stderr,"FAIL load\n");return 5;}
 inference::GenerationConfig g;g.max_new_tokens=8;g.temperature=0;std::string a,b;
 if(!engine.generate("a",g,a)||a.size()<=1||!engine.generate("a",g,b)||a!=b){std::fprintf(stderr,"FAIL greedy generation\n");return 6;}
 g.max_new_tokens=12;g.temperature=0.8F;g.seed=42;if(!engine.generate("ab",g,a)||a.size()<=2){std::fprintf(stderr,"FAIL sampled generation\n");return 7;}
 g.temperature=99;if(engine.generate("ab",g,a)){std::fprintf(stderr,"FAIL invalid config accepted\n");return 8;}
 inference::InferenceEngine empty;if(empty.generate("x",g,a)){std::fprintf(stderr,"FAIL unloaded engine generated\n");return 9;}
 std::filesystem::remove(vp);std::filesystem::remove(mp);std::puts("ALL BACHI M6 INFERENCE TESTS PASSED.");return 0;
}
