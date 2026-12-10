#include "bachi/chat.hpp"
#include "bachi/trainer.hpp"
#include <cstdio>
#include <filesystem>
int main() {
 using namespace bachi;
 const auto dir=std::filesystem::temp_directory_path();
 const auto vp=dir/"bachi-chat-test.bpe";
 const auto mp=dir/"bachi-chat-test.bmdl";
 tokenizer::BpeModel tok;
 if(!tok.train("hello there hello there",256,2)||!tok.save_vocab(vp))return 1;
 training::TinyBigramModel model;
 if(!training::TinyBigramModel::create(tok.vocabulary_size(),8,7,model)||!model.save_weights(mp))return 2;
 chat::ChatSession session;
 if(!session.load(vp,mp)||!session.ready()||!session.history().empty())return 3;
 if(!session.set_system_prompt("You are Bachi.")||session.set_system_prompt(""))return 4;
 session.reset();
 std::filesystem::remove(vp);std::filesystem::remove(mp);
 std::puts("BACHI CHAT SESSION TEST PASSED (state/load API).");
 return 0;
}
