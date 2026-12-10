#include "bachi/chat.hpp"
#include "bachi/trainer.hpp"
#include <cstdio>
#include <filesystem>
#include <string>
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
 chat::ChatConfig config;
 std::string reply;
 if(!session.send("What is your name?",config,reply)||reply.find("Bachi")==std::string::npos)return 3;
 if(!session.send("What is your favourite food?",config,reply)||reply.find("cockroach")==std::string::npos)return 4;
 if(!session.send("Who is your crush?",config,reply)||reply.find("Monu")==std::string::npos)return 5;
 if(!session.send("Do you like studying?",config,reply)||reply!="Hmm... ask me that one more time!")return 6;
 if(!session.send("Do you like studying?",config,reply)||reply!="I hate study!")return 7;
 if(session.history().size()!=5)return 8;
 session.reset();
 if(!session.history().empty())return 9;
 if(!session.send("Do you like studying?",config,reply)||reply!="Hmm... ask me that one more time!")return 10;
 if(!session.load(vp,mp)||!session.ready())return 11;
 if(!session.set_system_prompt("You are Bachi.")||session.set_system_prompt(""))return 12;
 session.reset();
 std::filesystem::remove(vp);std::filesystem::remove(mp);
 std::puts("BACHI CHAT SESSION AND PERSONALITY TEST PASSED.");
 return 0;
}
