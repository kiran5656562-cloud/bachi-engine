#include "bachi/chat.hpp"
#include <utility>
namespace bachi::chat {
bool ChatSession::load(const std::filesystem::path& tokenizer_path,const std::filesystem::path& model_path) {
 inference::InferenceEngine candidate;
 if(!candidate.load(tokenizer_path,model_path))return false;
 engine_=std::move(candidate);ready_=true;turns_.clear();study_question_count_=0;return true;
}
bool ChatSession::set_system_prompt(const std::string& prompt) {
 if(prompt.empty()||prompt.size()>2048)return false;
 system_prompt_=prompt;return true;
}
bool ChatSession::send(const std::string& message,const ChatConfig& config,std::string& reply) {
 if(message.empty()||message.size()>4096||config.max_history_turns==0||config.max_history_turns>64||config.max_transcript_chars<256||config.max_transcript_chars>48000)return false;
 if(auto character_reply=personality::answer(message,study_question_count_)) {
  reply=*character_reply;
  turns_.push_back({message,reply});
  if(turns_.size()>config.max_history_turns)turns_.erase(turns_.begin());
  return true;
 }
 if(!ready_)return false;
 std::vector<Turn> candidate=turns_;
 while(candidate.size()>=config.max_history_turns)candidate.erase(candidate.begin());
 candidate.push_back({message,{}});
 auto build=[&]() {
  std::string prompt="System: "+system_prompt_+"\n";
  for(const auto& turn:candidate) { prompt+="User: "+turn.user+"\n"; if(!turn.assistant.empty())prompt+="Bachi: "+turn.assistant+"\n"; }
  prompt+="Bachi:"; return prompt;
 };
 std::string prompt=build();
 while(prompt.size()>config.max_transcript_chars&&candidate.size()>1) { candidate.erase(candidate.begin());prompt=build(); }
 if(prompt.size()>config.max_transcript_chars)return false;
 std::string full;
 if(!engine_.generate(prompt,config.generation,full)||full.size()<prompt.size())return false;
 std::string generated=full.substr(prompt.size());
 const auto end=generated.find_first_of("\r\n");if(end!=std::string::npos)generated.resize(end);
 if(generated.empty())return false;
 candidate.back().assistant=generated;turns_=std::move(candidate);reply.swap(generated);return true;
}
void ChatSession::reset(){turns_.clear();study_question_count_=0;}
const std::vector<Turn>& ChatSession::history()const noexcept{return turns_;}
bool ChatSession::ready()const noexcept{return ready_;}
}
