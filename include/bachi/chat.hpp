#ifndef BACHI_CHAT_HPP
#define BACHI_CHAT_HPP
#include "bachi/inference.hpp"
#include "bachi/personality.hpp"
#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>
namespace bachi::chat {
struct ChatConfig { inference::GenerationConfig generation{}; std::size_t max_history_turns=8; std::size_t max_transcript_chars=12000; };
struct Turn { std::string user; std::string assistant; };
class ChatSession {
public:
 bool load(const std::filesystem::path& tokenizer_path,const std::filesystem::path& model_path);
 bool send(const std::string& message,const ChatConfig& config,std::string& reply);
 void reset();
 bool set_system_prompt(const std::string& prompt);
 const std::vector<Turn>& history() const noexcept;
 bool ready() const noexcept;
private:
 inference::InferenceEngine engine_;
 std::string system_prompt_="You are Bachi, a helpful conversational assistant. Be clear, accurate, and friendly. If you do not know something, say so.";
 std::vector<Turn> turns_;
 bool ready_=false;
 std::size_t study_question_count_=0;
};
}
#endif
