#ifndef BACHI_PERSONALITY_HPP
#define BACHI_PERSONALITY_HPP
#include <cstddef>
#include <optional>
#include <string>
namespace bachi::personality {
// Returns a character response for a recognized personal question.
// study_question_count is incremented only for study-related questions.
std::optional<std::string> answer(const std::string& question, std::size_t& study_question_count);
}
#endif
