#ifndef BACHI_INFERENCE_HPP
#define BACHI_INFERENCE_HPP
#include "bachi/bpe.hpp"
#include "bachi/trainer.hpp"
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
namespace bachi::inference {
struct GenerationConfig {
 std::size_t max_new_tokens=64;
 float temperature=0.8F;
 std::size_t top_k=40;
 float top_p=0.95F;
 float repetition_penalty=1.0F;
 std::uint64_t seed=0xBac41ULL;
};
class InferenceEngine {
public:
 bool load(const std::filesystem::path& tokenizer_path,const std::filesystem::path& model_path);
 bool generate(const std::string& prompt,const GenerationConfig& config,std::string& output) const;
 bool loaded() const noexcept;
 std::size_t vocabulary_size() const noexcept;
private:
 tokenizer::BpeModel tokenizer_;
 training::TinyBigramModel model_;
 bool loaded_=false;
};
}
#endif
