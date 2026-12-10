#ifndef BACHI_RNN_HPP
#define BACHI_RNN_HPP
#include "bachi/optimizer.hpp"
#include "bachi/tensor.hpp"
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>
namespace bachi::training {
using bachi::nn::Tensor;
// Small Elman RNN language model. Every token updates a recurrent hidden state,
// so next-token prediction can depend on the preceding sequence.
class TinyRnnModel {
public:
 static bool create(std::size_t vocabulary_size,std::size_t hidden_size,std::uint64_t seed,TinyRnnModel& output);
 bool train_step(const std::vector<std::size_t>& sequence,float& loss);
 bool predict_next(const std::vector<std::size_t>& context,std::vector<float>& logits) const;
 bool save_weights(const std::filesystem::path& path) const;
 bool load_weights(const std::filesystem::path& path);
 std::size_t vocabulary_size() const noexcept;
 std::size_t hidden_size() const noexcept;
 std::size_t training_steps() const noexcept;
private:
 Tensor embeddings_,recurrent_weights_,hidden_bias_,output_weights_,output_bias_;
 AdamW embedding_optimizer_,recurrent_optimizer_,hidden_bias_optimizer_,output_optimizer_,output_bias_optimizer_;
 std::size_t vocabulary_size_=0,hidden_size_=0,training_steps_=0;
};
}
#endif
