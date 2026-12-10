#ifndef BACHI_TRAINER_HPP
#define BACHI_TRAINER_HPP
#include "bachi/optimizer.hpp"
#include "bachi/tensor.hpp"
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>
namespace bachi::training {
using bachi::nn::Tensor;
// A deliberately small, train-from-zero next-token baseline. It learns token-to-token
// transitions through an embedding table and a linear vocabulary projection.
class TinyBigramModel {
public:
 static bool create(std::size_t vocabulary_size,std::size_t hidden_size,std::uint64_t seed,TinyBigramModel& output);
 bool train_step(const std::vector<std::size_t>& token_sequence,float& loss);
 bool predict_next(std::size_t token_id,std::vector<float>& logits) const;
 bool save_weights(const std::filesystem::path& path) const;
 bool load_weights(const std::filesystem::path& path);
 std::size_t vocabulary_size() const noexcept;
 std::size_t hidden_size() const noexcept;
 std::size_t training_steps() const noexcept;
 const Tensor& embeddings() const noexcept;
 const Tensor& output_weights() const noexcept;
 const Tensor& output_bias() const noexcept;
private:
 Tensor embeddings_,output_weights_,output_bias_;
 AdamW embedding_optimizer_,weight_optimizer_,bias_optimizer_;
 std::size_t vocabulary_size_=0,hidden_size_=0,training_steps_=0;
};
}
#endif
