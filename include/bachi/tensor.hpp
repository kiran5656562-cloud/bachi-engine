#ifndef BACHI_TENSOR_HPP
#define BACHI_TENSOR_HPP

#include <cstddef>
#include <vector>

namespace bachi::nn {

// Small contiguous row-major float32 tensor for the M4.1 CPU foundation.
// Supported rank: 1..4. Maximum element count: 67,108,864 (256 MiB).
class Tensor {
public:
    static constexpr std::size_t kMaxElements = 64U * 1024U * 1024U;

    Tensor() = default;

    static bool create(const std::vector<std::size_t>& shape, Tensor& output);
    static bool from_data(const std::vector<std::size_t>& shape,
                          const std::vector<float>& values,
                          Tensor& output);
    static bool from_data(const std::vector<std::size_t>& shape,
                          std::vector<float>&& values,
                          Tensor& output);

    const std::vector<std::size_t>& shape() const noexcept;
    const std::vector<float>& values() const noexcept;
    // Mutable access for memory-efficient in-place optimizer updates.
    std::vector<float>& mutable_values() noexcept;
    std::size_t size() const noexcept;
    bool empty() const noexcept;

private:
    std::vector<std::size_t> shape_;
    std::vector<float> values_;
};

// All operations leave output unchanged when validation fails.
bool add(const Tensor& left, const Tensor& right, Tensor& output);
bool matmul(const Tensor& left, const Tensor& right, Tensor& output);
bool relu(const Tensor& input, Tensor& output);
bool gelu(const Tensor& input, Tensor& output);
bool silu(const Tensor& input, Tensor& output);
bool softmax_last_axis(const Tensor& input, Tensor& output);

} // namespace bachi::nn

#endif // BACHI_TENSOR_HPP
