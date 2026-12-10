#include "bachi/optimizer.hpp"

#include <cmath>
#include <limits>
#include <utility>

namespace bachi::training {

bool AdamW::create(float learning_rate, float beta1, float beta2,
                   float epsilon, float weight_decay, AdamW& output) {
    if (!std::isfinite(learning_rate) || learning_rate <= 0.0F ||
        !std::isfinite(beta1) || beta1 < 0.0F || beta1 >= 1.0F ||
        !std::isfinite(beta2) || beta2 < 0.0F || beta2 >= 1.0F ||
        !std::isfinite(epsilon) || epsilon <= 0.0F ||
        !std::isfinite(weight_decay) || weight_decay < 0.0F) return false;
    AdamW candidate;
    candidate.learning_rate_ = learning_rate;
    candidate.beta1_ = beta1;
    candidate.beta2_ = beta2;
    candidate.epsilon_ = epsilon;
    candidate.weight_decay_ = weight_decay;
    output = std::move(candidate);
    return true;
}

bool AdamW::step(Tensor& parameter, const Tensor& gradient) {
    if (parameter.empty() || gradient.empty() ||
        parameter.shape() != gradient.shape() ||
        steps_ == std::numeric_limits<std::size_t>::max()) return false;

    if (steps_ > 0 && (first_moment_.shape() != parameter.shape() ||
                       second_moment_.shape() != parameter.shape())) return false;
    if (steps_ == 0) {
        Tensor first, second;
        if (!Tensor::create(parameter.shape(), first) ||
            !Tensor::create(parameter.shape(), second)) return false;
        first_moment_ = std::move(first);
        second_moment_ = std::move(second);
    }

    const std::size_t next_step = steps_ + 1;
    const double correction1 = 1.0 - std::pow(static_cast<double>(beta1_),
                                               static_cast<double>(next_step));
    const double correction2 = 1.0 - std::pow(static_cast<double>(beta2_),
                                               static_cast<double>(next_step));
    if (!(correction1 > 0.0) || !(correction2 > 0.0)) return false;

    const auto& p = parameter.values();
    const auto& g = gradient.values();
    const auto& old_m = first_moment_.values();
    const auto& old_v = second_moment_.values();

    // Preflight every result before mutating any tensor, preserving the
    // all-or-nothing behavior without allocating three parameter-sized copies.
    for (std::size_t i = 0; i < parameter.size(); ++i) {
        const double m = static_cast<double>(beta1_) * old_m[i] +
                         (1.0 - beta1_) * static_cast<double>(g[i]);
        const double v = static_cast<double>(beta2_) * old_v[i] +
                         (1.0 - beta2_) * static_cast<double>(g[i]) * g[i];
        const double updated = static_cast<double>(p[i]) *
                               (1.0 - static_cast<double>(learning_rate_) * weight_decay_) -
                               static_cast<double>(learning_rate_) * (m / correction1) /
                               (std::sqrt(v / correction2) + epsilon_);
        if (!std::isfinite(m) || !std::isfinite(v) || !std::isfinite(updated) ||
            std::fabs(updated) > 1.0e+30) return false;
    }

    auto& mutable_p = parameter.mutable_values();
    auto& mutable_m = first_moment_.mutable_values();
    auto& mutable_v = second_moment_.mutable_values();
    for (std::size_t i = 0; i < parameter.size(); ++i) {
        const double m = static_cast<double>(beta1_) * mutable_m[i] +
                         (1.0 - beta1_) * static_cast<double>(g[i]);
        const double v = static_cast<double>(beta2_) * mutable_v[i] +
                         (1.0 - beta2_) * static_cast<double>(g[i]) * g[i];
        mutable_m[i] = static_cast<float>(m);
        mutable_v[i] = static_cast<float>(v);
        const double updated = static_cast<double>(mutable_p[i]) *
                               (1.0 - static_cast<double>(learning_rate_) * weight_decay_) -
                               static_cast<double>(learning_rate_) * (m / correction1) /
                               (std::sqrt(v / correction2) + epsilon_);
        mutable_p[i] = static_cast<float>(updated);
    }
    steps_ = next_step;
    return true;
}

std::size_t AdamW::steps() const noexcept { return steps_; }

} // namespace bachi::training
