#include "bachi/optimizer.hpp"

#include <cmath>
#include <limits>
#include <utility>
#include <vector>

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
    Tensor first = first_moment_;
    Tensor second = second_moment_;
    if (steps_ == 0) {
        if (!Tensor::create(parameter.shape(), first) ||
            !Tensor::create(parameter.shape(), second)) return false;
    }

    const std::size_t next_step = steps_ + 1;
    const double correction1 = 1.0 - std::pow(static_cast<double>(beta1_),
                                               static_cast<double>(next_step));
    const double correction2 = 1.0 - std::pow(static_cast<double>(beta2_),
                                               static_cast<double>(next_step));
    if (!(correction1 > 0.0) || !(correction2 > 0.0)) return false;

    std::vector<float> next_parameter(parameter.size());
    std::vector<float> next_first(parameter.size());
    std::vector<float> next_second(parameter.size());
    for (std::size_t i = 0; i < parameter.size(); ++i) {
        const double g = gradient.values()[i];
        const double m = static_cast<double>(beta1_) * first.values()[i] +
                         (1.0 - beta1_) * g;
        const double v = static_cast<double>(beta2_) * second.values()[i] +
                         (1.0 - beta2_) * g * g;
        const double m_hat = m / correction1;
        const double v_hat = v / correction2;
        const double decayed = static_cast<double>(parameter.values()[i]) *
                               (1.0 - static_cast<double>(learning_rate_) * weight_decay_);
        const double updated = decayed - static_cast<double>(learning_rate_) *
                               m_hat / (std::sqrt(v_hat) + epsilon_);
        if (!std::isfinite(m) || !std::isfinite(v) || !std::isfinite(updated) ||
            std::fabs(updated) > 1.0e+30) return false;
        next_first[i] = static_cast<float>(m);
        next_second[i] = static_cast<float>(v);
        next_parameter[i] = static_cast<float>(updated);
    }

    Tensor parameter_candidate, first_candidate, second_candidate;
    if (!Tensor::from_data(parameter.shape(), next_parameter, parameter_candidate) ||
        !Tensor::from_data(parameter.shape(), next_first, first_candidate) ||
        !Tensor::from_data(parameter.shape(), next_second, second_candidate)) return false;

    parameter = std::move(parameter_candidate);
    first_moment_ = std::move(first_candidate);
    second_moment_ = std::move(second_candidate);
    steps_ = next_step;
    return true;
}

std::size_t AdamW::steps() const noexcept { return steps_; }

} // namespace bachi::training
