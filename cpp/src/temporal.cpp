#include "esr/temporal.hpp"

#include <stdexcept>

namespace esr {

KofN::KofN(KofNConfig cfg) : cfg_(cfg) {
  if (cfg_.n < 1 || cfg_.k < 1 || cfg_.k > cfg_.n) {
    throw std::invalid_argument("KofN: need 1 <= k <= n");
  }
  if (cfg_.rearm < 1) throw std::invalid_argument("KofN: rearm must be >= 1");
}

bool KofN::update(bool positive) {
  window_.push_back(positive);
  if (positive) ++count_;
  if (static_cast<int>(window_.size()) > cfg_.n) {
    if (window_.front()) --count_;
    window_.pop_front();
  }
  negative_run_ = positive ? 0 : negative_run_ + 1;

  if (active_) {
    if (negative_run_ >= cfg_.rearm) active_ = false;
    return false;
  }
  if (count_ >= cfg_.k) {
    active_ = true;
    return true;
  }
  return false;
}

void KofN::reset() {
  window_.clear();
  count_ = 0;
  negative_run_ = 0;
  active_ = false;
}

}  // namespace esr
