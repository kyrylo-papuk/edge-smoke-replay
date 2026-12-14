#pragma once

#include <deque>

namespace esr {

struct KofNConfig {
  int k = 3;       // positive frames needed ...
  int n = 5;       // ... among the last n sampled frames
  int rearm = 10;  // an active alarm ends after this many negative frames in a row
};

// Temporal alarm rule. A new alarm event starts when at least k of the last n sampled frames are
// positive (allowed before the window is full). The event stays active, without new alarms, until
// `rearm` negative frames in a row; after that the next k-of-n hit is a new event.
// k = n = 1 is the per-frame baseline.
class KofN {
 public:
  explicit KofN(KofNConfig cfg);

  // Feeds one sampled frame; returns true if a new alarm event starts at this frame.
  bool update(bool positive);
  bool active() const { return active_; }
  int window_count() const { return count_; }
  void reset();

 private:
  KofNConfig cfg_;
  std::deque<bool> window_;
  int count_ = 0;
  int negative_run_ = 0;
  bool active_ = false;
};

}  // namespace esr
