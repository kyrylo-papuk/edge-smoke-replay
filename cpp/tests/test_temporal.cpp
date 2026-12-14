#include <catch2/catch_test_macros.hpp>

#include <stdexcept>
#include <vector>

#include "esr/temporal.hpp"

namespace {
// Feeds a sequence of sampled frames; returns the indices where new alarm events start.
std::vector<int> run(esr::KofN& rule, const std::vector<int>& frames) {
  std::vector<int> alarms;
  for (int i = 0; i < static_cast<int>(frames.size()); ++i) {
    if (rule.update(frames[i] != 0)) alarms.push_back(i);
  }
  return alarms;
}
}  // namespace

TEST_CASE("per-frame rule (k = n = 1) starts one event and keeps it active") {
  esr::KofN rule({1, 1, 10});
  CHECK(run(rule, {0, 0, 1, 1, 0, 1}) == std::vector<int>{2});
  CHECK(rule.active());
}

TEST_CASE("3 of 5 ignores isolated positives") {
  esr::KofN rule({3, 5, 10});
  CHECK(run(rule, {1, 0, 0, 1, 0, 0, 1, 0, 0, 1}).empty());
}

TEST_CASE("3 of 5 alarms once enough positives fall in the window, even before it is full") {
  esr::KofN rule({3, 5, 10});
  CHECK(run(rule, {1, 1, 0, 1, 1, 1}) == std::vector<int>{3});
  esr::KofN early({3, 5, 10});
  CHECK(run(early, {1, 1, 1}) == std::vector<int>{2});
}

TEST_CASE("an event ends after `rearm` negatives in a row; a positive resets that count") {
  esr::KofN rule({1, 1, 3});
  // alarm at 0; two negatives, a positive keeps it active; three negatives end it; new event at 7
  CHECK(run(rule, {1, 0, 0, 1, 0, 0, 0, 1}) == std::vector<int>{0, 7});
}

TEST_CASE("reset clears the window and the active event") {
  esr::KofN rule({2, 3, 10});
  CHECK_FALSE(rule.update(true));
  CHECK(rule.update(true));
  rule.reset();
  CHECK(rule.window_count() == 0);
  CHECK_FALSE(rule.active());
  CHECK_FALSE(rule.update(true));
  CHECK(rule.update(true));
}

TEST_CASE("invalid configurations are rejected") {
  CHECK_THROWS_AS(esr::KofN({0, 5, 10}), std::invalid_argument);
  CHECK_THROWS_AS(esr::KofN({6, 5, 10}), std::invalid_argument);
  CHECK_THROWS_AS(esr::KofN({1, 1, 0}), std::invalid_argument);
}
