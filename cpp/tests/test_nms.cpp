#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "esr/nms.hpp"

using Catch::Matchers::WithinAbs;

TEST_CASE("IoU of identical, disjoint and empty boxes") {
  const esr::Box a{0, 0, 10, 10};
  CHECK_THAT(esr::iou(a, a), WithinAbs(1.0, 1e-6));
  CHECK(esr::iou(a, {20, 20, 5, 5}) == 0.f);
  CHECK(esr::iou(a, {0, 0, 0, 0}) == 0.f);
  CHECK_THAT(esr::iou(a, {5, 0, 10, 10}), WithinAbs(50.0 / 150.0, 1e-6));
}

TEST_CASE("NMS keeps the best of overlapping boxes of one class") {
  const auto kept = esr::nms({{{1, 1, 10, 10}, 0.8f, 0}, {{0, 0, 10, 10}, 0.9f, 0}, {{50, 50, 10, 10}, 0.7f, 0}},
                             0.45f, false);
  REQUIRE(kept.size() == 2);
  CHECK(kept[0].score == 0.9f);
  CHECK(kept[1].score == 0.7f);
}

TEST_CASE("class-aware NMS keeps overlapping boxes of different classes, class-agnostic does not") {
  const std::vector<esr::Detection> dets{{{0, 0, 10, 10}, 0.9f, 0}, {{0, 0, 10, 10}, 0.8f, 1}};
  CHECK(esr::nms(dets, 0.45f, false).size() == 2);
  CHECK(esr::nms(dets, 0.45f, true).size() == 1);
}
