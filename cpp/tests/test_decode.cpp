#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <vector>

#include "esr/decode.hpp"

using Catch::Matchers::WithinAbs;

namespace {
constexpr int kRows = 52 * 52 + 26 * 26 + 13 * 13;  // 3549 cells at 416 px
constexpr int kDim = 7;                             // cx, cy, w, h, obj, fire, smoke
}  // namespace

TEST_CASE("YOLOX: grid offsets, log sizes and obj * class score") {
  std::vector<float> out(kRows * kDim, 0.f);
  float* p = &out[(5 * 52 + 10) * kDim];  // stride 8, cell x = 10, y = 5
  p[0] = 0.5f;
  p[1] = 0.5f;
  p[2] = std::log(4.f);  // w = 4 * 8 = 32
  p[3] = std::log(2.f);  // h = 2 * 8 = 16
  p[4] = 0.9f;
  p[5] = 0.1f;
  p[6] = 0.8f;

  const auto d = esr::decode_yolox(out.data(), kRows, 2, 416, 0.05f);
  REQUIRE(d.size() == 1);
  CHECK(d[0].class_id == 1);
  CHECK_THAT(d[0].score, WithinAbs(0.72, 1e-5));
  CHECK_THAT(d[0].box.x, WithinAbs(84.0 - 16.0, 1e-3));  // cx = (0.5 + 10) * 8
  CHECK_THAT(d[0].box.y, WithinAbs(44.0 - 8.0, 1e-3));   // cy = (0.5 + 5) * 8
  CHECK_THAT(d[0].box.w, WithinAbs(32.0, 1e-3));
  CHECK_THAT(d[0].box.h, WithinAbs(16.0, 1e-3));
}

TEST_CASE("YOLOX: stride-16 cells come right after the 52 x 52 stride-8 cells") {
  std::vector<float> out(kRows * kDim, 0.f);
  float* p = &out[(52 * 52 + 1 * 26 + 2) * kDim];  // stride 16, cell x = 2, y = 1
  p[4] = 1.f;
  p[5] = 0.5f;  // fire

  const auto d = esr::decode_yolox(out.data(), kRows, 2, 416, 0.05f);
  REQUIRE(d.size() == 1);
  CHECK(d[0].class_id == 0);
  CHECK_THAT(d[0].box.x, WithinAbs(32.0 - 8.0, 1e-3));  // cx = 2 * 16, w = exp(0) * 16
  CHECK_THAT(d[0].box.y, WithinAbs(16.0 - 8.0, 1e-3));
}

TEST_CASE("YOLOX: low scores are dropped and a wrong grid size is rejected") {
  std::vector<float> out(kRows * kDim, 0.f);
  CHECK(esr::decode_yolox(out.data(), kRows, 2, 416, 0.05f).empty());
  CHECK_THROWS(esr::decode_yolox(out.data(), 100, 2, 416, 0.05f));
}

TEST_CASE("Ultralytics: channel-first output with boxes in input pixels") {
  constexpr int A = 3, nc = 2;
  std::vector<float> out((4 + nc) * A, 0.f);
  out[0 * A + 1] = 100.f;  // cx
  out[1 * A + 1] = 50.f;   // cy
  out[2 * A + 1] = 20.f;   // w
  out[3 * A + 1] = 10.f;   // h
  out[4 * A + 1] = 0.3f;   // smoke
  out[5 * A + 1] = 0.6f;   // fire

  const auto d = esr::decode_yolo(out.data(), A, nc, 0.05f);
  REQUIRE(d.size() == 1);
  CHECK(d[0].class_id == 1);
  CHECK_THAT(d[0].score, WithinAbs(0.6, 1e-6));
  CHECK_THAT(d[0].box.x, WithinAbs(90.0, 1e-4));
  CHECK_THAT(d[0].box.y, WithinAbs(45.0, 1e-4));
}

TEST_CASE("unletterbox maps boxes back to the frame and clips them") {
  std::vector<esr::Detection> d{{{10.f, 20.f, 40.f, 400.f}, 0.9f, 0}};
  esr::unletterbox(d, {0.5f, 0, 10}, 200, 100);
  CHECK_THAT(d[0].box.x, WithinAbs(20.0, 1e-4));
  CHECK_THAT(d[0].box.y, WithinAbs(20.0, 1e-4));
  CHECK_THAT(d[0].box.w, WithinAbs(80.0, 1e-4));
  CHECK_THAT(d[0].box.h, WithinAbs(80.0, 1e-4));  // clipped at the bottom edge
}

TEST_CASE("unletterbox drops a box that lies entirely in the padding") {
  // 320 x 240 frame in a 416 input, top-left padding: rows 312..415 of the input are grey padding.
  std::vector<esr::Detection> d{{{0.f, 320.f, 416.f, 60.f}, 0.3f, 1},     // only padding
                                {{0.f, 311.5f, 416.f, 60.f}, 0.3f, 1},    // 0.4 px of the image, rest padding
                                {{100.f, 100.f, 50.f, 50.f}, 0.8f, 1}};   // inside the image
  esr::unletterbox(d, {1.3f, 0, 0}, 320, 240);
  REQUIRE(d.size() == 1);
  CHECK_THAT(d[0].score, WithinAbs(0.8, 1e-6));
}
