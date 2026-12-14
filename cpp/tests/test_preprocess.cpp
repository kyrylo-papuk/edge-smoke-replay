#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <stdexcept>
#include <vector>

#include "esr/preprocess.hpp"

using Catch::Matchers::WithinAbs;

namespace {
constexpr int S = 416;
constexpr size_t kPlane = static_cast<size_t>(S) * S;
size_t at(int c, int y, int x) { return c * kPlane + static_cast<size_t>(y) * S + x; }
}  // namespace

TEST_CASE("YOLOX letterbox: top-left, BGR, 0-255, keeps aspect ratio, pads with 114") {
  const cv::Mat img(480, 640, CV_8UC3, cv::Scalar(10, 20, 30));  // B, G, R
  esr::PreprocessSpec spec;  // defaults match YOLOX
  std::vector<float> t;
  const auto info = esr::preprocess(img, spec, t);

  REQUIRE(t.size() == 3 * kPlane);
  CHECK_THAT(info.ratio, WithinAbs(0.65, 1e-6));
  CHECK(info.pad_x == 0);
  CHECK(info.pad_y == 0);
  CHECK(t[at(0, 0, 0)] == 10.f);    // blue plane first
  CHECK(t[at(2, 0, 0)] == 30.f);    // red plane last
  CHECK(t[at(0, 311, 0)] == 10.f);  // last image row (480 * 0.65 = 312 rows)
  CHECK(t[at(0, 312, 0)] == 114.f); // first padding row
}

TEST_CASE("Ultralytics letterbox: centred, RGB, scaled to 0-1") {
  const cv::Mat img(480, 640, CV_8UC3, cv::Scalar(10, 20, 30));
  esr::PreprocessSpec spec{S, /*bgr=*/false, 1.0f / 255.0f, esr::Letterbox::Center, 114};
  std::vector<float> t;
  const auto info = esr::preprocess(img, spec, t);

  CHECK(info.pad_x == 0);
  CHECK(info.pad_y == 52);  // (416 - 312) / 2
  CHECK_THAT(t[at(0, 0, 0)], WithinAbs(114.0 / 255.0, 1e-6));   // padding above the image
  CHECK_THAT(t[at(0, 52, 0)], WithinAbs(30.0 / 255.0, 1e-6));   // red plane first
  CHECK_THAT(t[at(2, 52, 0)], WithinAbs(10.0 / 255.0, 1e-6));
  CHECK_THAT(t[at(0, 52 + 312, 0)], WithinAbs(114.0 / 255.0, 1e-6));  // padding below
}

TEST_CASE("preprocess rejects frames it cannot handle") {
  esr::PreprocessSpec spec;
  std::vector<float> t;
  CHECK_THROWS_AS(esr::preprocess(cv::Mat(), spec, t), std::invalid_argument);
  CHECK_THROWS_AS(esr::preprocess(cv::Mat(10, 10, CV_8UC1), spec, t), std::invalid_argument);
}
