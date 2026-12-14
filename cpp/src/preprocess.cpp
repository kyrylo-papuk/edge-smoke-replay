#include "esr/preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

namespace esr {

LetterboxInfo preprocess(const cv::Mat& bgr, const PreprocessSpec& spec, std::vector<float>& out) {
  if (bgr.empty() || bgr.type() != CV_8UC3) {
    throw std::invalid_argument("preprocess: expected a non-empty 8-bit BGR frame");
  }
  const int S = spec.input_size;
  LetterboxInfo info;
  info.ratio = std::min(static_cast<float>(S) / bgr.cols, static_cast<float>(S) / bgr.rows);
  const int new_w = std::clamp(static_cast<int>(std::lround(bgr.cols * info.ratio)), 1, S);
  const int new_h = std::clamp(static_cast<int>(std::lround(bgr.rows * info.ratio)), 1, S);
  if (spec.letterbox == Letterbox::Center) {
    info.pad_x = (S - new_w) / 2;
    info.pad_y = (S - new_h) / 2;
  }

  cv::Mat canvas(S, S, CV_8UC3, cv::Scalar::all(spec.pad_value));
  cv::Mat resized;
  cv::resize(bgr, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);
  resized.copyTo(canvas(cv::Rect(info.pad_x, info.pad_y, new_w, new_h)));

  const size_t plane = static_cast<size_t>(S) * S;
  out.resize(3 * plane);
  for (int y = 0; y < S; ++y) {
    const auto* row = canvas.ptr<cv::Vec3b>(y);
    for (int x = 0; x < S; ++x) {
      const size_t i = static_cast<size_t>(y) * S + x;
      const cv::Vec3b& px = row[x];  // px[0] = B, px[1] = G, px[2] = R
      for (int c = 0; c < 3; ++c) {
        const int src = spec.bgr ? c : 2 - c;
        out[c * plane + i] = px[src] * spec.scale;
      }
    }
  }
  return info;
}

}  // namespace esr
