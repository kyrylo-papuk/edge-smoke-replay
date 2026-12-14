#include "esr/decode.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace esr {

std::vector<Detection> decode_yolox(const float* data, int rows, int num_classes, int input_size,
                                    float score_floor, const std::vector<int>& strides) {
  int expected = 0;
  for (int s : strides) expected += (input_size / s) * (input_size / s);
  if (rows != expected) {
    throw std::invalid_argument("decode_yolox: output has " + std::to_string(rows) +
                                " rows, the grid needs " + std::to_string(expected));
  }
  const int dim = 5 + num_classes;
  std::vector<Detection> out;
  int r = 0;
  for (int stride : strides) {
    const int g = input_size / stride;
    for (int gy = 0; gy < g; ++gy) {
      for (int gx = 0; gx < g; ++gx, ++r) {
        const float* p = data + static_cast<size_t>(r) * dim;
        int best = 0;
        for (int c = 1; c < num_classes; ++c) {
          if (p[5 + c] > p[5 + best]) best = c;
        }
        const float score = p[4] * p[5 + best];
        if (score < score_floor) continue;
        const float cx = (p[0] + gx) * stride;
        const float cy = (p[1] + gy) * stride;
        const float w = std::exp(p[2]) * stride;
        const float h = std::exp(p[3]) * stride;
        out.push_back({{cx - w / 2.f, cy - h / 2.f, w, h}, score, best});
      }
    }
  }
  return out;
}

std::vector<Detection> decode_yolo(const float* data, int anchors, int num_classes, float score_floor) {
  std::vector<Detection> out;
  for (int i = 0; i < anchors; ++i) {
    int best = 0;
    float best_score = data[4 * anchors + i];
    for (int c = 1; c < num_classes; ++c) {
      const float s = data[(4 + c) * anchors + i];
      if (s > best_score) {
        best_score = s;
        best = c;
      }
    }
    if (best_score < score_floor) continue;
    const float cx = data[i];
    const float cy = data[anchors + i];
    const float w = data[2 * anchors + i];
    const float h = data[3 * anchors + i];
    out.push_back({{cx - w / 2.f, cy - h / 2.f, w, h}, best_score, best});
  }
  return out;
}

void unletterbox(std::vector<Detection>& dets, const LetterboxInfo& info, int frame_w, int frame_h) {
  const auto fw = static_cast<float>(frame_w);
  const auto fh = static_cast<float>(frame_h);
  for (auto& d : dets) {
    const float x1 = std::clamp((d.box.x - info.pad_x) / info.ratio, 0.f, fw);
    const float y1 = std::clamp((d.box.y - info.pad_y) / info.ratio, 0.f, fh);
    const float x2 = std::clamp((d.box.x + d.box.w - info.pad_x) / info.ratio, 0.f, fw);
    const float y2 = std::clamp((d.box.y + d.box.h - info.pad_y) / info.ratio, 0.f, fh);
    d.box = {x1, y1, x2 - x1, y2 - y1};
  }
  // A box that lay (almost) entirely in the letterbox padding keeps less than one pixel inside the
  // frame: it is not a detection in the image. (First seen with an INT8 model that fired on the
  // grey padding.)
  std::erase_if(dets, [](const Detection& d) { return d.box.w < 1.f || d.box.h < 1.f; });
}

}  // namespace esr
