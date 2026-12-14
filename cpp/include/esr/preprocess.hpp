#pragma once

#include <vector>

#include <opencv2/core.hpp>

namespace esr {

enum class Letterbox { TopLeft, Center };

// How a model expects its input. YOLOX (Megvii) wants BGR 0-255 with top-left padding;
// Ultralytics YOLO wants RGB 0-1 with centred padding. Both pad with 114.
struct PreprocessSpec {
  int input_size = 416;
  bool bgr = true;
  float scale = 1.0f;
  Letterbox letterbox = Letterbox::TopLeft;
  unsigned char pad_value = 114;
};

// Where the resized frame sits inside the square model input.
struct LetterboxInfo {
  float ratio = 1.f;  // resized size = original size * ratio
  int pad_x = 0;
  int pad_y = 0;
};

// Letterboxes a BGR uint8 frame into an NCHW float tensor of 3 * S * S values.
LetterboxInfo preprocess(const cv::Mat& bgr, const PreprocessSpec& spec, std::vector<float>& out);

}  // namespace esr
