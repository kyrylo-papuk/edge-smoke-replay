#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "esr/preprocess.hpp"
#include "esr/types.hpp"

namespace esr {

enum class ModelKind { YoloxRaw, Ultralytics };

struct ModelSpec {
  ModelKind kind = ModelKind::YoloxRaw;
  PreprocessSpec pre;
  std::vector<std::string> class_names;
};

// "yolox": Survany YOLOX-tiny (BGR 0-255, top-left padding, classes fire, smoke).
// "yolo":  Ultralytics export (RGB 0-1, centred padding, classes smoke, fire unless overridden).
ModelSpec model_preset(const std::string& kind);

struct StageTiming {
  double pre_ms = 0.0;
  double infer_ms = 0.0;
  double post_ms = 0.0;
};

// One ONNX Runtime session on the CPU. The input size is read from the model.
class Detector {
 public:
  Detector(const std::string& onnx_path, ModelSpec spec, int threads);
  ~Detector();
  Detector(const Detector&) = delete;
  Detector& operator=(const Detector&) = delete;

  std::vector<Detection> detect(const cv::Mat& bgr, float score_floor, float nms_iou,
                                StageTiming* timing = nullptr);
  const ModelSpec& spec() const { return spec_; }

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  ModelSpec spec_;
};

}  // namespace esr
