#include "esr/detector.hpp"

#include <chrono>
#include <sstream>
#include <stdexcept>

#include <onnxruntime_cxx_api.h>

#include "esr/decode.hpp"
#include "esr/nms.hpp"

namespace esr {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

std::string shape_str(const std::vector<int64_t>& s) {
  std::ostringstream os;
  os << '[';
  for (size_t i = 0; i < s.size(); ++i) os << (i ? ", " : "") << s[i];
  os << ']';
  return os.str();
}

}  // namespace

ModelSpec model_preset(const std::string& kind) {
  ModelSpec s;
  if (kind == "yolox") {
    s.kind = ModelKind::YoloxRaw;
    s.pre = {416, true, 1.0f, Letterbox::TopLeft, 114};
    s.class_names = {"fire", "smoke"};
  } else if (kind == "yolo") {
    s.kind = ModelKind::Ultralytics;
    s.pre = {416, false, 1.0f / 255.0f, Letterbox::Center, 114};
    s.class_names = {"smoke", "fire"};
  } else {
    throw std::invalid_argument("unknown model kind '" + kind + "' (use yolox or yolo)");
  }
  return s;
}

struct Detector::Impl {
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "smoke_replay"};
  Ort::SessionOptions options;
  std::unique_ptr<Ort::Session> session;
  Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::string input_name;
  std::string output_name;
  std::vector<int64_t> input_shape;
  std::vector<float> input;
};

Detector::Detector(const std::string& onnx_path, ModelSpec spec, int threads)
    : impl_(std::make_unique<Impl>()), spec_(std::move(spec)) {
  impl_->options.SetIntraOpNumThreads(threads);
  impl_->options.SetInterOpNumThreads(1);
  impl_->options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  impl_->session = std::make_unique<Ort::Session>(impl_->env, onnx_path.c_str(), impl_->options);

  Ort::AllocatorWithDefaultOptions alloc;
  impl_->input_name = impl_->session->GetInputNameAllocated(0, alloc).get();
  impl_->output_name = impl_->session->GetOutputNameAllocated(0, alloc).get();
  const auto shape = impl_->session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
  if (shape.size() != 4 || shape[1] != 3 || shape[2] <= 0 || shape[2] != shape[3]) {
    throw std::runtime_error("expected a fixed square NCHW input, model has " + shape_str(shape));
  }
  spec_.pre.input_size = static_cast<int>(shape[2]);
  impl_->input_shape = {1, 3, shape[2], shape[3]};
}

Detector::~Detector() = default;

std::vector<Detection> Detector::detect(const cv::Mat& bgr, float score_floor, float nms_iou,
                                        StageTiming* timing) {
  const auto t0 = Clock::now();
  const LetterboxInfo lb = preprocess(bgr, spec_.pre, impl_->input);
  const auto t1 = Clock::now();

  Ort::Value input = Ort::Value::CreateTensor<float>(impl_->memory, impl_->input.data(),
                                                     impl_->input.size(), impl_->input_shape.data(),
                                                     impl_->input_shape.size());
  const char* in_names[] = {impl_->input_name.c_str()};
  const char* out_names[] = {impl_->output_name.c_str()};
  auto outputs = impl_->session->Run(Ort::RunOptions{nullptr}, in_names, &input, 1, out_names, 1);
  const auto t2 = Clock::now();

  const float* data = outputs[0].GetTensorData<float>();
  const auto shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
  const int nc = static_cast<int>(spec_.class_names.size());
  std::vector<Detection> dets;
  if (spec_.kind == ModelKind::YoloxRaw) {
    if (shape.size() != 3 || shape[2] != 5 + nc) {
      throw std::runtime_error("YOLOX output should be [1, cells, " + std::to_string(5 + nc) +
                               "], got " + shape_str(shape));
    }
    dets = decode_yolox(data, static_cast<int>(shape[1]), nc, spec_.pre.input_size, score_floor);
  } else {
    if (shape.size() != 3 || shape[1] != 4 + nc) {
      throw std::runtime_error("YOLO output should be [1, " + std::to_string(4 + nc) +
                               ", anchors], got " + shape_str(shape));
    }
    dets = decode_yolo(data, static_cast<int>(shape[2]), nc, score_floor);
  }
  dets = nms(std::move(dets), nms_iou, /*class_agnostic=*/false);
  unletterbox(dets, lb, bgr.cols, bgr.rows);
  const auto t3 = Clock::now();

  if (timing) *timing = {elapsed_ms(t0, t1), elapsed_ms(t1, t2), elapsed_ms(t2, t3)};
  return dets;
}

}  // namespace esr
