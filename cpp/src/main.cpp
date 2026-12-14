// smoke_replay: replays a video through a smoke/fire detector and a temporal alarm rule, the way an
// edge camera would see it, and writes every processed frame and alarm to a JSONL log.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/videoio.hpp>

#include "esr/detector.hpp"
#include "esr/temporal.hpp"

namespace {

const char* kUsage = R"(usage: smoke_replay --model M.onnx --video V.mp4 --out OUT.jsonl [options]

  --kind yolox|yolo     model family (default yolox = Survany YOLOX-tiny)
  --classes a,b         class names in model output order (default from --kind)
  --alarm-classes a,b   classes that make a frame positive (default smoke)
  --fps F               frames sampled per second of video time (default 2)
  --threshold T         score at which a frame counts as positive (default 0.5)
  --k K --n N           alarm when K of the last N sampled frames are positive (default 3, 5)
  --rearm R             an alarm event ends after R negative frames in a row (default 10)
  --warmup W            untimed inferences before the replay (default 20)
  --floor F             lowest detection score written to the log (default 0.05)
  --nms IOU             NMS IoU threshold (default 0.45)
  --threads N           ONNX Runtime intra-op threads (default 2)
  --max-seconds S       stop after S seconds of video (default: whole video)
)";

using Clock = std::chrono::steady_clock;

struct Args {
  std::string model, video, out, kind = "yolox", classes, alarm_classes = "smoke";
  double fps = 2.0, max_seconds = 0.0;
  float threshold = 0.5f, floor = 0.05f, nms = 0.45f;
  int k = 3, n = 5, rearm = 10, warmup = 20, threads = 2;
};

std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> parts;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) parts.push_back(item);
  }
  return parts;
}

Args parse_args(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string key = argv[i];
    if (key == "-h" || key == "--help") {
      std::cout << kUsage;
      std::exit(0);
    }
    if (i + 1 >= argc) throw std::invalid_argument("missing value for " + key);
    const std::string v = argv[++i];
    if (key == "--model") a.model = v;
    else if (key == "--video") a.video = v;
    else if (key == "--out") a.out = v;
    else if (key == "--kind") a.kind = v;
    else if (key == "--classes") a.classes = v;
    else if (key == "--alarm-classes") a.alarm_classes = v;
    else if (key == "--fps") a.fps = std::stod(v);
    else if (key == "--threshold") a.threshold = std::stof(v);
    else if (key == "--k") a.k = std::stoi(v);
    else if (key == "--n") a.n = std::stoi(v);
    else if (key == "--rearm") a.rearm = std::stoi(v);
    else if (key == "--warmup") a.warmup = std::stoi(v);
    else if (key == "--floor") a.floor = std::stof(v);
    else if (key == "--nms") a.nms = std::stof(v);
    else if (key == "--threads") a.threads = std::stoi(v);
    else if (key == "--max-seconds") a.max_seconds = std::stod(v);
    else throw std::invalid_argument("unknown option " + key);
  }
  if (a.model.empty() || a.video.empty() || a.out.empty()) {
    throw std::invalid_argument("--model, --video and --out are required");
  }
  if (a.fps <= 0) throw std::invalid_argument("--fps must be > 0");
  if (a.floor > a.threshold) throw std::invalid_argument("--floor must not exceed --threshold");
  return a;
}

std::string json_str(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    switch (c) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\t': o += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof buf, "\\u%04x", c);
          o += buf;
        } else {
          o += c;
        }
    }
  }
  return o + "\"";
}

std::string num(double v, int digits = 4) {
  char buf[64];
  std::snprintf(buf, sizeof buf, "%.*f", digits, v);
  return buf;
}

double percentile(std::vector<double> v, double p) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  const double pos = p / 100.0 * static_cast<double>(v.size() - 1);
  const auto lo = static_cast<size_t>(std::floor(pos));
  const auto hi = std::min(lo + 1, v.size() - 1);
  return v[lo] + (v[hi] - v[lo]) * (pos - static_cast<double>(lo));
}

int run(const Args& a) {
  esr::ModelSpec spec = esr::model_preset(a.kind);
  if (!a.classes.empty()) spec.class_names = split(a.classes);
  const auto alarm_list = split(a.alarm_classes);
  const std::set<std::string> alarm_set(alarm_list.begin(), alarm_list.end());

  cv::VideoCapture cap(a.video);
  if (!cap.isOpened()) throw std::runtime_error("cannot open video " + a.video);
  double src_fps = cap.get(cv::CAP_PROP_FPS);
  if (!(src_fps > 0.0 && src_fps < 1000.0)) src_fps = 25.0;
  const int fw = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
  const int fh = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));

  esr::Detector detector(a.model, spec, a.threads);
  esr::KofN rule({a.k, a.n, a.rearm});

  // Untimed warm-up so that session initialisation does not land in the latency numbers.
  const cv::Mat warm(fh > 0 ? fh : 480, fw > 0 ? fw : 640, CV_8UC3, cv::Scalar::all(114));
  for (int i = 0; i < a.warmup; ++i) detector.detect(warm, a.floor, a.nms);

  std::ofstream out(a.out);
  if (!out) throw std::runtime_error("cannot write " + a.out);
  out << "{\"type\":\"meta\",\"video\":" << json_str(a.video) << ",\"model\":" << json_str(a.model)
      << ",\"kind\":" << json_str(a.kind) << ",\"classes\":[";
  for (size_t i = 0; i < spec.class_names.size(); ++i) {
    out << (i ? "," : "") << json_str(spec.class_names[i]);
  }
  out << "],\"input_size\":" << detector.spec().pre.input_size << ",\"src_fps\":" << num(src_fps, 3)
      << ",\"proc_fps\":" << num(a.fps, 3) << ",\"frame_w\":" << fw << ",\"frame_h\":" << fh
      << ",\"threshold\":" << num(a.threshold) << ",\"k\":" << a.k << ",\"n\":" << a.n
      << ",\"rearm\":" << a.rearm << ",\"alarm_classes\":" << json_str(a.alarm_classes)
      << ",\"floor\":" << num(a.floor) << ",\"nms_iou\":" << num(a.nms) << ",\"threads\":" << a.threads << ",\"warmup\":" << a.warmup
      << "}\n";

  std::vector<double> pre, infer, post, total;
  int processed = 0, alarms = 0;
  double first_alarm = -1.0, next_t = 0.0;
  const double step = 1.0 / a.fps;
  long idx = -1;
  cv::Mat frame;
  const auto wall0 = Clock::now();

  while (cap.read(frame)) {
    ++idx;
    const double t = static_cast<double>(idx) / src_fps;
    if (a.max_seconds > 0.0 && t > a.max_seconds) break;
    if (t + 1e-9 < next_t) continue;
    next_t += step;

    esr::StageTiming tm;
    const auto dets = detector.detect(frame, a.floor, a.nms, &tm);
    float max_score = 0.f;
    for (const auto& d : dets) {
      if (alarm_set.count(spec.class_names.at(d.class_id))) max_score = std::max(max_score, d.score);
    }
    const bool positive = max_score >= a.threshold;
    const bool alarm = rule.update(positive);
    ++processed;
    pre.push_back(tm.pre_ms);
    infer.push_back(tm.infer_ms);
    post.push_back(tm.post_ms);
    total.push_back(tm.pre_ms + tm.infer_ms + tm.post_ms);

    out << "{\"type\":\"frame\",\"idx\":" << idx << ",\"t\":" << num(t, 3)
        << ",\"max_score\":" << num(max_score) << ",\"positive\":" << (positive ? "true" : "false")
        << ",\"dets\":[";
    for (size_t i = 0; i < dets.size(); ++i) {
      const auto& d = dets[i];
      out << (i ? "," : "") << "{\"cls\":" << json_str(spec.class_names.at(d.class_id))
          << ",\"score\":" << num(d.score) << ",\"box\":[" << num(d.box.x, 1) << ','
          << num(d.box.y, 1) << ',' << num(d.box.w, 1) << ',' << num(d.box.h, 1) << "]}";
    }
    out << "],\"ms\":{\"pre\":" << num(tm.pre_ms, 2) << ",\"infer\":" << num(tm.infer_ms, 2)
        << ",\"post\":" << num(tm.post_ms, 2) << "}}\n";

    if (alarm) {
      ++alarms;
      if (first_alarm < 0) first_alarm = t;
      out << "{\"type\":\"alarm\",\"idx\":" << idx << ",\"t\":" << num(t, 3)
          << ",\"score\":" << num(max_score) << "}\n";
    }
  }
  const double wall_s = std::chrono::duration<double>(Clock::now() - wall0).count();
  const double fps_done = wall_s > 0 ? processed / wall_s : 0.0;

  out << "{\"type\":\"summary\",\"frames_read\":" << (idx + 1) << ",\"frames_processed\":" << processed
      << ",\"alarms\":" << alarms << ",\"first_alarm_t\":"
      << (first_alarm < 0 ? std::string("null") : num(first_alarm, 3)) << ",\"latency_ms\":{"
      << "\"pre_p50\":" << num(percentile(pre, 50), 2) << ",\"infer_p50\":" << num(percentile(infer, 50), 2)
      << ",\"infer_p95\":" << num(percentile(infer, 95), 2) << ",\"post_p50\":" << num(percentile(post, 50), 2)
      << ",\"total_p50\":" << num(percentile(total, 50), 2) << ",\"total_p95\":" << num(percentile(total, 95), 2)
      << "},\"processed_fps_incl_decode\":" << num(fps_done, 2) << "}\n";

  std::cout << "frames processed: " << processed << " (of " << (idx + 1) << " read)\n"
            << "alarms: " << alarms
            << (first_alarm < 0 ? std::string("") : ", first at t=" + num(first_alarm, 2) + " s") << '\n'
            << "latency per frame, ms: infer p50 " << num(percentile(infer, 50), 1) << ", p95 "
            << num(percentile(infer, 95), 1) << "; pre+infer+post p50 " << num(percentile(total, 50), 1)
            << ", p95 " << num(percentile(total, 95), 1) << '\n'
            << "throughput incl. video decode: " << num(fps_done, 1) << " processed frames/s\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(parse_args(argc, argv));
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n\n" << kUsage;
    return 1;
  }
}
