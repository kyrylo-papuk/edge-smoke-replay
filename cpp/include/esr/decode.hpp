#pragma once

#include <vector>

#include "esr/preprocess.hpp"
#include "esr/types.hpp"

namespace esr {

// YOLOX output exported with decode_in_inference off: one row per grid cell, strides 8/16/32 in order,
// each row [cx, cy, log w, log h, obj, cls_0 .. cls_n-1]. cx, cy are offsets inside the cell; obj and
// cls are already passed through a sigmoid. Score = obj * best class score.
std::vector<Detection> decode_yolox(const float* data, int rows, int num_classes, int input_size,
                                    float score_floor, const std::vector<int>& strides = {8, 16, 32});

// Ultralytics YOLO (v8 / 11) ONNX output, channel-first [4 + nc, anchors]: cx, cy, w, h in input
// pixels, then class scores already passed through a sigmoid.
std::vector<Detection> decode_yolo(const float* data, int anchors, int num_classes, float score_floor);

// Maps boxes from model-input pixels back to the original frame and clips them to it.
// Boxes left with less than one pixel inside the frame (they lay in the padding) are removed.
void unletterbox(std::vector<Detection>& dets, const LetterboxInfo& info, int frame_w, int frame_h);

}  // namespace esr
