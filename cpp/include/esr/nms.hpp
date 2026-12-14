#pragma once

#include <vector>

#include "esr/types.hpp"

namespace esr {

// Greedy non-maximum suppression, highest score first. With class_agnostic = false, boxes of
// different classes never suppress each other.
std::vector<Detection> nms(std::vector<Detection> dets, float iou_threshold, bool class_agnostic);

}  // namespace esr
