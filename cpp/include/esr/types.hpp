#pragma once

namespace esr {

// Axis-aligned box: top-left corner, width and height, in pixels.
struct Box {
  float x = 0.f;
  float y = 0.f;
  float w = 0.f;
  float h = 0.f;
  float area() const { return (w > 0.f && h > 0.f) ? w * h : 0.f; }
};

struct Detection {
  Box box;
  float score = 0.f;
  int class_id = -1;
};

// Intersection over union; 0 when either box is empty.
float iou(const Box& a, const Box& b);

}  // namespace esr
