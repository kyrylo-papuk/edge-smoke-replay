cmake_minimum_required(VERSION 3.20)
project(edge_smoke_replay LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(ESR_BUILD_APP "Build the smoke_replay CLI (needs ONNX Runtime)" ON)
option(ESR_BUILD_TESTS "Build the unit tests" ON)

# OpenCV: use its CMake package when present (CI installs libopencv-dev); otherwise link the
# module libraries directly (a minimal install has headers and .so files but no CMake config).
find_package(OpenCV QUIET COMPONENTS core imgproc videoio imgcodecs)
if(OpenCV_FOUND)
  set(ESR_OPENCV_INCLUDE ${OpenCV_INCLUDE_DIRS})
  set(ESR_OPENCV_CORE opencv_core opencv_imgproc)
  set(ESR_OPENCV_IO opencv_videoio opencv_imgcodecs)
else()
  find_path(ESR_OPENCV_INCLUDE opencv2/core.hpp PATH_SUFFIXES opencv4 REQUIRED)
  foreach(m core imgproc videoio imgcodecs)
    find_library(ESR_OPENCV_${m} opencv_${m} REQUIRED)
  endforeach()
  set(ESR_OPENCV_CORE ${ESR_OPENCV_core} ${ESR_OPENCV_imgproc})
  set(ESR_OPENCV_IO ${ESR_OPENCV_videoio} ${ESR_OPENCV_imgcodecs})
endif()

add_library(esr_core
  cpp/src/preprocess.cpp
  cpp/src/decode.cpp
  cpp/src/nms.cpp
  cpp/src/temporal.cpp)
target_include_directories(esr_core PUBLIC cpp/include)
target_include_directories(esr_core SYSTEM PUBLIC ${ESR_OPENCV_INCLUDE})
target_link_libraries(esr_core PUBLIC ${ESR_OPENCV_CORE})
target_compile_options(esr_core PRIVATE -Wall -Wextra -Wpedantic)

if(ESR_BUILD_APP)
  set(ONNXRUNTIME_ROOT "${CMAKE_SOURCE_DIR}/third_party/onnxruntime" CACHE PATH "Prebuilt ONNX Runtime")
  find_path(ORT_INCLUDE_DIR onnxruntime_cxx_api.h PATHS ${ONNXRUNTIME_ROOT}/include NO_DEFAULT_PATH)
  find_library(ORT_LIBRARY onnxruntime PATHS ${ONNXRUNTIME_ROOT}/lib NO_DEFAULT_PATH)
  if(NOT ORT_INCLUDE_DIR OR NOT ORT_LIBRARY)
    message(FATAL_ERROR "ONNX Runtime not found in ${ONNXRUNTIME_ROOT}. Run scripts/fetch_onnxruntime.sh")
  endif()
  add_executable(smoke_replay cpp/src/main.cpp cpp/src/detector.cpp)
  target_include_directories(smoke_replay PRIVATE ${ORT_INCLUDE_DIR})
  target_link_libraries(smoke_replay PRIVATE esr_core ${ORT_LIBRARY} ${ESR_OPENCV_IO})
  target_compile_options(smoke_replay PRIVATE -Wall -Wextra)
  set_target_properties(smoke_replay PROPERTIES BUILD_RPATH "${ONNXRUNTIME_ROOT}/lib")
endif()

if(ESR_BUILD_TESTS)
  include(FetchContent)
  FetchContent_Declare(Catch2
    URL https://github.com/catchorg/Catch2/archive/refs/tags/v3.7.1.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_MakeAvailable(Catch2)
  enable_testing()
  add_executable(esr_tests
    cpp/tests/test_preprocess.cpp
    cpp/tests/test_decode.cpp
    cpp/tests/test_nms.cpp
    cpp/tests/test_temporal.cpp)
  target_link_libraries(esr_tests PRIVATE esr_core Catch2::Catch2WithMain)
  include(Catch)
  catch_discover_tests(esr_tests)
endif()
