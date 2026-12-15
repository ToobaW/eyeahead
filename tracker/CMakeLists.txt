cmake_minimum_required(VERSION 3.20)
project(eyeahead_tracker LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(EYEAHEAD_BUILD_APPS "Build the OpenCV apps (tracker, DrivFace check)" ON)
option(EYEAHEAD_BUILD_TESTS "Build the GoogleTest suite" ON)

find_package(Eigen3 3.3 REQUIRED NO_MODULE)

# The filter and camera model depend only on Eigen, so they build and test without OpenCV.
add_library(eyeahead_core src/ekf.cpp src/camera.cpp)
target_include_directories(eyeahead_core PUBLIC include)
target_link_libraries(eyeahead_core PUBLIC Eigen3::Eigen)
target_compile_options(eyeahead_core PRIVATE -Wall -Wextra -Wpedantic)

if(EYEAHEAD_BUILD_APPS)
  find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs objdetect videoio)
  add_library(eyeahead_vision src/detector.cpp)
  target_include_directories(eyeahead_vision PUBLIC include)
  target_link_libraries(eyeahead_vision PUBLIC eyeahead_core ${OpenCV_LIBS})
  target_compile_options(eyeahead_vision PRIVATE -Wall -Wextra -Wpedantic)

  add_executable(eyeahead_track apps/track.cpp)
  target_link_libraries(eyeahead_track PRIVATE eyeahead_vision)
endif()

if(EYEAHEAD_BUILD_TESTS)
  find_package(GTest REQUIRED)
  enable_testing()
  add_executable(eyeahead_tests tests/test_ekf.cpp tests/test_camera.cpp)
  target_link_libraries(eyeahead_tests PRIVATE eyeahead_core GTest::gtest_main)
  include(GoogleTest)
  gtest_discover_tests(eyeahead_tests)
endif()
