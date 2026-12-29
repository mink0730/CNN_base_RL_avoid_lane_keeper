# QNX programs (QNX SDP 8.0 environment loaded):   make            -> build/aarch64le/
# Host unit tests (g++, OpenCV 4):                 make test       -> build/host/
CXX := q++ -Vgcc_ntoaarch64le_cxx
CXXFLAGS := -std=gnu++17 -Wall -Wextra -Wpedantic -O3
CPPFLAGS := -Iinclude
OPENCV_CPPFLAGS ?= -I$(QNX_TARGET)/usr/include/opencv4
OPENCV_LIBS ?= -lopencv_imgcodecs -lopencv_imgproc -lopencv_core
BIN := build/aarch64le

APPS := $(BIN)/avoid_drive $(BIN)/sonar_server
CHECKS := $(addprefix $(BIN)/,motor_min servo_center_min led_min ultrasonic_min camera_imx708_min lane_preview)
HEADERS := $(wildcard include/*.hpp)

.PHONY: all checks test clean
all: $(APPS)
checks: $(CHECKS)

$(BIN)/avoid_drive: app/avoid_drive.cpp src/qnx_gpio.cpp $(HEADERS) | $(BIN)
	$(CXX) $(CPPFLAGS) $(OPENCV_CPPFLAGS) $(CXXFLAGS) -o $@ $(filter %.cpp,$^) -lcamapi $(OPENCV_LIBS)

$(BIN)/sonar_server: app/sonar_server.cpp src/qnx_gpio.cpp $(HEADERS) | $(BIN)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -o $@ $(filter %.cpp,$^)

$(BIN)/motor_min $(BIN)/servo_center_min: $(BIN)/%: device_checks/%.cpp | $(BIN)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -o $@ $<

$(BIN)/led_min $(BIN)/ultrasonic_min: $(BIN)/%: device_checks/%.cpp src/qnx_gpio.cpp $(HEADERS) | $(BIN)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -o $@ $(filter %.cpp,$^)

$(BIN)/camera_imx708_min: device_checks/camera_imx708_min.cpp $(HEADERS) | $(BIN)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -o $@ $< -lcamapi

$(BIN)/lane_preview: device_checks/lane_preview.cpp $(HEADERS) | $(BIN)
	$(CXX) $(CPPFLAGS) $(OPENCV_CPPFLAGS) $(CXXFLAGS) -o $@ $< -lcamapi $(OPENCV_LIBS)

# ----- host unit tests: the C++ code must reproduce the Python side ------------------------------
HOST_CXX ?= g++
HOST_FLAGS := -std=c++17 -O3 -Wall -Wextra -Werror -Iinclude
HOST := build/host
TESTS := preprocess_test sonar_test hsv_test policy_test

$(HOST)/%: tests/%.cpp $(HEADERS) | $(HOST)
	$(HOST_CXX) $(HOST_FLAGS) $< -o $@

$(HOST)/hsv_test: tests/hsv_test.cpp $(HEADERS) | $(HOST)
	$(HOST_CXX) $(HOST_FLAGS) $(shell pkg-config --cflags opencv4) $< -o $@ -lopencv_imgproc -lopencv_core

test: $(addprefix $(HOST)/,$(TESTS))
	$(HOST)/preprocess_test tests/preprocess_golden.bin
	$(HOST)/sonar_test tests/sonar_golden.bin
	$(HOST)/hsv_test tests/hsv_golden.bin
	$(HOST)/policy_test ../models/avoid.bin tests/policy_io.bin

$(BIN) $(HOST):
	mkdir -p $@

clean:
	rm -rf build
