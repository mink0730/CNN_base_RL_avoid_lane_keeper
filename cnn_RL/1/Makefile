CXX := q++ -Vgcc_ntoaarch64le_cxx
CXXFLAGS := -std=gnu++17 -Wall -Wextra -Wpedantic -O2
CPPFLAGS := -Iinclude
BIN_DIR := build/aarch64le

PROGRAMS := \
	$(BIN_DIR)/motor_min \
	$(BIN_DIR)/servo_center_min \
	$(BIN_DIR)/led_min \
	$(BIN_DIR)/ultrasonic_min \
	$(BIN_DIR)/camera_imx708_min \
	$(BIN_DIR)/camera_resolution_probe \
	$(BIN_DIR)/sonar_server

.PHONY: all clean
.PHONY: lane_preview avoid_drive sonar_server

OPENCV_CPPFLAGS ?= -I$(QNX_TARGET)/usr/include/opencv4
OPENCV_LIBS ?= -lopencv_imgcodecs -lopencv_imgproc -lopencv_core

all: $(PROGRAMS)

lane_preview: $(BIN_DIR)/lane_preview

# O-7 final policy: lane following + obstacle avoidance (needs ../rl_common/policy_avoid.bin at run time)
avoid_drive: $(BIN_DIR)/avoid_drive

$(BIN_DIR)/avoid_drive: examples/avoid_drive.cpp src/qnx_gpio.cpp include/qnx_gpio.hpp include/sonar_ipc.hpp $(wildcard ../rl_common/*.hpp) | $(BIN_DIR)
	$(CXX) $(CPPFLAGS) -I../rl_common $(OPENCV_CPPFLAGS) $(CXXFLAGS) -O3 -o $@ examples/avoid_drive.cpp src/qnx_gpio.cpp -lcamapi $(OPENCV_LIBS)

# HC-SR04 server for avoid_drive --sonar-ipc (QNX message passing, include/sonar_ipc.hpp)
sonar_server: $(BIN_DIR)/sonar_server

$(BIN_DIR)/sonar_server: examples/sonar_server.cpp src/qnx_gpio.cpp include/qnx_gpio.hpp include/sonar_ipc.hpp | $(BIN_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -o $@ examples/sonar_server.cpp src/qnx_gpio.cpp

$(BIN_DIR)/lane_preview: examples/lane_preview.cpp | $(BIN_DIR)
	$(CXX) $(CPPFLAGS) $(OPENCV_CPPFLAGS) $(CXXFLAGS) -o $@ $< -lcamapi $(OPENCV_LIBS)

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(BIN_DIR)/motor_min: examples/motor_min.cpp | $(BIN_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -o $@ $<

$(BIN_DIR)/servo_center_min: examples/servo_center_min.cpp | $(BIN_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -o $@ $<

$(BIN_DIR)/led_min: examples/led_min.cpp src/qnx_gpio.cpp include/qnx_gpio.hpp | $(BIN_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -o $@ examples/led_min.cpp src/qnx_gpio.cpp

$(BIN_DIR)/ultrasonic_min: examples/ultrasonic_min.cpp src/qnx_gpio.cpp include/qnx_gpio.hpp | $(BIN_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -o $@ examples/ultrasonic_min.cpp src/qnx_gpio.cpp

$(BIN_DIR)/camera_imx708_min: examples/camera_imx708_min.cpp include/nv12_bitmap.hpp | $(BIN_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -o $@ $< -lcamapi

$(BIN_DIR)/camera_resolution_probe: examples/camera_resolution_probe.cpp include/nv12_bitmap.hpp | $(BIN_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -o $@ $< -lcamapi

clean:
	rm -rf build

