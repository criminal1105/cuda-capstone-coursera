# Build file for the CUDA batch image-processing capstone.
#
#   make            build bin/gpu_image_pipeline
#   make test       build and run the CPU unit tests (no GPU needed)
#   make run        build and run the full demo (same as ./run.sh)
#   make format     reformat sources with clang-format (Google style)
#   make clean      remove build products
#
# GTX 1650 (Turing, TU117) has compute capability 7.5. Override with
# `make ARCH=sm_86` etc. for other cards.

NVCC ?= nvcc
CXX ?= g++
ARCH ?= sm_75

CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -I.
NVCCFLAGS := -std=c++17 -O2 -arch=$(ARCH) -lineinfo -I. \
             -Xcompiler -Wall,-Wextra

BUILD := build
BIN := bin
TARGET := $(BIN)/gpu_image_pipeline
TEST_TARGET := $(BIN)/cpu_reference_test

HOST_OBJS := $(BUILD)/main.o $(BUILD)/image.o $(BUILD)/cpu_reference.o
CUDA_OBJS := $(BUILD)/gpu_kernels.o $(BUILD)/batch_processor.o
HEADERS := $(wildcard src/*.h)

.PHONY: all test run format clean

all: $(TARGET)

$(TARGET): $(HOST_OBJS) $(CUDA_OBJS)
	@mkdir -p $(BIN)
	$(NVCC) -arch=$(ARCH) -o $@ $^

$(BUILD)/%.o: src/%.cc $(HEADERS)
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/%.o: src/%.cu $(HEADERS)
	@mkdir -p $(BUILD)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(TEST_TARGET): tests/cpu_reference_test.cc $(BUILD)/image.o \
                $(BUILD)/cpu_reference.o $(HEADERS)
	@mkdir -p $(BIN)
	$(CXX) $(CXXFLAGS) tests/cpu_reference_test.cc $(BUILD)/image.o \
	    $(BUILD)/cpu_reference.o -o $@

test: $(TEST_TARGET)
	./$(TEST_TARGET)

run: all
	./run.sh

format:
	clang-format -i src/*.cc src/*.cu src/*.h tests/*.cc

clean:
	rm -rf $(BUILD) $(BIN)
