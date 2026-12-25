CXX       ?= g++
CXXFLAGS  ?= -O2
ALL_FLAGS := $(CXXFLAGS) -std=c++17 -Wall -Wextra -I include -MMD -MP

BUILD_DIR := build
LIB       := libtinytransformer.a
TARGET    := tinytransformer
TESTS     := $(BUILD_DIR)/run_tests

SRCS := $(wildcard src/*.cpp)
OBJS := $(patsubst src/%.cpp, $(BUILD_DIR)/%.o, $(SRCS))

.PHONY: all lib test sanitize clean

all: $(TARGET)

lib: $(LIB)

test: $(TESTS)
	./$(TESTS)

# Rebuilds everything with memory and undefined-behaviour checks, then runs the tests.
sanitize:
	$(MAKE) clean
	$(MAKE) test CXXFLAGS="-O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all"
	$(MAKE) clean

$(LIB): $(OBJS)
	ar rcs $@ $^

$(TARGET): $(BUILD_DIR)/main.o $(LIB)
	$(CXX) $(ALL_FLAGS) $< -L. -ltinytransformer -o $@

$(TESTS): $(BUILD_DIR)/tests.o $(LIB)
	$(CXX) $(ALL_FLAGS) $< -L. -ltinytransformer -o $@

$(BUILD_DIR)/%.o: src/%.cpp | $(BUILD_DIR)
	$(CXX) $(ALL_FLAGS) -c $< -o $@

$(BUILD_DIR)/main.o: examples/demo.cpp | $(BUILD_DIR)
	$(CXX) $(ALL_FLAGS) -c $< -o $@

$(BUILD_DIR)/tests.o: tests/tests.cpp | $(BUILD_DIR)
	$(CXX) $(ALL_FLAGS) -c $< -o $@

$(BUILD_DIR):
	mkdir -p $@

clean:
	rm -rf $(BUILD_DIR) $(LIB) $(TARGET)

-include $(wildcard $(BUILD_DIR)/*.d)
