CXX ?= g++
CXXFLAGS ?= -O3 -march=native -std=c++17 -fopenmp -Wall -Wextra
TARGET = build/mnist_mlp

all: $(TARGET)

$(TARGET): main.cpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) main.cpp -o $(TARGET)

clean:
	rm -rf build

.PHONY: all clean
