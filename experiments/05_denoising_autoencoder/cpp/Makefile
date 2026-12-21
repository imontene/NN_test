CXX := g++
CXXFLAGS := -O3 -march=native -std=c++17 -fopenmp -Wall -Wextra

all: build/dae.exe

build/dae.exe: main.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) main.cpp -o build/dae.exe

clean:
	rm -rf build
