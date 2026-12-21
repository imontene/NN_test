CC := gcc
CFLAGS := -O3 -march=native -std=c11 -fopenmp -Wall -Wextra

all: build/test_kernels.exe build/dae_asm.exe

build/test_kernels.exe: test_kernels.c kernels_sse.S kernels.h
	@mkdir -p build
	$(CC) -O2 -std=c11 -Wall -Wextra test_kernels.c kernels_sse.S -o build/test_kernels.exe -lm

build/dae_asm.exe: main.c kernels_sse.S kernels.h
	@mkdir -p build
	$(CC) $(CFLAGS) main.c kernels_sse.S -o build/dae_asm.exe -lm

test: build/test_kernels.exe
	./build/test_kernels.exe

clean:
	rm -rf build
