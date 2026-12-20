CC ?= gcc
CFLAGS ?= -O3 -march=native -std=c11 -fopenmp -Wall -Wextra
LDFLAGS ?= -lm
TARGET = build/fashion_cnn_asm
TEST_TARGET = build/test_kernels

all: $(TARGET)

$(TARGET): main.c kernels_sse.S kernels.h
	mkdir -p build
	$(CC) $(CFLAGS) main.c kernels_sse.S -o $(TARGET) $(LDFLAGS)

test: test_kernels.c kernels_sse.S kernels.h
	mkdir -p build
	$(CC) -O2 -std=c11 -Wall -Wextra test_kernels.c kernels_sse.S -o $(TEST_TARGET) $(LDFLAGS)
	./$(TEST_TARGET)

clean:
	rm -rf build

.PHONY: all test clean
