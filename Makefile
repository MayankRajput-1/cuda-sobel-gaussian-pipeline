NVCC := nvcc
NVCC_FLAGS := -O3 -std=c++17 -arch=sm_75
TARGET := bin/cuda_batch_processor
SRC := src/main.cu

all: $(TARGET)

$(TARGET): $(SRC)
	mkdir -p bin
	$(NVCC) $(NVCC_FLAGS) $(SRC) -o $(TARGET)

clean:
	rm -rf bin data/input/*.pgm data/output/*.pgm logs/*.log

.PHONY: all clean
