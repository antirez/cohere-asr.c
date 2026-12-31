CC ?= cc
CFLAGS ?= -O3 -march=native -Wall -Wextra
CPPFLAGS += -D_POSIX_C_SOURCE=200809L
BLAS_CFLAGS ?= $(shell pkg-config --cflags openblas 2>/dev/null)
BLAS_LIBS ?= $(shell pkg-config --libs openblas 2>/dev/null || echo -lopenblas)
# Use OpenMP for independent CPU loops when available (also works with
# toolchains without OpenMP, e.g. the default Apple clang).
OMP_FLAGS ?= $(shell printf '\043include <omp.h>\nint main(void){return omp_get_max_threads();}\n' | \
                     $(CC) -x c -fopenmp - -o /dev/null 2>/dev/null && echo -fopenmp)
CUDA_HOME ?= /usr/local/cuda
NVCC ?= $(CUDA_HOME)/bin/nvcc
CUDA_ARCH ?= native
ROCM_PATH ?= /opt/rocm
HIPCC ?= $(ROCM_PATH)/bin/hipcc
GPU_ARCH ?= gfx1151
ifneq (,$(filter gfx11%,$(GPU_ARCH)))
HIP_FLAGS += -DCOHERE_GFX11
endif

CORE = build/cohere_asr.o build/beam.o build/timing.o build/checkpoint.o build/audio.o
CLI = build/main.o $(CORE)
HEADERS = internal.h backend.h cohere_asr.h ops.h
.PHONY: all blas cuda rocm metal clean
all: blas
blas: cohere_asr
cuda: cohere_asr_cuda
rocm: cohere_asr_rocm
metal: cohere_asr_metal

build:
	mkdir -p $@
build/%.o: %.c $(HEADERS) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 -c $< -o $@
build/cpu.o: CPPFLAGS += $(BLAS_CFLAGS) $(OMP_FLAGS)
cohere_asr: $(CLI) build/cpu.o
	$(CC) $(LDFLAGS) $^ $(BLAS_LIBS) $(OMP_FLAGS) -lm -o $@
build/cuda.o: gpu.cu gpu_kernels.h gpu_parallel.h gpu_beam.h $(HEADERS) | build
	$(NVCC) -std=c++17 -O3 -arch=$(CUDA_ARCH) -c $< -o $@
cohere_asr_cuda: $(CLI) build/cuda.o
	$(NVCC) $^ -lcublas -o $@
build/rocm.o: gpu.cu gpu_kernels.h gpu_parallel.h $(HEADERS) | build
	$(HIPCC) $(HIP_FLAGS) -std=c++17 -O3 --offload-arch=$(GPU_ARCH) -x hip -c $< -o $@
cohere_asr_rocm: $(CLI) build/rocm.o
	$(HIPCC) $^ -lrocblas -o $@
build/shaders.h: ops.h metal_beam.h gpu_kernels.h shaders.metal | build
	cat $^ | xxd -i > $@
build/metal.o: metal.m build/shaders.h $(HEADERS) | build
	$(CC) -O3 -Wall -Wextra -fobjc-arc -c $< -o $@
cohere_asr_metal: $(CLI) build/metal.o
	$(CC) $^ -framework Foundation -framework Metal -o $@
clean:
	rm -rf build cohere_asr cohere_asr_cuda cohere_asr_rocm cohere_asr_metal libcohere_asr*.a

# Link the archive for one backend with its corresponding libraries above.
libcohere_asr.a: $(CORE) build/cpu.o
	$(AR) rcs $@ $^
libcohere_asr_%.a: $(CORE) build/%.o
	$(AR) rcs $@ $^

MODEL_DIR ?= cohere-transcribe-2.0-nano
PYTHON ?= python3
.PHONY: test test-blas test-cuda test-rocm test-metal test-beam
test: test-blas
test-blas: cohere_asr build/api-blas test-beam
test-cuda: cohere_asr_cuda build/api-cuda test-beam
test-rocm: cohere_asr_rocm build/api-rocm test-beam
test-metal: cohere_asr_metal build/api-metal test-beam test-metal-beam
test-cuda test-rocm: SMOKE_FLAGS = --check-graphs
test-cuda test-metal: SMOKE_FLAGS += --check-beam
test-blas test-cuda test-rocm test-metal:
	./build/api-$(patsubst test-%,%,$@) "$(MODEL_DIR)" "$(MODEL_DIR)/tests/audio/it_it-1694__row_000233.wav"
	$(PYTHON) tests/smoke.py ./$< "$(MODEL_DIR)" $(SMOKE_FLAGS)
	$(PYTHON) tests/regression.py ./$< "$(MODEL_DIR)" --timestamps

.PHONY: test-metal-beam
test-metal-beam: build/test-metal-beam
	./build/test-metal-beam
build/test-metal-beam: tests/metal_beam.m build/metal.o $(HEADERS) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) -std=c11 -fobjc-arc -I. $< build/metal.o \
	    -framework Foundation -framework Metal -o $@

test-beam: build/test-beam
	./build/test-beam
build/test-beam: tests/beam.c build/beam.o $(HEADERS) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) -std=c11 -I. $< build/beam.o -lm -o $@

build/api.o: tests/api.c cohere_asr.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 -I. -c $< -o $@
build/api-blas: build/api.o libcohere_asr.a
	$(CC) $(LDFLAGS) $^ $(BLAS_LIBS) $(OMP_FLAGS) -lm -o $@
build/api-cuda: build/api.o libcohere_asr_cuda.a
	$(NVCC) $^ -lcublas -o $@
build/api-rocm: build/api.o libcohere_asr_rocm.a
	$(HIPCC) $^ -lrocblas -o $@
build/api-metal: build/api.o libcohere_asr_metal.a
	$(CC) $^ -framework Foundation -framework Metal -o $@
