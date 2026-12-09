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
WAYLAND_SCANNER ?= wayland-scanner
KEYBOARD_XML = protocols/virtual-keyboard-unstable-v1.xml
ifneq (,$(filter gfx11%,$(GPU_ARCH)))
HIP_FLAGS += -DCOHERE_GFX11
endif

CORE = build/cohere_asr.o build/timing.o build/checkpoint.o build/audio.o
CLI = build/main.o $(CORE)
HEADERS = internal.h backend.h cohere_asr.h ops.h
.PHONY: all blas cuda rocm metal dictation clean
all: blas
blas: cohere_asr
cuda: cohere_asr_cuda
rocm: cohere_asr_rocm
metal: cohere_asr_metal
dictation: cohere_asr_dictation

build:
	mkdir -p $@
build/%.o: %.c $(HEADERS) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 -c $< -o $@
build/cpu.o: CPPFLAGS += $(BLAS_CFLAGS) $(OMP_FLAGS)
cohere_asr: $(CLI) build/cpu.o
	$(CC) $(LDFLAGS) $^ $(BLAS_LIBS) $(OMP_FLAGS) -lm -o $@
build/dictation.o: CPPFLAGS += $(shell pkg-config --cflags libpipewire-0.3)
build/dictation.o build/dictation_wayland.o: dictation_wayland.h
build/virtual-keyboard-client.h: $(KEYBOARD_XML) | build
	$(WAYLAND_SCANNER) client-header $< $@
build/virtual-keyboard-protocol.c: $(KEYBOARD_XML) | build
	$(WAYLAND_SCANNER) private-code $< $@
build/virtual-keyboard-protocol.o: build/virtual-keyboard-protocol.c
	$(CC) $(CPPFLAGS) $(CFLAGS) $(shell pkg-config --cflags wayland-client) -std=c11 -c $< -o $@
build/dictation_wayland.o: build/virtual-keyboard-client.h
build/dictation_wayland.o: CPPFLAGS += $(shell pkg-config --cflags wayland-client xkbcommon)
cohere_asr_dictation: build/dictation.o build/dictation_wayland.o build/virtual-keyboard-protocol.o libcohere_asr.a
	$(CC) $(LDFLAGS) $^ $(BLAS_LIBS) $(OMP_FLAGS) $(shell pkg-config --libs libpipewire-0.3 wayland-client xkbcommon) -lm -o $@
build/cuda.o: gpu.cu gpu_kernels.h $(HEADERS) | build
	$(NVCC) -std=c++17 -O3 -arch=$(CUDA_ARCH) -c $< -o $@
cohere_asr_cuda: $(CLI) build/cuda.o
	$(NVCC) $^ -lcublas -o $@
build/rocm.o: gpu.cu gpu_kernels.h $(HEADERS) | build
	$(HIPCC) $(HIP_FLAGS) -std=c++17 -O3 --offload-arch=$(GPU_ARCH) -x hip -c $< -o $@
cohere_asr_rocm: $(CLI) build/rocm.o
	$(HIPCC) $^ -lrocblas -o $@
build/shaders.h: ops.h gpu_kernels.h shaders.metal | build
	cat $^ | xxd -i > $@
build/metal.o: metal.m build/shaders.h $(HEADERS) | build
	$(CC) -O3 -Wall -Wextra -fobjc-arc -c $< -o $@
cohere_asr_metal: $(CLI) build/metal.o
	$(CC) $^ -framework Foundation -framework Metal -o $@
clean:
	rm -rf build cohere_asr cohere_asr_dictation cohere_asr_cuda cohere_asr_rocm cohere_asr_metal libcohere_asr*.a

# Link the archive for one backend with its corresponding libraries above.
libcohere_asr.a: $(CORE) build/cpu.o
	$(AR) rcs $@ $^
libcohere_asr_%.a: $(CORE) build/%.o
	$(AR) rcs $@ $^

MODEL_DIR ?= cohere-transcribe-2.0-nano
PYTHON ?= python3
.PHONY: test test-blas test-cuda test-rocm test-metal test-dictation test-dictation-wayland
test: test-blas
test-dictation: cohere_asr_dictation
	dbus-run-session -- $(PYTHON) tests/dictation.py ./cohere_asr_dictation "$(MODEL_DIR)"
build/test-typing: tests/typing.c dictation_wayland.h build/dictation_wayland.o build/virtual-keyboard-protocol.o
	$(CC) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) -std=c11 -I. $< $(filter %.o,$^) $(shell pkg-config --libs wayland-client xkbcommon) -o $@
test-dictation-wayland: cohere_asr_dictation build/test-typing
	dbus-run-session -- $(PYTHON) tests/dictation.py ./cohere_asr_dictation "$(MODEL_DIR)" --wayland ./build/test-typing
test-blas: cohere_asr build/api-blas
test-cuda: cohere_asr_cuda build/api-cuda
test-rocm: cohere_asr_rocm build/api-rocm
test-metal: cohere_asr_metal build/api-metal
test-cuda test-rocm: SMOKE_FLAGS = --check-graphs
test-blas test-cuda test-rocm test-metal:
	./build/api-$(patsubst test-%,%,$@) "$(MODEL_DIR)" "$(MODEL_DIR)/tests/audio/it_it-1694__row_000233.wav"
	$(PYTHON) tests/smoke.py ./$< "$(MODEL_DIR)" $(SMOKE_FLAGS)
	$(PYTHON) tests/regression.py ./$< "$(MODEL_DIR)" --timestamps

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
