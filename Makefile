CUDA_HOME ?= /usr/local/cuda
NVCC      := $(CUDA_HOME)/bin/nvcc
CXX       := g++
SM_ARCH   ?= sm_90

CUDA_INC  := -I$(CUDA_HOME)/include
CUDA_LIB  := -L$(CUDA_HOME)/lib64 -Xlinker -rpath,$(CUDA_HOME)/lib64
CXXFLAGS  := -O3 -std=c++17 -pthread -Iinclude -Iinclude/ugds $(CUDA_INC)
NVCCFLAGS := -O3 -std=c++17 -arch=$(SM_ARCH) -Iinclude -Iinclude/ugds $(CUDA_INC)
LDFLAGS   := $(CUDA_LIB) -lcudart -lcufile -lpthread

CORE_OBJS := build/gpu_verify.o build/ugds_uring_zc.o build/ugds_cufile.o build/ugds_posix.o build/ugds_spdk_p2p.o

.PHONY: all kmod clean

all: build/ugds_bench build/kv_prefetch_demo

build:
	mkdir -p build

build/gpu_verify.o: src/gpu_verify.cu include/ugds/ugds_engine.h include/ugds/ugds_types.h | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/ugds_bench.o: src/ugds_bench.cu include/ugds/ugds_engine.h include/ugds/ugds_types.h | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/kv_prefetch_demo.o: examples/kv_prefetch_demo.cu include/ugds/block_store.h include/ugds/ugds_engine.h | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/%.o: src/%.cpp include/ugds/ugds_engine.h include/ugds/ugds_types.h include/ugds/stripe_mapper.h include/ugds/io_uring_lite.h | build
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/ugds_bench: $(CORE_OBJS) build/ugds_bench.o
	$(NVCC) -arch=$(SM_ARCH) $^ -o $@ $(LDFLAGS)

build/kv_prefetch_demo: build/gpu_verify.o build/ugds_uring_zc.o build/kv_prefetch_demo.o
	$(NVCC) -arch=$(SM_ARCH) $^ -o $@ $(CUDA_LIB) -lcudart -lpthread

kmod:
	$(MAKE) -C kmod all

clean:
	rm -rf build
	$(MAKE) -C kmod clean
