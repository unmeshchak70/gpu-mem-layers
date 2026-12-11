EXECUTABLE := bp_bench
LDFLAGS=-L/usr/local/cuda-11.7/lib64/ -lcudart
CU_FILES   := bp_bench.cu baselines.cu buffer_pool/buffer_pool.cu \
            buffer_pool/sharded_buffer_pool.cu buffer_pool/lru_cache.cu \
            buffer_pool/lfu_cache.cu
CU_DEPS    :=
CC_FILES   := baselines.h pkm/CycleTimer.h buffer_pool/buffer_pool.h \
           buffer_pool/sharded_buffer_pool.h buffer_pool/lru_cache.h \
           buffer_pool/lfu_cache.h

LOGS	   := logs

all: $(EXECUTABLE)

###########################################################

ARCH=$(shell uname | sed -e 's/-.*//g')
OBJDIR=objs
CXX=g++-11 -m64
CXXFLAGS=-O3 -Wall -g
HOSTNAME=$(shell hostname)

LIBS       :=
FRAMEWORKS :=

NVCCFLAGS=-O3 -std=c++17 -arch=sm_75 -ccbin /usr/bin/g++-11 -Xcompiler=-pthread
LIBS += GL glut cudart

LDLIBS  := $(addprefix -l, $(LIBS))
LDFRAMEWORKS := $(addprefix -framework , $(FRAMEWORKS))

NVCC=nvcc


.PHONY: dirs clean

default: $(EXECUTABLE)

dirs:
		mkdir -p $(OBJDIR)/

clean:
		rm -rf $(OBJDIR) *~ $(EXECUTABLE) $(LOGS) *.ppm

export: $(EXFILES)
	cp -p $(EXFILES) $(STARTER)


$(EXECUTABLE): $(CU_FILES) $(CU_DEPS)
		TMPDIR="$(CURDIR)" $(NVCC) $(NVCCFLAGS) $(CU_FILES) -o $@




$(OBJDIR)/%.o: %.cpp
		$(CXX) $< $(CXXFLAGS) -c -o $@

$(OBJDIR)/%.o: %.cu
		$(NVCC) $< $(NVCCFLAGS) -c -o $@