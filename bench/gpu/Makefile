# Phase 7 benchmarks (docs/PLAN.md, "GPU"). Manual, macOS only.
ROOT := ../..
CORE := $(ROOT)/src/core/recipe.c $(ROOT)/src/core/rng.c $(ROOT)/src/core/assign.c $(ROOT)/src/core/parallel.c \
	$(ROOT)/src/core/emeans.c $(ROOT)/src/core/seed.c $(ROOT)/src/core/geo.c $(ROOT)/src/core/spatial.c

.PHONY: profile metal mlx
profile:
	cc -std=c11 -O2 -I$(ROOT)/src/include profile.c $(CORE) -DEMEANS_USE_ACCELERATE -framework Accelerate -lm \
		-o $(ROOT)/build/gpu_profile && $(ROOT)/build/gpu_profile
metal:
	clang++ -std=c++17 -O2 -fobjc-arc metal_step.mm -framework Foundation -framework Metal \
		-framework MetalPerformanceShaders -o $(ROOT)/build/gpu_metal_step && $(ROOT)/build/gpu_metal_step
mlx:
	uv run --quiet --no-project --python 3.12 --with mlx --with numpy python mlx_step.py
