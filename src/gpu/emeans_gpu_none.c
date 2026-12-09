// A build without a GPU backend (no EMEANS_GPU): emeans_gpu.h's functions say there is none.
#include "emeans_gpu.h"

#include <stddef.h>
#include <stdio.h>

const emeans_backend *emeans_gpu_backend(void) {
	return NULL;
}

void emeans_gpu_name(char *name, size_t len) {
	snprintf(name, len, "none");
}
