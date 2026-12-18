#pragma once

// The GPU step backend (docs/PLAN.md, phase 7): an emeans_backend (emeans.h) that runs each whole step on the
// GPU, through Metal on Apple silicon (src/gpu/emeans_metal.mm, in builds with EMEANS_GPU). Other builds link
// src/gpu/emeans_gpu_none.c, where there is no backend.
//
// Results are not the CPU's bits: the GPU sums and computes the objective in float32, so labels can differ on
// float32 near-ties and objectives in the last digits. A fit is deterministic on one device.

#include "emeans.h"

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Steps with less work than this (B x k x d) run on the CPU under SET emeans_gpu = 'auto': below it the GPU's
// fixed cost per step outweighs its speed (bench/gpu, Apple M5 Pro).
#define EMEANS_GPU_MIN_WORK 1e7

// The backend, or NULL when the build has none or the machine has no GPU. Its begin fails with EMEANS_OOM when
// the rows or a step's buffers do not fit the device's largest buffer, and with EMEANS_INVALID beyond 2^32 rows.
const emeans_backend *emeans_gpu_backend(void);

// Writes the device's name, or "none", to name (len bytes).
void emeans_gpu_name(char *name, size_t len);

#ifdef __cplusplus
}
#endif
