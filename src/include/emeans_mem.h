#pragma once

// Large buffers: the input matrices, the aggregate's points and the core's workspace.
//
// A block comes from the database's buffer manager (src/cpp/emeans_mem.cpp): it counts against
// memory_limit, an allocation past the limit fails with DuckDB's out-of-memory message instead of taking
// the process down, and a block that is not pinned may be written to temp_directory when memory runs short
// and read back on the next pin.
//
// A block is pinned when allocated. Its data pointer is valid only while it is pinned; a pin may move it.
// Blocks are not thread safe: one thread uses a block at a time. The exception is emeans_block_read, which
// leaves the block as it is, so several threads may read one block with it at once.

#include "emeans.h"

#include <stddef.h>

typedef struct emeans_mem emeans_mem; // a database's buffer manager
typedef struct emeans_block emeans_block;
typedef struct emeans_blocks emeans_blocks; // the blocks a connection's running query owns

// A pinned block of `bytes` bytes (contents undefined), or NULL with a message in err (EMEANS_ERR_LEN).
emeans_block *emeans_block_alloc(emeans_mem *mem, size_t bytes, char *err);
void *emeans_block_data(emeans_block *b); // NULL while unpinned
// Pins an unpinned block, reading it back if it was spilled. Returns 0, or 1 with a message in err.
int emeans_block_pin(emeans_block *b, char *err);
void emeans_block_unpin(emeans_block *b);
void emeans_block_free(emeans_block *b); // NULL is ignored

// Makes the query the block's owner: when the query ends, with a result or an error, the block's memory goes back
// to the buffer manager even if nobody frees the block. A block freed before that leaves its owner; one freed after
// it is still valid to free. For blocks in aggregate states, which DuckDB does not always destroy after an error.
// NULL for owner changes nothing.
void emeans_block_own(emeans_blocks *owner, emeans_block *b);

// Calls fn on the block's data under a pin of the call's own, whether or not the block is pinned. Returns fn's
// result, or 1 with a message in err when the block cannot be read back.
typedef int (*emeans_read_fn)(const void *data, void *arg);
int emeans_block_read(const emeans_block *b, emeans_read_fn fn, void *arg, char *err);

// An allocator for emeans_fit's workspace (emeans_params.allocator) that takes it from mem.
emeans_allocator emeans_mem_allocator(emeans_mem *mem);
