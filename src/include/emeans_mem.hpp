#pragma once

// The C++ side of emeans_mem.h: where a query's blocks come from.

extern "C" {
#include "emeans_mem.h"
}

namespace duckdb {

class ClientContext;

// The owner of the blocks of the connection's running query (emeans_block_own). It lives as long as the connection.
emeans_blocks *QueryBlocks(ClientContext &context);

} // namespace duckdb
