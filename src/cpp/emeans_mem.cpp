// emeans_mem.h on DuckDB's buffer manager. A block is temporary memory (MemoryTag::EXTENSION) registered
// with can_destroy = false, so while unpinned the buffer manager may write it to temp_directory rather
// than drop it. Exceptions stay on this side: the C callers get NULL or 1 and DuckDB's message.

#include "duckdb.hpp"
#include "duckdb/common/error_data.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/client_context_state.hpp"
#include "duckdb/main/settings.hpp"
#include "duckdb/storage/buffer_manager.hpp"
#include "duckdb/storage/temporary_memory_manager.hpp"

#include "emeans_mem.hpp"

#include <cstdio>
#include <functional>
#include <mutex>
#include <thread>

class BlockList;

struct emeans_block {
	duckdb::BufferManager &manager;
	duckdb::shared_ptr<duckdb::BlockHandle> block;
	duckdb::BufferHandle pin;
	// The list of the owning query that the block is on, and its neighbours there.
	BlockList *list = nullptr;
	emeans_block *prev = nullptr;
	emeans_block *next = nullptr;
};

// Blocks of one query, on a list through the blocks. Aligned, so that lists side by side do not share a cache line:
// 128 bytes, the line of Apple silicon.
class alignas(128) BlockList {
public:
	void Add(emeans_block *b) {
		std::lock_guard<std::mutex> guard(lock);
		b->list = this;
		b->next = first;
		if (first) {
			first->prev = b;
		}
		first = b;
	}

	void Remove(emeans_block *b) {
		std::lock_guard<std::mutex> guard(lock);
		(b->prev ? b->prev->next : first) = b->next;
		if (b->next) {
			b->next->prev = b->prev;
		}
	}

	// Gives back the blocks' memory and takes them off the list; the emeans_blocks stay valid to free.
	void Release() {
		std::lock_guard<std::mutex> guard(lock);
		while (first) {
			auto b = first;
			first = b->next;
			b->list = nullptr;
			b->prev = b->next = nullptr;
			b->pin.Destroy();
			b->block.reset();
		}
	}

private:
	std::mutex lock;
	emeans_block *first = nullptr;
};

// The blocks of the connection's running query. DuckDB calls QueryEnd once the query's tasks have finished, so no
// callback is using a block then. A prepared statement's plan may keep its states for longer, and frees their blocks
// later: so QueryEnd gives back the memory and leaves the emeans_block itself (about a hundred bytes, which stay
// behind for a state that DuckDB never destroys).
struct emeans_blocks : public duckdb::ClientContextState {
	~emeans_blocks() override {
		ReleaseAll();
	}
	void QueryEnd() override {
		ReleaseAll();
	}

	// A thread adds to a list of its own, or nearly: with one list, a GROUP BY of many small groups on 16 threads
	// took twice as long, waiting for its lock.
	void Add(emeans_block *b) {
		lists[std::hash<std::thread::id>()(std::this_thread::get_id()) % N_LISTS].Add(b);
	}

private:
	static constexpr size_t N_LISTS = 61; // prime, as thread ids may be aligned addresses

	void ReleaseAll() {
		for (auto &list : lists) {
			list.Release();
		}
	}

	BlockList lists[N_LISTS];
};

namespace duckdb {

emeans_blocks *QueryBlocks(ClientContext &context) {
	return context.registered_state->GetOrCreate<emeans_blocks>("emeans_blocks").get();
}

} // namespace duckdb

static void set_error(char *err, std::exception &e) {
	std::snprintf(err, EMEANS_ERR_LEN, "%s", duckdb::ErrorData(e).RawMessage().c_str());
}

extern "C" emeans_block *emeans_block_alloc(emeans_mem *mem, size_t bytes, char *err) {
	auto &manager = *reinterpret_cast<duckdb::BufferManager *>(mem);
	try {
		auto pin = manager.Allocate(duckdb::MemoryTag::EXTENSION, bytes ? bytes : 1, false);
		auto block = pin.GetBlockHandle();
		return new emeans_block {manager, std::move(block), std::move(pin)};
	} catch (std::exception &e) {
		set_error(err, e);
		return nullptr;
	}
}

extern "C" void *emeans_block_data(emeans_block *b) {
	return b->pin.IsValid() ? b->pin.GetDataMutable() : nullptr;
}

extern "C" int emeans_block_pin(emeans_block *b, char *err) {
	if (b->pin.IsValid()) {
		return 0;
	}
	try {
		b->pin = b->manager.Pin(b->block);
		return 0;
	} catch (std::exception &e) {
		set_error(err, e);
		return 1;
	}
}

extern "C" void emeans_block_unpin(emeans_block *b) {
	b->pin.Destroy();
}

// The buffer manager's Pin is thread safe; b's own pin is not touched.
extern "C" int emeans_block_read(const emeans_block *b, emeans_read_fn fn, void *arg, char *err) {
	try {
		auto block = b->block;
		auto pin = b->manager.Pin(block);
		return fn(pin.Ptr(), arg);
	} catch (std::exception &e) {
		set_error(err, e);
		return 1;
	}
}

extern "C" void emeans_block_free(emeans_block *b) {
	if (b && b->list) {
		b->list->Remove(b);
	}
	delete b;
}

extern "C" void emeans_block_own(emeans_blocks *owner, emeans_block *b) {
	if (owner) {
		owner->Add(b);
	}
}

static void *alloc_workspace(void *ctx, size_t bytes, void **handle, char *err) {
	emeans_block *b = emeans_block_alloc(static_cast<emeans_mem *>(ctx), bytes, err);
	*handle = b;
	return b ? emeans_block_data(b) : nullptr;
}

static void release_workspace(void *ctx, void *handle) {
	emeans_block_free(static_cast<emeans_block *>(handle));
}

extern "C" emeans_allocator emeans_mem_allocator(emeans_mem *mem) {
	return emeans_allocator {alloc_workspace, release_workspace, mem};
}

extern "C" size_t emeans_mem_block_bytes(emeans_mem *mem) {
	return reinterpret_cast<duckdb::BufferManager *>(mem)->GetBlockSize();
}

static void *store_pin(void *, void *handle, char *err) {
	auto b = static_cast<emeans_block *>(handle);
	return emeans_block_pin(b, err) ? nullptr : emeans_block_data(b);
}

static void store_unpin(void *, void *handle) {
	emeans_block_unpin(static_cast<emeans_block *>(handle));
}

struct StoreCopy {
	size_t at, bytes;
	void *dst;
};

static int copy_out(const void *data, void *arg) {
	auto copy = static_cast<const StoreCopy *>(arg);
	memcpy(copy->dst, static_cast<const char *>(data) + copy->at, copy->bytes);
	return 0;
}

static int store_read(void *, void *handle, size_t at, size_t bytes, void *dst, char *err) {
	StoreCopy copy {at, bytes, dst};
	return emeans_block_read(static_cast<emeans_block *>(handle), copy_out, &copy, err);
}

extern "C" emeans_store emeans_mem_store(emeans_mem *mem) {
	return emeans_store {alloc_workspace,   store_pin, store_unpin, store_read,
	                     release_workspace, emeans_mem_block_bytes(mem), mem};
}

struct emeans_reservation {
	duckdb::unique_ptr<duckdb::TemporaryMemoryState> state;
};

// Below this a fit does not ask.
static constexpr double SMALL_REQUEST = 1 << 20;

static emeans_grant Reserve(duckdb::ClientContext &context, double bytes, double least) {
	const bool force = duckdb::Settings::Get<duckdb::DebugForceExternalSetting>(context);
	if (!force && bytes < SMALL_REQUEST) {
		return emeans_grant {nullptr, 1, bytes};
	}
	auto state = duckdb::TemporaryMemoryManager::Get(context).Register(context);
	const auto wanted = duckdb::LossyNumericCast<duckdb::idx_t>(bytes);
	state->SetMinimumReservation(duckdb::LossyNumericCast<duckdb::idx_t>(least));
	state->SetRemainingSizeAndUpdateReservation(context, wanted);
	const auto granted = state->GetReservation();
	auto held = duckdb::make_uniq<emeans_reservation>();
	held->state = std::move(state);
	return emeans_grant {held.release(), !force && granted >= wanted, static_cast<double>(granted)};
}

// If asking itself fails, the fit goes on as if it had not asked: an allocation past the limit still fails.
extern "C" emeans_grant emeans_reserve(void *query, double bytes, double least) {
	try {
		if (query) {
			return Reserve(*static_cast<duckdb::ClientContext *>(query), bytes, least);
		}
	} catch (std::exception &) {
	}
	return emeans_grant {nullptr, 1, bytes};
}

extern "C" void emeans_reservation_free(emeans_reservation *held) {
	delete held;
}
