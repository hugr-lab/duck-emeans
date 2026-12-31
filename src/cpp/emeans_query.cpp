// emeans_query.h: inside DuckDB a duckdb_client_context is a CClientContextWrapper around the ClientContext
// (src/main/capi/v1/duckdb-c.cpp), which outlives the wrapper the bind destroys.

#include "duckdb.hpp"
#include "duckdb/main/capi/capi_internal.hpp"
#include "duckdb/common/error_data.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/parallel/task_executor.hpp"
#include "emeans_query.hpp"

#include <atomic>

extern "C" {
#include "emeans_query.h"
}

namespace {

// One part of a batch as a task of the executor; done once it has run.
class PartTask : public duckdb::BaseExecutorTask {
public:
	PartTask(duckdb::TaskExecutor &executor, emeans_task_fn fn, void *arg, int part, int parts,
	         std::atomic<bool> &done)
	    : BaseExecutorTask(executor), fn(fn), arg(arg), part(part), parts(parts), done(done) {
	}
	void ExecuteTask() override {
		fn(arg, part, parts);
		done = true;
	}
	std::string TaskType() const override {
		return "EmeansBatchPart";
	}

private:
	emeans_task_fn fn;
	void *arg;
	int part, parts;
	std::atomic<bool> &done;
};

// The parts of a batch whose tasks have not run, for the fallback of emeans_query_parallel.
struct Unfinished {
	emeans_task_fn fn;
	void *arg;
	const std::atomic<bool> *done;
};

void RunUnfinished(void *arg, int part, int parts) {
	auto u = static_cast<Unfinished *>(arg);
	if (!u->done[part]) {
		u->fn(u->arg, part, parts);
	}
}

} // namespace

extern "C" void *emeans_query_context(duckdb_client_context context) {
	return context ? &reinterpret_cast<duckdb::CClientContextWrapper *>(context)->context : nullptr;
}

// Interrupted, or past max_execution_time: BlockingInterruptCheck throws for either, and reads the clock on every call
// (IsInterrupted only sees the interrupt). Asked once per step, so the clock costs nothing that matters.
extern "C" int emeans_query_interrupted(void *query) {
	if (!query) {
		return 0;
	}
	try {
		static_cast<duckdb::ClientContext *>(query)->BlockingInterruptCheck();
		return 0;
	} catch (duckdb::InterruptException &) {
		return 1;
	}
}

namespace duckdb {

std::string InterruptMessage(void *query) {
	try {
		if (query) {
			static_cast<ClientContext *>(query)->BlockingInterruptCheck();
		}
	} catch (InterruptException &e) {
		return ErrorData(e).RawMessage();
	}
	return InterruptException::INTERRUPT_MESSAGE;
}

void ThrowInterrupted(void *query) {
	throw InterruptException(InterruptMessage(query));
}

} // namespace duckdb

// The parts do no allocation and cannot fail, so WorkOnTasks has no error to rethrow; if scheduling
// itself throws, the caller (a C function) must not see the exception, and the parts run here instead.
// By then the executor's destructor has cancelled the queued parts and waited for the running ones, so
// only the parts that have not run are run: a part may not be repeatable (emeans_params.parallel).
extern "C" void emeans_query_parallel(void *query, emeans_task_fn fn, void *arg, int parts) {
	if (!query || parts > EMEANS_MAX_THREADS) {
		emeans_parallel_for(fn, arg, parts);
		return;
	}
	std::atomic<bool> done[EMEANS_MAX_THREADS] = {};
	try {
		duckdb::TaskExecutor executor(*static_cast<duckdb::ClientContext *>(query));
		for (int part = 0; part < parts; part++) {
			executor.ScheduleTask(duckdb::make_uniq<PartTask>(executor, fn, arg, part, parts, done[part]));
		}
		executor.WorkOnTasks();
	} catch (...) {
		Unfinished unfinished {fn, arg, done};
		emeans_parallel_for(RunUnfinished, &unfinished, parts);
	}
}

extern "C" void emeans_query_attach(emeans_params *p, void *query) {
	if (query) {
		p->interrupted = emeans_query_interrupted;
		p->interrupt_ctx = query;
		p->parallel = emeans_query_parallel;
		p->parallel_ctx = query;
	}
}
