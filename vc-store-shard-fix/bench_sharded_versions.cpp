#include "vc_object_store/Uuid.hpp"
#include "vc_object_store/objects/InitialImport.hpp"
#include "vc_object_store/objects/ObjectStore.hpp"
#include "internal/Database.hpp"
#include "internal/RecordResolver.hpp"

#include <nlohmann/json.hpp>
#include <sqlite3.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace vc::objects;
using Clock = std::chrono::steady_clock;

namespace {

int cmdCreate(const std::filesystem::path& destination, size_t count, size_t shards)
{
    if (count == 0 || shards == 0)
        throw std::invalid_argument("count and shards must be positive");
    if (std::filesystem::exists(destination))
        std::filesystem::remove_all(destination);

    std::vector<std::string> ids;
    ids.reserve(count);
    for (size_t i = 0; i < count; ++i)
        ids.push_back(util::nameUuid("bench-sharded-fiber-" + std::to_string(i)));
    std::sort(ids.begin(), ids.end());

    const int64_t perShardRange = std::max<int64_t>(int64_t(count) + 1000, 100000);
    InitialImportOptions options;
    options.store.author = "sharded-version-bench";
    options.uuidHashRouting = true;
    options.shards.resize(shards);
    for (size_t s = 0; s < shards; ++s) {
        options.shards[s].objectIds = {int64_t(s) * perShardRange + 1, int64_t(s + 1) * perShardRange};
    }

    const auto t0 = Clock::now();
    const auto imported = importInitialCollection(destination, options, [&](size_t shard, InitialShardImport& writer) {
        std::vector<InitialObjectRecord> batch;
        batch.reserve(count / shards + 256);
        for (size_t i = 0; i < ids.size(); ++i) {
            if (uuidShardIndex(ids[i], shards) != shard)
                continue;
            InitialObjectRecord row;
            row.record.uuid = ids[i];
            row.record.kind = "fiber";
            row.record.name = "fiber-" + std::to_string(i);
            row.record.fiber.emplace();
            row.record.fiber->family = (i % 2 == 0) ? "H" : "V";
            row.record.fiber->controlPointCount = 8;
            row.record.fiber->length = 100.0 + double(i % 50);
            batch.push_back(std::move(row));
        }
        writer.appendObjects(batch);
    });
    const double createMs = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    std::cout << nlohmann::json{
        {"mode", "create"},
        {"path", imported.path.string()},
        {"count", count},
        {"shards", shards},
        {"store_uuid", imported.storeUuid},
        {"generation", imported.generation},
        {"create_ms", createMs},
    }.dump() << '\n';
    return 0;
}

int cmdRun(const std::filesystem::path& storePath, int iterations)
{
    if (iterations < 1)
        throw std::invalid_argument("iterations must be positive");

    auto store = ObjectStore::open(storePath, OpenOptions{.readOnly = true});
    auto txn = store.read();
    const auto status = store.status(txn);

    ObjectSelection selection;
    selection.kind = "fiber";
    const auto listed = store.selectObjects(txn, selection, std::vector<std::string>{});
    if (listed.empty())
        throw std::runtime_error("benchmark store contains no fiber objects");

    std::vector<ObjectVersion> refs;
    refs.reserve(listed.size());
    for (const auto& rec : listed)
        refs.push_back({status.storeUuid, rec.versionGeneration, rec.uuid, *rec.version});

    constexpr size_t absentCount = 100;
    std::vector<ObjectVersion> absentRefs;
    absentRefs.reserve(absentCount);
    for (size_t i = 0; i < absentCount; ++i)
        absentRefs.push_back({status.storeUuid, status.generation,
                              util::nameUuid("bench-absent-fiber-" + std::to_string(i)), 1});

    struct TraceCounts {
        size_t sqlStatements = 0;
        size_t versionProbes = 0;
        size_t totalObjectProbes = 0;
        size_t identityProbes = 0;
    };
    struct TraceGuard {
        TraceCounts counts;
        std::vector<sqlite3*> sources;
        explicit TraceGuard(sqlite3* root) : sources(detail::querySources(root))
        {
            for (auto* src : sources) {
                sqlite3_trace_v2(
                    src, SQLITE_TRACE_STMT,
                    [](unsigned, void* state, void* query, void*) {
                        auto& c = *static_cast<TraceCounts*>(state);
                        const std::string_view sql = sqlite3_sql(static_cast<sqlite3_stmt*>(query));
                        ++c.sqlStatements;
                        if (sql.find(",state FROM objects WHERE uuid=") != std::string_view::npos)
                            ++c.versionProbes;
                        if (sql.find(" FROM objects WHERE uuid=") != std::string_view::npos)
                            ++c.totalObjectProbes;
                        if (sql.find("FROM store_identity") != std::string_view::npos)
                            ++c.identityProbes;
                        return 0;
                    },
                    &counts);
            }
        }
        ~TraceGuard()
        {
            for (auto* src : sources)
                sqlite3_trace_v2(src, 0, nullptr, nullptr);
        }
    };

    TraceCounts hitTrace{}, missTrace{};
    size_t physicalSources = 0;
    {
        TraceGuard trace(ObjectStoreImplAccess::conn(txn));
        physicalSources = trace.sources.size();
        const auto resolved = store.objectsAtVersions(txn, refs);
        hitTrace = trace.counts;
        if (resolved.size() != refs.size())
            throw std::runtime_error("objectsAtVersions result count mismatch");
        for (size_t i = 0; i < refs.size(); ++i) {
            if (!resolved[i] || resolved[i]->objectUuid != refs[i].objectUuid)
                throw std::runtime_error("objectsAtVersions missing or mismatched object at index " + std::to_string(i));
        }

        trace.counts = {};
        const auto missing = store.objectsAtVersions(txn, absentRefs);
        missTrace = trace.counts;
        for (size_t i = 0; i < absentRefs.size(); ++i) {
            if (missing[i].has_value())
                throw std::runtime_error("absent object unexpectedly resolved");
        }
    }

    // Warmup without sqlite3_trace_v2 overhead.
    {
        const auto warm = store.objectsAtVersions(txn, refs);
        if (warm.size() != refs.size())
            throw std::runtime_error("warmup count mismatch");
    }

    std::vector<double> timesMs;
    timesMs.reserve(size_t(iterations));
    for (int iter = 0; iter < iterations; ++iter) {
        const auto t0 = Clock::now();
        const auto resolved = store.objectsAtVersions(txn, refs);
        const double elapsedMs = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        if (resolved.size() != refs.size() || !resolved.back().has_value())
            throw std::runtime_error("timed objectsAtVersions validation failed");
        timesMs.push_back(elapsedMs);
    }

    std::vector<double> sorted = timesMs;
    std::sort(sorted.begin(), sorted.end());
    const double minMs = sorted.front();
    const double medianMs = sorted[sorted.size() / 2];
    const double maxMs = sorted.back();
    const double meanMs = std::accumulate(timesMs.begin(), timesMs.end(), 0.0) / double(timesMs.size());

    std::cout << nlohmann::json{
        {"mode", "run"},
        {"path", storePath.string()},
        {"refs", refs.size()},
        {"absent_refs", absentRefs.size()},
        {"physical_sources", physicalSources},
        {"iterations", iterations},
        {"times_ms", timesMs},
        {"min_ms", minMs},
        {"median_ms", medianMs},
        {"mean_ms", meanMs},
        {"max_ms", maxMs},
        {"refs_per_sec", double(refs.size()) / (medianMs / 1000.0)},
        {"trace_hits", {
            {"sql_statements", hitTrace.sqlStatements},
            {"version_probes", hitTrace.versionProbes},
            {"version_probes_per_ref", double(hitTrace.versionProbes) / double(refs.size())},
            {"total_object_probes", hitTrace.totalObjectProbes},
            {"identity_probes", hitTrace.identityProbes},
        }},
        {"trace_misses", {
            {"sql_statements", missTrace.sqlStatements},
            {"version_probes", missTrace.versionProbes},
            {"version_probes_per_ref", double(missTrace.versionProbes) / double(absentRefs.size())},
            {"total_object_probes", missTrace.totalObjectProbes},
            {"identity_probes", missTrace.identityProbes},
        }},
    }.dump() << '\n';
    return 0;
}

} // namespace

int main(int argc, char** argv)
try {
    if (argc < 2) {
        std::cerr << "Usage:\n"
                  << "  bench_sharded_versions create <dest_path> <count> <shards>\n"
                  << "  bench_sharded_versions run <store_path> [iterations=5]\n";
        return 2;
    }
    const std::string mode = argv[1];
    if (mode == "create") {
        if (argc != 5)
            throw std::invalid_argument("create expects <dest_path> <count> <shards>");
        return cmdCreate(argv[2], std::stoull(argv[3]), std::stoull(argv[4]));
    }
    if (mode == "run") {
        if (argc < 3 || argc > 4)
            throw std::invalid_argument("run expects <store_path> [iterations]");
        const int iters = (argc == 4) ? std::stoi(argv[3]) : 5;
        return cmdRun(argv[2], iters);
    }
    throw std::invalid_argument("unknown mode: " + mode);
} catch (const std::exception& e) {
    std::cerr << "bench_sharded_versions error: " << e.what() << '\n';
    return 1;
}
