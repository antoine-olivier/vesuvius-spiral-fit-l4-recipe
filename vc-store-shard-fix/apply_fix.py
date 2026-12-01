#!/usr/bin/env python3
"""Idempotent exact-match patcher for vc_object_store UUID-routed object version lookup.

Fixes O(refs * S) sibling shard scanning in detail::resolveObjectVersion and
ObjectStore::objectAtGeometry by routing object-keyed reference lookups through
a dedicated StatementPool::objectReferenceSource callback using ObjectCollection's
compiled readPlan (objects.uuid routes + objectsMayExist), without altering
referenceSource for revision/payload/artifact lookups.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


REGRESSION_TEST_FUNC = """void routedObjectVersionLookup()
{
    TemporaryDirectory dir;
    constexpr size_t shards=32,count=320;
    std::vector<std::string> ids;ids.reserve(count);
    for(size_t i=0;i<count;++i)ids.push_back(util::nameUuid("routed-version-"+std::to_string(i)));
    std::sort(ids.begin(),ids.end());
    const auto build=[&](const std::filesystem::path& path,size_t shardCount,bool hashRouting){
        InitialImportOptions options;options.store.author="routed-version";
        options.uuidHashRouting=hashRouting;options.shards.resize(shardCount);
        for(size_t i=0;i<shardCount;++i)options.shards[i].objectIds={int64_t(i*1000+1),int64_t((i+1)*1000)};
        return importInitialCollection(path,options,[&](size_t shard,InitialShardImport& writer){
            std::vector<InitialObjectRecord> rows;
            for(size_t i=0;i<ids.size();++i){
                const size_t target=hashRouting?uuidShardIndex(ids[i],shardCount):(uuidShardIndex(ids[i],shardCount)+1)%shardCount;
                if(target!=shard)continue;
                InitialObjectRecord row;row.record.uuid=ids[i];row.record.kind="fiber";
                row.record.name="fiber-"+std::to_string(i);row.record.fiber.emplace();
                rows.push_back(std::move(row));
            }
            writer.appendObjects(rows);
        });
    };
    const auto imported32=build(dir.path/"sharded-32",shards,true);
    const auto imported1=build(dir.path/"single-1",1,true);
    auto store32=ObjectStore::open(imported32.path,OpenOptions{.readOnly=true});auto read32=store32.read();
    auto store1=ObjectStore::open(imported1.path,OpenOptions{.readOnly=true});auto read1=store1.read();
    const auto status32=store32.status(read32),status1=store1.status(read1);
    const auto absent=util::nameUuid("absent-routed-version");
    std::vector<ObjectVersion> refs32,refs1;refs32.reserve(ids.size()+1);refs1.reserve(ids.size()+1);
    for(const auto& id:ids){
        refs32.push_back({status32.storeUuid,status32.generation,id,1});
        refs1.push_back({status1.storeUuid,status1.generation,id,1});
    }
    refs32.push_back({status32.storeUuid,status32.generation,absent,1});
    refs1.push_back({status1.storeUuid,status1.generation,absent,1});

    struct ProbeCounter {
        size_t versionProbes=0,totalObjectProbes=0;
        std::vector<sqlite3*> sources;
        explicit ProbeCounter(sqlite3* root):sources(querySources(root)){
            for(auto* source:sources)sqlite3_trace_v2(source,SQLITE_TRACE_STMT,[](unsigned,void* state,void* query,void*){
                auto& counter=*static_cast<ProbeCounter*>(state);
                const std::string_view sql=sqlite3_sql(static_cast<sqlite3_stmt*>(query));
                if(sql.find(",state FROM objects WHERE uuid=")!=std::string_view::npos)++counter.versionProbes;
                if(sql.find(" FROM objects WHERE uuid=")!=std::string_view::npos)++counter.totalObjectProbes;
                return 0;
            },this);
        }
        ~ProbeCounter(){for(auto* source:sources)sqlite3_trace_v2(source,0,nullptr,nullptr);}
    };
    std::vector<std::optional<ObjectRevision>> rows32,rows1;
    size_t versionProbes32=0,totalProbes32=0,totalProbes1=0;
    {
        ProbeCounter trace32(ObjectStoreImplAccess::conn(read32));
        rows32=store32.objectsAtVersions(read32,refs32);
        versionProbes32=trace32.versionProbes;totalProbes32=trace32.totalObjectProbes;
    }
    {
        ProbeCounter trace1(ObjectStoreImplAccess::conn(read1));
        rows1=store1.objectsAtVersions(read1,refs1);
        totalProbes1=trace1.totalObjectProbes;
    }
    require(rows32.size()==rows1.size()&&rows32.size()==ids.size()+1,"routed objectsAtVersions preserves result count");
    for(size_t i=0;i<ids.size();++i){
        require(rows32[i].has_value()&&rows1[i].has_value(),"every existing object version resolves on 32 shards and 1 shard");
        require(rows32[i]->objectUuid==rows1[i]->objectUuid&&rows32[i]->version==rows1[i]->version&&
            rows32[i]->deleted==rows1[i]->deleted&&rows32[i]->record.kind==rows1[i]->record.kind&&
            rows32[i]->record.name==rows1[i]->record.name,"32-shard objectsAtVersions matches 1-shard parity");
    }
    require(!rows32.back().has_value()&&!rows1.back().has_value(),"absent UUID stays absent on 32 shards and 1 shard");
    require(versionProbes32==refs32.size(),"objectsAtVersions probes exactly one designated shard per reference on 32 shards (including misses)");
    require(totalProbes32==totalProbes1,"32-shard routed objectsAtVersions executes no more objects table probes than 1 shard");

    // Overlay over 32 shards: shadowing and deletion keep base version lookup routed;
    // overlay versions resolve locally without probing base shards.
    for(const auto history:{HistoryMode::Off,HistoryMode::On}){
        OpenOptions ovOpt;ovOpt.author="routed-overlay";ovOpt.history=history;ovOpt.spatialIndex=false;
        const auto ovPath=dir.path/(history==HistoryMode::Off?"overlay-off.vcobj":"overlay-on.vcobj");
        ObjectVersion ovRef0;
        {
            auto ov=ObjectCollection::create(ovPath,{imported32.path},ovOpt);
            auto w=ov.write();
            ov.setMeta(w,ObjectKey{imported32.storeUuid,ids[0]},"label","\\"override\\"");
            ov.deleteObject(w,ObjectKey{imported32.storeUuid,ids[1]});
            w.commit();
            auto r=ov.read();
            const auto rec=ov.object(r,ObjectKey{imported32.storeUuid,ids[0]})->record;
            ovRef0={ov.uuid(r),rec.versionGeneration,ids[0],*rec.version};
        }
        auto nativeOv=ObjectStore::open(ovPath,OpenOptions{.readOnly=true});auto rOv=nativeOv.read();
        {
            ProbeCounter trace(ObjectStoreImplAccess::conn(rOv));
            const auto baseShadowed=nativeOv.objectAtVersion(rOv,refs32[0]);
            require(baseShadowed&&baseShadowed->record.meta.find("override")==std::string::npos,
                "shadowed base version resolves through routed shard lookup");
            require(trace.versionProbes==1,"shadowed base version probes only its designated base shard");
        }
        {
            ProbeCounter trace(ObjectStoreImplAccess::conn(rOv));
            const auto baseDeleted=nativeOv.objectAtVersion(rOv,refs32[1]);
            require(baseDeleted&&!baseDeleted->deleted,"deleted base version remains readable through routed shard lookup");
            require(trace.versionProbes==1,"deleted base version probes only its designated base shard");
        }
        {
            ProbeCounter trace(ObjectStoreImplAccess::conn(rOv));
            const auto ovCurrent=nativeOv.objectAtVersion(rOv,ovRef0);
            require(ovCurrent&&ovCurrent->record.meta.find("override")!=std::string::npos,"overlay version resolves");
            require(trace.versionProbes==(history==HistoryMode::Off?1u:0u),"overlay version lookup does not scan base shards");
        }
    }

    // Compatibility: uuidHashRouting=false still scans all partitions when objects are not hash-placed.
    const auto unrouted=build(dir.path/"unrouted-4",4,false);
    auto storeUnrouted=ObjectStore::open(unrouted.path,OpenOptions{.readOnly=true});auto readUnrouted=storeUnrouted.read();
    const auto statusUnrouted=storeUnrouted.status(readUnrouted);
    std::vector<ObjectVersion> refsUnrouted;refsUnrouted.reserve(ids.size());
    for(const auto& id:ids)refsUnrouted.push_back({statusUnrouted.storeUuid,statusUnrouted.generation,id,1});
    const auto rowsUnrouted=storeUnrouted.objectsAtVersions(readUnrouted,refsUnrouted);
    for(size_t i=0;i<ids.size();++i)
        require(rowsUnrouted[i]&&rowsUnrouted[i]->objectUuid==ids[i],"uuidHashRouting=false preserves full shard fallback");
}
"""


def apply_replacements(
    path: Path,
    edits: list[tuple[str, str, str, int]],
    check_only: bool,
) -> tuple[int, int]:
    """Apply exact string replacements idempotently.

    Each edit is (label, old_text, new_text, expected_count).
    Returns (applied_count, already_applied_count).
    """
    if not path.is_file():
        raise FileNotFoundError(f"Target file not found: {path}")

    original = path.read_text(encoding="utf-8")
    newline = "\r\n" if "\r\n" in original else "\n"
    text = original.replace("\r\n", "\n")

    applied = 0
    already = 0
    for label, old_s, new_s, expected_count in edits:
        old_n = old_s.replace("\r\n", "\n")
        new_n = new_s.replace("\r\n", "\n")
        old_hits = text.count(old_n)
        new_hits = text.count(new_n)
        if new_hits == expected_count:
            already += 1
        elif old_hits == expected_count:
            text = text.replace(old_n, new_n)
            applied += 1
        else:
            raise RuntimeError(
                f"[{path.name}] anchor mismatch for '{label}': "
                f"expected {expected_count} original match(es), got old={old_hits}, new={new_hits}"
            )

    if applied > 0 and not check_only:
        out = text.replace("\n", newline)
        path.write_text(out, encoding="utf-8", newline="")
    return applied, already


def build_patch_plan(repo_root: Path) -> list[tuple[Path, list[tuple[str, str, str, int]]]]:
    base = repo_root / "vc_object_store"
    return [
        (
            base / "src" / "internal" / "Database.hpp",
            [
                (
                    "StatementPool::objectReferenceSource",
                    "    std::function<sqlite3*(const std::function<bool(sqlite3*)>&)> referenceSource;\n",
                    "    std::function<sqlite3*(const std::function<bool(sqlite3*)>&)> referenceSource;\n"
                    "    std::function<sqlite3*(const std::string&,const std::function<bool(sqlite3*)>&)> objectReferenceSource;\n",
                    1,
                ),
            ],
        ),
        (
            base / "src" / "internal" / "ReferenceResolver.hpp",
            [
                (
                    "detail::resolveObjectReference",
                    "inline sqlite3* resolveReference(sqlite3* db, const std::function<bool(sqlite3*)>& matches)\n"
                    "{\n"
                    "    if (matches(db)) return db;\n"
                    "    const auto pool = activeStatementPools.find(db);\n"
                    "    return pool != activeStatementPools.end() && pool->second->referenceSource\n"
                    "        ? pool->second->referenceSource(matches) : nullptr;\n"
                    "}\n"
                    "}",
                    "inline sqlite3* resolveReference(sqlite3* db, const std::function<bool(sqlite3*)>& matches)\n"
                    "{\n"
                    "    if (matches(db)) return db;\n"
                    "    const auto pool = activeStatementPools.find(db);\n"
                    "    return pool != activeStatementPools.end() && pool->second->referenceSource\n"
                    "        ? pool->second->referenceSource(matches) : nullptr;\n"
                    "}\n"
                    "// Resolve an immutable object-keyed reference using compiled UUID shard routes\n"
                    "// when a collection scope is attached, avoiding sibling shard scans.\n"
                    "inline sqlite3* resolveObjectReference(sqlite3* db, const std::string& objectUuid,\n"
                    "                                       const std::function<bool(sqlite3*)>& matches)\n"
                    "{\n"
                    "    const auto pool = activeStatementPools.find(db);\n"
                    "    if (pool != activeStatementPools.end() && pool->second->objectReferenceSource)\n"
                    "        return pool->second->objectReferenceSource(objectUuid, matches);\n"
                    "    return matches(db) ? db : nullptr;\n"
                    "}\n"
                    "}",
                    1,
                ),
            ],
        ),
        (
            base / "src" / "ObjectCollection.cpp",
            [
                (
                    "installCallbacks objectReferenceSource",
                    "        pool->referenceSource=[sources=std::move(sources),get](const std::function<bool(sqlite3*)>& matches)->sqlite3*{\n"
                    "            for(const auto i:sources){\n"
                    "                auto* source=get(i);\n"
                    "                if(matches(source))return source;\n"
                    "            }\n"
                    "            return nullptr;\n"
                    "        };\n",
                    "        pool->referenceSource=[sources=std::move(sources),get](const std::function<bool(sqlite3*)>& matches)->sqlite3*{\n"
                    "            for(const auto i:sources){\n"
                    "                auto* source=get(i);\n"
                    "                if(matches(source))return source;\n"
                    "            }\n"
                    "            return nullptr;\n"
                    "        };\n"
                    "        std::vector<unsigned char> inScope(nodes.size(),0);\n"
                    "        for(const auto i:scope)inScope[i]=1;\n"
                    "        pool->objectReferenceSource=[this,get,inScope=std::move(inScope)](const std::string& uuid,const std::function<bool(sqlite3*)>& matches)->sqlite3*{\n"
                    "            const auto hash=util::uuidHash64(parseUuid(uuid));\n"
                    "            uint64_t seenMask=0;\n"
                    "            std::vector<unsigned char> seenLarge;\n"
                    "            if(nodes.size()>64)seenLarge.assign(nodes.size(),0);\n"
                    "            for(const auto& step:readPlan){\n"
                    "                if(step.objects&&hash%step.objects->first!=step.objects->second)continue;\n"
                    "                const auto i=step.node;\n"
                    "                if(!inScope[i]||!nodes[i].objectsMayExist)continue;\n"
                    "                if(nodes.size()<=64){const uint64_t bit=uint64_t(1)<<i;if(seenMask&bit)continue;seenMask|=bit;}\n"
                    "                else{if(seenLarge[i])continue;seenLarge[i]=1;}\n"
                    "                auto* source=get(i);\n"
                    "                if(matches(source))return source;\n"
                    "            }\n"
                    "            return nullptr;\n"
                    "        };\n",
                    1,
                ),
                (
                    "catch rollback clear objectReferenceSource",
                    "catch(...){pool->referenceSource={};pool->objectSource={};pool->edgeSource={};pool->querySources={};pool->objectSelectionArguments={};configured.erase(pool);throw;}",
                    "catch(...){pool->referenceSource={};pool->objectReferenceSource={};pool->objectSource={};pool->edgeSource={};pool->querySources={};pool->objectSelectionArguments={};configured.erase(pool);throw;}",
                    2,
                ),
                (
                    "CollectionReadContext previousObjectReferences field",
                    "    std::function<sqlite3*(const std::function<bool(sqlite3*)>&)> previousReferences;\n",
                    "    std::function<sqlite3*(const std::function<bool(sqlite3*)>&)> previousReferences;\n"
                    "    std::function<sqlite3*(const std::string&,const std::function<bool(sqlite3*)>&)> previousObjectReferences;\n",
                    1,
                ),
                (
                    "CollectionReadContext save previousObjectReferences",
                    "borrowedPool=found->second;previousReferences=borrowedPool->referenceSource;previousObjects=borrowedPool->objectSource;",
                    "borrowedPool=found->second;previousReferences=borrowedPool->referenceSource;previousObjectReferences=borrowedPool->objectReferenceSource;previousObjects=borrowedPool->objectSource;",
                    1,
                ),
                (
                    "CollectionReadContext detach clear objectReferenceSource",
                    "p->geometryCache.reset();p->referenceSource={};p->objectSource={};p->edgeSource={};p->querySources={};p->objectSelectionArguments={};",
                    "p->geometryCache.reset();p->referenceSource={};p->objectReferenceSource={};p->objectSource={};p->edgeSource={};p->querySources={};p->objectSelectionArguments={};",
                    1,
                ),
                (
                    "CollectionReadContext detach restore previousObjectReferences",
                    "borrowedPool->referenceSource=std::move(previousReferences);borrowedPool->objectSource=std::move(previousObjects);",
                    "borrowedPool->referenceSource=std::move(previousReferences);borrowedPool->objectReferenceSource=std::move(previousObjectReferences);borrowedPool->objectSource=std::move(previousObjects);",
                    1,
                ),
            ],
        ),
        (
            base / "src" / "Transactions.cpp",
            [
                (
                    "Txn::release clear objectReferenceSource",
                    "            if (pool->second->referenceSource) pool->second->geometryCache.reset();\n"
                    "            pool->second->referenceSource = {};\n"
                    "            pool->second->objectSource = {};\n",
                    "            if (pool->second->referenceSource || pool->second->objectReferenceSource) pool->second->geometryCache.reset();\n"
                    "            pool->second->referenceSource = {};\n"
                    "            pool->second->objectReferenceSource = {};\n"
                    "            pool->second->objectSource = {};\n",
                    1,
                ),
            ],
        ),
        (
            base / "src" / "History.cpp",
            [
                (
                    "resolveObjectVersion use resolveObjectReference",
                    "std::optional<ResolvedObjectVersion> detail::resolveObjectVersion(sqlite3* db,const ObjectVersion& reference)\n"
                    "{\n"
                    "    const auto store=formatUuid(parseUuid(reference.storeUuid)),generation=formatUuid(parseUuid(reference.generation));\n"
                    "    std::optional<ResolvedObjectVersion> result;\n"
                    "    resolveReference(db,[&](sqlite3* source){",
                    "std::optional<ResolvedObjectVersion> detail::resolveObjectVersion(sqlite3* db,const ObjectVersion& reference)\n"
                    "{\n"
                    "    const auto store=formatUuid(parseUuid(reference.storeUuid)),generation=formatUuid(parseUuid(reference.generation));\n"
                    "    std::optional<ResolvedObjectVersion> result;\n"
                    "    resolveObjectReference(db,reference.objectUuid,[&](sqlite3* source){",
                    1,
                ),
                (
                    "objectAtGeometry use resolveObjectReference",
                    "    std::optional<ObjectRevision> result;\n"
                    "    resolveReference(static_cast<sqlite3*>(connection(txn)),[&](sqlite3* source){\n"
                    "        if(historyEnabled(source)){",
                    "    std::optional<ObjectRevision> result;\n"
                    "    resolveObjectReference(static_cast<sqlite3*>(connection(txn)),geometry->objectUuid,[&](sqlite3* source){\n"
                    "        if(historyEnabled(source)){",
                    1,
                ),
            ],
        ),
        (
            base / "tests" / "cpp" / "test_object_collection.cpp",
            [
                (
                    "define routedObjectVersionLookup test",
                    "    require(work.uuidLiterals==selection.uuids.size(),\"requested UUID predicates are routed once, not repeated on every physical shard\");\n"
                    "}\n",
                    "    require(work.uuidLiterals==selection.uuids.size(),\"requested UUID predicates are routed once, not repeated on every physical shard\");\n"
                    "}\n\n" + REGRESSION_TEST_FUNC,
                    1,
                ),
                (
                    "invoke routedObjectVersionLookup in main",
                    "    emptyRoutedSelectionValidation();\n"
                    "    routedExplicitSelection();\n",
                    "    emptyRoutedSelectionValidation();\n"
                    "    routedExplicitSelection();\n"
                    "    routedObjectVersionLookup();\n",
                    1,
                ),
            ],
        ),
    ]


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "repo_root",
        type=Path,
        help="Path to the villa repository root (containing vc_object_store/).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify all anchors match without modifying any files.",
    )
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    plan = build_patch_plan(repo_root)
    total_applied = 0
    total_already = 0
    for path, edits in plan:
        applied, already = apply_replacements(path, edits, check_only=args.check)
        total_applied += applied
        total_already += already
        rel = path.relative_to(repo_root)
        status = "would-apply" if args.check and applied else ("applied" if applied else "already-applied")
        print(f"[apply_fix] {rel}: {status} (applied={applied}, already={already})")

    print(
        f"[apply_fix] summary: {'CHECK OK' if args.check else 'DONE'} "
        f"(edits_applied={total_applied}, edits_already_present={total_already})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
