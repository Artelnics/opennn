// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/device_backend.h"
#include "opennn/core/profiler.h"
#include "opennn/core/tensor_types.h"
#include "opennn/core/string_utilities.h"
#include "opennn/core/memory_debug.h"
#include "opennn/core/cuda/matmul_cudnn.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <utility>

#ifdef OPENNN_HAS_CUDA

namespace opennn
{

static cublasLtEpilogue_t native_epilogue(LinearEpilogue);

namespace
{
    // Tiles whose shape is known, so that a candidate kernel's data movement
    // can be compared: a tile of rows x columns reads (1/rows + 1/columns)
    // bytes through L2 and shared memory per multiply-add, and board power
    // follows that ratio closely. Measured on an RTX 5070 Ti, one
    // 1024x8192x1024 bf16 GEMM with bias and ReLU:
    //
    //     64x64   0.0312 -> 265 W      128x240  0.0120 -> 179 W
    //     64x640  0.0172 -> 189 W      128x320  0.0109 -> 172 W
    //     80x512  0.0145 -> 182 W      256x160  0.0102 -> 169 W
    //
    // The arithmetic is identical in every one of them; the 96 W is traffic.
    // Listed lowest-traffic first, which is the order they are tried in --
    // from probed_tiles_begin on; see below.
    struct LtTile
    {
        int id;
        int rows;
        int columns;

        constexpr float traffic() const { return 1.0f / float(rows) + 1.0f / float(columns); }
    };

    constexpr LtTile lt_known_tiles[] = {
#if CUBLAS_VER_MAJOR >= 13
        {CUBLASLT_MATMUL_TILE_256x256, 256, 256}, {CUBLASLT_MATMUL_TILE_192x256, 192, 256},
        {CUBLASLT_MATMUL_TILE_256x192, 256, 192}, {CUBLASLT_MATMUL_TILE_256x160, 256, 160},
        {CUBLASLT_MATMUL_TILE_128x320, 128, 320},
#endif
        {CUBLASLT_MATMUL_TILE_192x128, 192, 128},
        {CUBLASLT_MATMUL_TILE_128x256, 128, 256}, {CUBLASLT_MATMUL_TILE_256x128, 256, 128},
#if CUBLAS_VER_MAJOR >= 13
        {CUBLASLT_MATMUL_TILE_128x240, 128, 240}, {CUBLASLT_MATMUL_TILE_256x96,  256,  96},
#endif
        {CUBLASLT_MATMUL_TILE_128x192, 128, 192}, {CUBLASLT_MATMUL_TILE_128x160, 128, 160},
#if CUBLAS_VER_MAJOR >= 13
        {CUBLASLT_MATMUL_TILE_80x512,   80, 512},
#endif
        {CUBLASLT_MATMUL_TILE_128x128, 128, 128},
#if CUBLAS_VER_MAJOR >= 13
        {CUBLASLT_MATMUL_TILE_64x640,   64, 640},
#endif
        {CUBLASLT_MATMUL_TILE_128x64,  128,  64},
        {CUBLASLT_MATMUL_TILE_64x128,   64, 128}, {CUBLASLT_MATMUL_TILE_64x64,    64,  64},
    };

    // With cuBLAS 13 or newer, the first three rows -- 256x256, 192x256 and
    // 256x192 -- are priced but never probed: AlgoCheck refused every one of
    // them in all 14,708 measured configurations, and the candidate scan below
    // has no early exit. Older cuBLAS headers do not define the wider tiles;
    // every tile present in their reduced table remains eligible for probing.
    constexpr size_t probed_tiles_begin = CUBLAS_VER_MAJOR >= 13 ? 3 : 0;

    // Unknown tiles report infinite traffic: they are never preferred over a
    // tile whose cost is known, only kept when they are the fastest.
    float tile_traffic(int tile_id, int splitk_number = 1)
    {
        for (const LtTile& tile : lt_known_tiles)
            if (tile.id == tile_id)
                // A split-k kernel writes fp32 partials for every split and
                // reads them all back to reduce; that traffic is invisible to
                // 1/rows + 1/columns, so charge one extra pass per split
                // rather than let a split-k kernel look cheap. It can still be
                // selected on time, only never preferred on traffic.
                return float(max(splitk_number, 1)) * tile.traffic();
        return numeric_limits<float>::infinity();
    }

    // Board power is close to linear in traffic over the tiles above -- 169 W
    // at 0.0102, 265 W at 0.0312 -- so a two-point fit is enough to compare
    // candidates by energy instead of by time alone. It overstates the
    // interior points by at most 6% (0.0172 models at 201 W against 189 W
    // measured), always in the direction of the thirstier tile. An unknown
    // tile has infinite traffic and so is priced at the top of the range,
    // the same worst-case assumption tile_traffic already makes about it.
    float tile_power_watts(float traffic)
    {
        constexpr float lowest_traffic  = 0.0102f, lowest_watts  = 169.0f;
        constexpr float highest_traffic = 0.0312f, highest_watts = 265.0f;
        constexpr float watts_per_traffic =
            (highest_watts - lowest_watts) / (highest_traffic - lowest_traffic);

        return lowest_watts
             + watts_per_traffic * (clamp(traffic, lowest_traffic, highest_traffic) - lowest_traffic);
    }

    struct MatmulCandidate
    {
        cublasLtMatmulAlgo_t algorithm{};
        size_t               workspace_bytes = 0;
        float                traffic = numeric_limits<float>::infinity();
        int                  cudnn_candidate = -1;

        bool is_cudnn() const noexcept { return cudnn_candidate >= 0; }
    };

    // Everything a plan's descriptor and layouts are built from, and nothing
    // else. alpha never enters -- it is a call-time pointer that changes no
    // kernel -- and beta enters only as beta_is_zero, because a nonzero beta
    // makes the kernel read C, which changes which algorithm is valid and
    // which is fastest, while its value does not.
    //
    // Every field added here canonicalises to what the call sites already
    // implied: dtype_b equals dtype_a unless the operands genuinely differ,
    // and the three leading dimensions are stored as 0 when derived from m, n
    // and k. That is not tidiness. get_matmul_plan throws on a miss and
    // optimizer.cpp holds cuda_matmul_plan_creation_forbidden across the whole
    // epoch loop, so a field that split one of today's keys in two would take
    // out training in steady state, not merely cost a plan.
    struct MatmulPlanKey
    {
        matmul::cudnn::Problem problem;
        bool tf32;

        bool operator==(const MatmulPlanKey&) const noexcept = default;

        cublasComputeType_t compute_type() const noexcept
        {
            if (problem.dtype_a == CUDA_R_16BF || problem.dtype_b == CUDA_R_16BF)
                return CUBLAS_COMPUTE_32F_FAST_16BF;
            return tf32 ? CUBLAS_COMPUTE_DTYPE : CUBLAS_COMPUTE_32F;
        }

        // Version 3 persists and hashes fourteen ints, independent of the
        // in-memory representation of enums and flags in the provider.
        array<int, 14> cache_fields() const noexcept
        {
            return {problem.m, problem.n, problem.k, problem.transA, problem.transB,
                    problem.epilogue, problem.dtype_a, problem.dtype_b, problem.out_dtype,
                    problem.lda, problem.ldb, problem.ldd, problem.beta_is_zero, tf32};
        }
    };

    struct MatmulPlanKeyHash
    {
        size_t operator()(const array<int, 14>& fields) const noexcept
        {
            return std::apply([](const auto&... values) { return hash_combine(values...); }, fields);
        }

        size_t operator()(const MatmulPlanKey& key) const noexcept { return (*this)(key.cache_fields()); }
    };

    struct MatmulInvocation
    {
        const void* a;
        const void* b;
        const void* c;
        void* d;
        const void* bias;
        float alpha;
        float beta;
        DeviceStream stream;
    };

    template<typename Handle, auto Destroy>
    struct MatmulHandleDeleter
    {
        void operator()(Handle handle) const noexcept { Destroy(handle); }
    };

    template<typename Handle, auto Destroy>
    using MatmulHandle = unique_ptr<remove_pointer_t<Handle>, MatmulHandleDeleter<Handle, Destroy>>;

    using LtDescriptor = MatmulHandle<cublasLtMatmulDesc_t, cublasLtMatmulDescDestroy>;
    using LtLayout = MatmulHandle<cublasLtMatrixLayout_t, cublasLtMatrixLayoutDestroy>;
    using LtPreference = MatmulHandle<cublasLtMatmulPreference_t, cublasLtMatmulPreferenceDestroy>;

    template<typename Resource, typename Create, typename... Args>
    Resource create_lt_resource(Create create, Args... args)
    {
        typename Resource::pointer handle = nullptr;
        const cublasStatus_t status = create(&handle, args...);
        Resource resource(handle);
        CHECK_CUBLAS(status);
        return resource;
    }

    // One attribute set from a value; a failure names the caller's line.
    template<typename Value>
    void set_attribute(const LtDescriptor& descriptor, cublasLtMatmulDescAttributes_t attribute,
                       const Value& value, source_location location = source_location::current())
    {
        check_cuda_status(cublasLtMatmulDescSetAttribute(descriptor.get(), attribute, &value, sizeof(value)),
                          "CuBLAS", location);
    }

    template<typename Value>
    void set_attribute(const LtLayout& layout, cublasLtMatrixLayoutAttribute_t attribute,
                       const Value& value, source_location location = source_location::current())
    {
        check_cuda_status(cublasLtMatrixLayoutSetAttribute(layout.get(), attribute, &value, sizeof(value)),
                          "CuBLAS", location);
    }

    template<typename Value>
    void set_attribute(const LtPreference& preference, cublasLtMatmulPreferenceAttributes_t attribute,
                       const Value& value, source_location location = source_location::current())
    {
        check_cuda_status(cublasLtMatmulPreferenceSetAttribute(preference.get(), attribute, &value, sizeof(value)),
                          "CuBLAS", location);
    }

    // Both ordinary and strided products use the same cuBLASLt call. Batch
    // count and strides live in the layouts, and C always has D's layout.
    struct LtPlan
    {
        LtDescriptor descriptor;
        LtLayout a, b, output;
        cublasLtMatmulAlgo_t algorithm{};
        bool has_algorithm = false;
        size_t workspace_bytes = 0;

        void select_algorithm(const cublasLtMatmulAlgo_t& selected, size_t bytes)
        {
            algorithm = selected;
            has_algorithm = true;
            workspace_bytes = bytes;
        }

        cublasStatus_t launch(const MatmulInvocation& call, const LtDescriptor& operation,
                              const cublasLtMatmulAlgo_t* selected, void* workspace, size_t bytes) const
        {
            return cublasLtMatmul(device::get_cublas_lt_handle(), operation.get(),
                                  &call.alpha, call.a, a.get(), call.b, b.get(),
                                  &call.beta, call.c, output.get(), call.d, output.get(),
                                  selected, workspace, bytes, call.stream);
        }

        void run(const MatmulInvocation& call) const
        {
            CHECK_CUBLAS(launch(call, descriptor, has_algorithm ? &algorithm : nullptr,
                                ensure_shared_scratch(workspace_bytes), workspace_bytes));
        }
    };

    struct MatmulPlan
    {
        MatmulPlanKey key{};
        LtPlan lt;

        // Keep the cuBLASLt fallback even when the tuner selects cuDNN.
        MatmulHandle<matmul::cudnn::Plan*, matmul::cudnn::destroy> cudnn_plan;
        int                    cudnn_candidate = -1;
        size_t                 cudnn_workspace_bytes = 0;

        vector<MatmulCandidate> candidates;

        MatmulPlan() = default;
        MatmulPlan(const MatmulPlan&) = delete;
        MatmulPlan& operator=(const MatmulPlan&) = delete;
        MatmulPlan& operator=(MatmulPlan&&) = delete;
        MatmulPlan(MatmulPlan&&) noexcept = default;

        // Called when the tuner has decided against cuDNN, or could not tune
        // at all. The graph and its built plans are the only thing on this
        // path that holds device memory of its own, and the benchmark reports
        // peak memory, so an unused engine set is released rather than parked.
        void release_cudnn() noexcept
        {
            cudnn_plan.reset();
            cudnn_candidate = -1;
            cudnn_workspace_bytes = 0;
        }

        // Nothing left to time: the cuBLASLt kernel chosen so far stays.
        void drop_candidates() noexcept
        {
            release_cudnn();
            candidates.clear();
        }

        bool launch_cudnn(const MatmulInvocation& call, int candidate, void* workspace) const
        {
            return matmul::cudnn::run(cudnn_plan.get(), candidate, call.a, call.b, call.bias, call.d, workspace);
        }

        bool try_cudnn(const MatmulInvocation& call, const void* aux)
        {
            // A different alpha or auxiliary output can reuse the same plan.
            // The cuDNN graph only computes D = A B (+ bias).
            if (!cudnn_plan || cudnn_candidate < 0 || call.alpha != 1.0f || call.beta != 0.0f || aux)
                return false;

            try
            {
                if (launch_cudnn(call, cudnn_candidate, ensure_shared_scratch(cudnn_workspace_bytes)))
                    return true;
            }
            catch (const exception&)
            {
                // This lane could not provide the requested workspace.
            }
            // Avoid retrying a failed engine on every subsequent call.
            release_cudnn();
            return false;
        }
    };

    struct CudaMatmulThreadState
    {
        using LaneWorkspaces = std::array<Buffer, static_cast<size_t>(device::GraphWorkspaceKind::Count)>;
        std::array<LaneWorkspaces, device::MAX_LANES> workspaces =
            make_lanes(make_index_sequence<device::MAX_LANES>{});

        unordered_map<MatmulPlanKey, MatmulPlan, MatmulPlanKeyHash> matmul_plans;

        template<size_t... I>
        static LaneWorkspaces make_workspaces(index_sequence<I...>)
        {
            return {((void)I, Buffer{Device::CUDA})...};
        }
        template<size_t... L>
        static std::array<LaneWorkspaces, sizeof...(L)> make_lanes(index_sequence<L...>)
        {
            return {((void)L, make_workspaces(make_index_sequence<static_cast<size_t>(device::GraphWorkspaceKind::Count)>{}))...};
        }
    };

    CudaMatmulThreadState& thread_state()
    {
        thread_local CudaMatmulThreadState state;
        return state;
    }

    constexpr size_t cublas_lt_workspace_search_bytes = 32ull * 1024 * 1024;
    constexpr size_t cublas_lt_plan_cache_capacity = 1024;

    // The tuner's own rules, fixed by measurement: eight heuristic candidates
    // timed; a cuBLASLt kernel up to 10% slower than the fastest taken when its
    // tile traffic is lower and within 0.0120 and it spends less energy; a
    // cuDNN engine taken over cuBLASLt's pick only when 2% faster than that pick.
    constexpr int lt_heuristic_candidates = 8;
    constexpr int lt_tile_tolerance_percent = 10;
    constexpr int lt_traffic_budget_per_10000 = 120;
    constexpr int cross_source_gain_percent = 2;

    // The tuner's verdict outlives the process: the first process to see a
    // shape times the candidates and writes the winner below the temp
    // directory, every later one loads it and skips the timing, as the cuDNN
    // plan cache in cudnn_frontend_utilities.cpp does. OPENNN_LT_PLAN_CACHE_DIR
    // moves it. cuDNN's version is in the directory's name beside cuBLASLt's: a
    // cached plan may name a cuDNN matmul engine by its position in that
    // library's heuristic list. Both are the versions of the libraries loaded,
    // which a runtime upgrade changes without a rebuild. Empty when the cache
    // has nowhere to go.
    const filesystem::path& lt_plan_cache_path()
    {
        static const filesystem::path directory = device::tuning_cache_directory(
            "OPENNN_LT_PLAN_CACHE_DIR", "opennn-lt-plans",
            format("cublaslt{}-cudnn{}", cublasLtGetVersion(), cudnnGetVersion()));
        return directory;
    }

    // One cached plan: the key it was tuned for, every knob that steered the
    // tuner, and the winner. The knobs are stored and compared, not merely
    // hashed into the file name, so a name collision cannot hand a plan tuned
    // by a build with other rules to this one. anchor_on_fastest is a knob no
    // build has set since it stopped being one; it stays for the layout.
    struct MatmulPlanCacheRecord
    {
        uint32_t magic = 0x4c50544fu;   // "OTPL"
        uint32_t version = 4;
        array<int, 14> key{};

        // Every knob the tuner reads, in the order it reads them: the cuBLASLt
        // candidate set and tie-break, then the cross-source rule, then what
        // matmul::cudnn::create() admits into the candidate list at all.
        long long candidates = 0;
        long long tile_tolerance = 0;
        long long traffic_budget = 0;
        long long cross_source_gain = 0;
        long long anchor_on_fastest = 0;
        long long cudnn_enabled = 0;
        long long cudnn_workspace_mb = 0;
        long long cudnn_min_gflop = 0;
        long long cudnn_min_dim = 0;
        long long cudnn_candidates = 0;
        uint64_t workspace_search_bytes = 0;

        // The winner: always a cuBLASLt kernel, plus the cuDNN engine the
        // tuner preferred over it when it did, as the same overlay the plan
        // carries. The engine is named by its index in cuDNN's own
        // enumeration, which is a stable identity for one cuDNN build on one
        // card -- both are in the directory name -- and nothing else; the
        // position it held in the tuner's candidate list is kept for the
        // record only. Version 3 added the enumeration index: rebuilding the
        // whole set to find the winner again cost a Qwen3-4B session about
        // twelve seconds of warm-up. Version 4 times the candidates on the
        // device alone (device::time_on_device), so no winner of the
        // host-bound timing before it is reused.
        cublasLtMatmulAlgo_t algorithm{};
        uint64_t workspace_bytes = 0;
        int cudnn_candidate = -1;
        uint64_t cudnn_workspace_bytes = 0;
        int64_t cudnn_plan_index = -1;

        array<long long, 12> tuning_knobs() const noexcept
        {
            return {static_cast<long long>(version), candidates, tile_tolerance, traffic_budget,
                    cross_source_gain, anchor_on_fastest, cudnn_enabled, cudnn_workspace_mb,
                    cudnn_min_gflop, cudnn_min_dim, cudnn_candidates,
                    static_cast<long long>(workspace_search_bytes)};
        }

        bool same_tuning(const MatmulPlanCacheRecord& other) const noexcept
        {
            return magic == other.magic && key == other.key && tuning_knobs() == other.tuning_knobs();
        }
    };

    static_assert(is_trivially_copyable_v<MatmulPlanCacheRecord>,
                  "MatmulPlanCacheRecord is written to disk as raw bytes.");

    // A record that names no key or winner yet: the tuner's rules above, then
    // what matmul::cudnn::create() admits (the constants of matmul_cudnn.cpp:
    // on, a 32 MiB workspace, 8 GFLOP, 128 per extent, every configuration).
    MatmulPlanCacheRecord matmul_plan_cache_record(const MatmulPlanKey& key)
    {
        MatmulPlanCacheRecord record;
        record.key = key.cache_fields();
        record.candidates = lt_heuristic_candidates;
        record.tile_tolerance = lt_tile_tolerance_percent;
        record.traffic_budget = lt_traffic_budget_per_10000;
        record.cross_source_gain = cross_source_gain_percent;
        record.cudnn_enabled = 1;
        record.cudnn_workspace_mb = 32;
        record.cudnn_min_gflop = 8;
        record.cudnn_min_dim = 128;
        record.cudnn_candidates = 0;
        record.workspace_search_bytes = cublas_lt_workspace_search_bytes;
        return record;
    }

    // One line holding the name, so that a hash collision reads as absent,
    // and one holding the choice.
    filesystem::path remembered_choice_file(const string& name)
    {
        return lt_plan_cache_path() / format("{:016x}.choice", std::hash<string>{}(name));
    }

    filesystem::path matmul_plan_cache_file(const MatmulPlanCacheRecord& record)
    {
        // The record version is part of the name, so builds that write
        // different versions keep separate files instead of each rejecting
        // and re-tuning the other's on every launch.
        size_t name = MatmulPlanKeyHash{}(record.key);
        for (const long long knob : record.tuning_knobs())
            name ^= std::hash<long long>{}(knob) + 0x9e3779b9u + (name << 6) + (name >> 2);

        return lt_plan_cache_path() / format("{:016x}.ltplan", name);
    }

    optional<size_t> checked_matmul_workspace(const MatmulPlan& plan,
                                             const cublasLtMatmulAlgo_t& algorithm)
    {
        cublasLtMatmulHeuristicResult_t check{};
        const LtPlan& lt = plan.lt;
        if(cublasLtMatmulAlgoCheck(device::get_cublas_lt_handle(), lt.descriptor.get(),
                                   lt.a.get(), lt.b.get(), lt.output.get(), lt.output.get(),
                                   &algorithm, &check) != CUBLAS_STATUS_SUCCESS
           || check.state != CUBLAS_STATUS_SUCCESS
           || check.workspaceSize > cublas_lt_workspace_search_bytes)
        {
            device::reset_last_error();
            return nullopt;
        }
        return check.workspaceSize;
    }

    // The plan already has its descriptor and layouts, which is what the
    // library needs to say whether the stored algorithm still applies. A file
    // from another driver, a truncated write, or an algorithm the check
    // refuses all fall through to the tuner rather than into the matmul.
    bool load_cached_matmul_plan(MatmulPlan& plan)
    {
        if (lt_plan_cache_path().empty()) return false;

        PROFILE_SCOPE_HOST("lt:plan_cache_load");

        const MatmulPlanCacheRecord expected = matmul_plan_cache_record(plan.key);
        const filesystem::path file = matmul_plan_cache_file(expected);

        error_code failed;
        if (!filesystem::exists(file, failed) || failed) return false;

        ifstream stream(file, ios::binary);
        MatmulPlanCacheRecord record;
        if (!stream.read(reinterpret_cast<char*>(&record), streamsize(sizeof(record)))) return false;
        if (!record.same_tuning(expected)) return false;

        const optional<size_t> workspace = checked_matmul_workspace(plan, record.algorithm);
        if (!workspace) return false;

        plan.lt.select_algorithm(record.algorithm, *workspace);

        // The tuner preferred a cuDNN engine: rebuild that one engine, which
        // becomes the plan's only cuDNN candidate. If cuDNN no longer offers
        // it -- which the directory name says cannot happen, but the check is
        // cheaper than the argument -- the cuBLASLt kernel just loaded serves
        // instead, exactly as run_lt_matmul_cached would fall back at run time.
        if (record.cudnn_candidate >= 0 && record.cudnn_plan_index >= 0)
        {
            {
                PROFILE_SCOPE_HOST("lt:plan_cache_cudnn_rebuild");
                plan.cudnn_plan.reset(matmul::cudnn::create(
                    plan.key.problem, record.cudnn_plan_index));
            }
            if (plan.cudnn_plan && matmul::cudnn::candidate_count(plan.cudnn_plan.get()) == 1)
            {
                plan.cudnn_candidate = 0;
                plan.cudnn_workspace_bytes =
                    matmul::cudnn::candidate(plan.cudnn_plan.get(), 0).workspace_bytes;
            }
            else
                plan.release_cudnn();
        }

        return true;
    }

    void store_cached_matmul_plan(const MatmulPlan& plan)
    {
        if (lt_plan_cache_path().empty()) return;

        MatmulPlanCacheRecord record = matmul_plan_cache_record(plan.key);
        record.algorithm = plan.lt.algorithm;
        record.workspace_bytes = plan.lt.workspace_bytes;
        record.cudnn_candidate = plan.cudnn_candidate;
        record.cudnn_workspace_bytes = plan.cudnn_workspace_bytes;
        record.cudnn_plan_index = matmul::cudnn::candidate(
            plan.cudnn_plan.get(), plan.cudnn_candidate).plan_index;

        device::write_tuning_cache_file(matmul_plan_cache_file(record),
                                        string_view(reinterpret_cast<const char*>(&record), sizeof(record)));
    }

    // Only the tuner needs the destination size, for scratch and verification.
    size_t destination_bytes(const matmul::cudnn::Problem& problem)
    {
        const size_t rows = problem.ldd ? problem.ldd : problem.m;
        const auto type = problem.out_dtype;
        const size_t bytes = type == CUDA_R_8I ? 1 : (type == CUDA_R_16F || type == CUDA_R_16BF) ? 2 : 4;
        return rows * size_t(problem.n) * bytes;
    }

    vector<int> cublas_algorithm_ids(
        const vector<cublasLtMatmulHeuristicResult_t>& heuristics)
    {
        vector<int> ids;
        for(const auto& heuristic : heuristics)
        {
            int id = 0;
            size_t written = 0;
            if(cublasLtMatmulAlgoConfigGetAttribute(
                   &heuristic.algo, CUBLASLT_ALGO_CONFIG_ID,
                   &id, sizeof(id), &written) == CUBLAS_STATUS_SUCCESS
               && ranges::find(ids, id) == ids.end())
                ids.push_back(id);
        }
        return ids;
    }

    vector<int> cublas_algorithm_stages(cublasLtMatmulAlgo_t& algorithm)
    {
        size_t bytes = 0;
        vector<int> stages;
        if(cublasLtMatmulAlgoCapGetAttribute(
               &algorithm, CUBLASLT_ALGO_CAP_STAGES_IDS,
               nullptr, 0, &bytes) == CUBLAS_STATUS_SUCCESS && bytes > 0)
        {
            stages.resize(bytes / sizeof(int));
            cublasLtMatmulAlgoCapGetAttribute(
                &algorithm, CUBLASLT_ALGO_CAP_STAGES_IDS,
                stages.data(), bytes, &bytes);
        }
        if(stages.empty()) stages.push_back(CUBLASLT_MATMUL_STAGES_UNDEFINED);
        return stages;
    }

    void configure_algorithm(cublasLtMatmulAlgo_t& algorithm,
                             cublasLtMatmulAlgoConfigAttributes_t attribute,
                             int value)
    {
        cublasLtMatmulAlgoConfigSetAttribute(
            &algorithm, attribute, &value, sizeof(value));
    }

    bool append_checked_candidate(MatmulPlan& plan,
                                  cublasLtMatmulAlgo_t& algorithm,
                                  float traffic)
    {
        const optional<size_t> workspace = checked_matmul_workspace(plan, algorithm);
        if (!workspace) return false;
        plan.candidates.push_back({algorithm, *workspace, traffic});
        return true;
    }

    // cuBLASLt's heuristic returns a handful of candidates and ranks them by
    // expected speed, so the low-traffic kernels never appear: for the dense
    // benchmark's 1024x8192x1024 GEMM it offers eight, of which the fastest
    // (64x64) draws 96 W more than a 256x160 that is 4% slower and that the
    // heuristic does not offer at all. This adds the tiles of
    // `lt_known_tiles` as extra candidates -- lowest-traffic first, over every
    // stage and custom option each algorithm advertises -- so that
    // `autotune_matmul_plan` has something to choose between. A check costs under
    // 2 us and only the survivors are ever timed.
    void add_wide_tile_candidates(
        MatmulPlan& plan,
        const vector<cublasLtMatmulHeuristicResult_t>& heuristics)
    {
        const int m = plan.key.problem.m;
        const int n = plan.key.problem.n;
        const auto dtype_a = plan.key.problem.dtype_a;
        const auto dtype_b = plan.key.problem.dtype_b;
        const auto out_dtype = plan.key.problem.out_dtype;
        // Every candidate kept here costs four timed matmuls in
        // autotune_matmul_plan, so the overall cap stays where it was and the
        // wider option sweep is paid for out of it: 96 / 16 is six tiles,
        // each given four options over four stages instead of one option
        // over sixteen. Budget is charged on candidates kept, not on checks
        // attempted, so a tile the driver refuses outright costs nothing and
        // the next one gets the slots. Six is enough because the six probed
        // rows -- 256x160 through 128x240 -- already contain every tile at
        // or under the tuner's traffic budget of 0.0120, and a
        // tile above the budget can only ever be picked for being fastest,
        // which is what the driver's own heuristic already searches for.
        constexpr size_t most_added_candidates = 96;
        constexpr size_t most_candidates_per_tile = 16;
        constexpr int most_options_per_stage = 4;
        constexpr int most_custom_options = 256;

        const vector<int> algorithm_ids = cublas_algorithm_ids(heuristics);

        const size_t before = plan.candidates.size();
        size_t tile_before = before;

        const auto candidate_budget_spent = [&]
        {
            return plan.candidates.size() - before >= most_added_candidates
                || plan.candidates.size() - tile_before >= most_candidates_per_tile;
        };

        size_t tile_index = 0;
        for (const LtTile& tile : lt_known_tiles)
        {
            if (tile_index++ < probed_tiles_begin) continue;
            if (plan.candidates.size() - before >= most_added_candidates) break;

            // A tile larger than the product is priced for an output that is
            // not there -- 1/rows + 1/columns charged over rows x columns of
            // which the shape has fewer -- so the traffic the tie-break reads
            // for it is a fiction. Skip it before the sweep rather than after,
            // because the budgets above count candidates kept, not checks
            // attempted: a shape no wide tile fits otherwise pays the whole
            // enumeration (13,460 configurations in 0.86 s on this card) and
            // keeps nothing. An attention QK^T at n = 64 is exactly that.
            if (tile.rows > m || tile.columns > n) continue;

            tile_before = plan.candidates.size();

            for (const int id : algorithm_ids)
            {
                if (candidate_budget_spent()) break;

                cublasLtMatmulAlgo_t algorithm{};
                if (cublasLtMatmulAlgoInit(device::get_cublas_lt_handle(),
                                           plan.key.compute_type(), CUDA_R_32F,
                                           dtype_a, dtype_b, out_dtype, out_dtype,
                                           id, &algorithm) != CUBLAS_STATUS_SUCCESS)
                {
                    device::reset_last_error();
                    continue;
                }

                vector<int> stages = cublas_algorithm_stages(algorithm);

                int custom_maximum = 0;
                size_t written = 0;
                cublasLtMatmulAlgoCapGetAttribute(&algorithm, CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX,
                                                  &custom_maximum, sizeof(custom_maximum), &written);
                custom_maximum = min(custom_maximum, most_custom_options);

                configure_algorithm(algorithm, CUBLASLT_ALGO_CONFIG_TILE_ID, tile.id);
                configure_algorithm(algorithm, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, 1);
                configure_algorithm(algorithm, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                                    CUBLASLT_REDUCTION_SCHEME_NONE);
                configure_algorithm(algorithm, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, 0);

                // Sweep the custom options rather than keep the first that
                // checks out. They do not "differ by well under a percent" as
                // this once claimed: over the timed configurations the first
                // valid option is 55.0% slower than the best one of the same
                // tile on 128x160, 31.1% on 128x192, 30.0% on 128x240 and
                // 29.9% on 256x96. Which one wins has to be timed, so keep
                // them all -- up to most_options_per_stage -- and let
                // autotune_matmul_plan decide.
                for (const int stage : stages)
                {
                    if (candidate_budget_spent()) break;

                    configure_algorithm(algorithm, CUBLASLT_ALGO_CONFIG_STAGES_ID, stage);

                    int kept_options = 0;
                    for (int custom = 0;
                         custom <= custom_maximum
                         && kept_options < most_options_per_stage
                         && !candidate_budget_spent();
                         ++custom)
                    {
                        configure_algorithm(
                            algorithm, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, custom);
                        if(append_checked_candidate(plan, algorithm, tile.traffic())) ++kept_options;
                    }
                }
            }
        }
    }

    // cuDNN ships a matmul engine set of its own, and for the dense
    // benchmark's 8192x1024x1024 bf16 hidden layer it contains a kernel
    // cuBLASLt does not expose: 189.6 us at 235 W against cuBLASLt's choice
    // between 201.2 us at 169 W and 192.4 us at 265 W. An exhaustive sweep of
    // all 13,460 cuBLASLt configurations for that shape has nothing
    // comparable. matmul::cudnn::create() declines everything it has no
    // measured reason to serve -- see the guards there -- so on most shapes
    // this is one function call that returns nullptr and costs nothing.
    //
    // The candidates are appended to the SAME list the cuBLASLt algorithms
    // are in, so there is one timing loop and one selection rule rather than
    // two competing ones. They carry infinite traffic, which is not a
    // pessimistic estimate but an admission: a cuDNN engine has no tile id,
    // so tile_traffic cannot price it at all.
    void add_cudnn_candidates(MatmulPlan& plan)
    {
        plan.cudnn_plan.reset(matmul::cudnn::create(plan.key.problem));
        if (!plan.cudnn_plan) return;

        const int count = matmul::cudnn::candidate_count(plan.cudnn_plan.get());
        for (int candidate = 0; candidate < count; ++candidate)
        {
            const auto info = matmul::cudnn::candidate(plan.cudnn_plan.get(), candidate);
            MatmulCandidate entry;
            entry.workspace_bytes = info.workspace_bytes;
            entry.cudnn_candidate = candidate;
            plan.candidates.push_back(entry);
        }
    }

    // Rows and columns of an operand as stored, when op(X) is rows x columns.
    pair<int, int> stored_extent(cublasOperation_t operation, int rows, int columns)
    {
        return operation == CUBLAS_OP_N ? pair{rows, columns} : pair{columns, rows};
    }

    // cuBLASLt's heuristic answers for D = op(A) op(B) (+ C, laid out as D)
    // that fit in the workspace, the failed ones already dropped.
    cublasStatus_t query_lt_heuristics(const LtPlan& plan, const LtDescriptor& descriptor,
                                       uint64_t workspace_limit, int requested,
                                       vector<cublasLtMatmulHeuristicResult_t>& results)
    {
        auto preference = create_lt_resource<LtPreference>(cublasLtMatmulPreferenceCreate);
        set_attribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, workspace_limit);

        results.assign(size_t(requested), {});
        int returned = 0;
        const cublasStatus_t status = cublasLtMatmulAlgoGetHeuristic(
            device::get_cublas_lt_handle(), descriptor.get(), plan.a.get(), plan.b.get(),
            plan.output.get(), plan.output.get(),
            preference.get(), requested, results.data(), &returned);

        results.resize(status == CUBLAS_STATUS_SUCCESS ? size_t(max(returned, 0)) : 0);
        erase_if(results, [](const auto& result) { return result.state != CUBLAS_STATUS_SUCCESS; });
        return status;
    }

    LtDescriptor lt_descriptor(cublasComputeType_t compute, cublasOperation_t transa, cublasOperation_t transb)
    {
        auto descriptor = create_lt_resource<LtDescriptor>(cublasLtMatmulDescCreate, compute, CUDA_R_32F);
        set_attribute(descriptor, CUBLASLT_MATMUL_DESC_TRANSA, transa);
        set_attribute(descriptor, CUBLASLT_MATMUL_DESC_TRANSB, transb);
        return descriptor;
    }

    void create_matmul_layouts(LtPlan& lt, const matmul::cudnn::Problem& problem)
    {
        const auto [a_rows, a_cols] = stored_extent(problem.transA, problem.m, problem.k);
        const auto [b_rows, b_cols] = stored_extent(problem.transB, problem.k, problem.n);
        lt.a = create_lt_resource<LtLayout>(
            cublasLtMatrixLayoutCreate, problem.dtype_a, a_rows, a_cols, problem.lda ? problem.lda : a_rows);
        lt.b = create_lt_resource<LtLayout>(
            cublasLtMatrixLayoutCreate, problem.dtype_b, b_rows, b_cols, problem.ldb ? problem.ldb : b_rows);
        lt.output = create_lt_resource<LtLayout>(
            cublasLtMatrixLayoutCreate, problem.out_dtype, problem.m, problem.n, problem.ldd ? problem.ldd : problem.m);
    }

    void create_matmul_descriptors(MatmulPlan& plan)
    {
        const auto& problem = plan.key.problem;
        LtPlan& lt = plan.lt;
        lt.descriptor = lt_descriptor(plan.key.compute_type(), problem.transA, problem.transB);

        const LtDescriptor& descriptor = lt.descriptor;
        set_attribute(descriptor, CUBLASLT_MATMUL_DESC_EPILOGUE, problem.epilogue);
        set_attribute(descriptor, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, problem.out_dtype);

        if(problem.epilogue == CUBLASLT_EPILOGUE_RELU_AUX_BIAS)
            throw_if(problem.m % 128 != 0,
                     "cuBLASLt ReLU bitmask problem.epilogue requires m % 128 == 0, got {}.",
                     problem.m);
        if(is_one_of(problem.epilogue, CUBLASLT_EPILOGUE_GELU_AUX_BIAS, CUBLASLT_EPILOGUE_RELU_AUX_BIAS))
            set_attribute(descriptor, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, int64_t(problem.m));

        create_matmul_layouts(lt, problem);
    }

    void select_matmul_candidates(MatmulPlan& plan, bool tune)
    {
        vector<cublasLtMatmulHeuristicResult_t> results;
        CHECK_CUBLAS(query_lt_heuristics(plan.lt, plan.lt.descriptor,
                                         cublas_lt_workspace_search_bytes, lt_heuristic_candidates,
                                         results));

        // The first valid heuristic serves deterministic calls and remains
        // the fallback until a faster kernel has been measured.
        if (!results.empty())
            plan.lt.select_algorithm(results.front().algo, results.front().workspaceSize);
        if (!tune) return;

        for(const auto& result : results)
        {
            int tile = CUBLASLT_MATMUL_TILE_UNDEFINED;
            int split_k = 1;
            size_t written = 0;
            cublasLtMatmulAlgoConfigGetAttribute(
                &result.algo, CUBLASLT_ALGO_CONFIG_TILE_ID,
                &tile, sizeof(tile), &written);
            cublasLtMatmulAlgoConfigGetAttribute(
                &result.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                &split_k, sizeof(split_k), &written);
            plan.candidates.push_back(
                {result.algo, result.workspaceSize, tile_traffic(tile, split_k)});
        }
        add_wide_tile_candidates(plan, results);
        add_cudnn_candidates(plan);
        if (plan.candidates.size() <= 1) plan.drop_candidates();
    }

    MatmulPlan& get_matmul_plan(const MatmulPlanKey& key)
    {
        auto& plans = thread_state().matmul_plans;
        auto it = plans.find(key);
        if (it != plans.end()) return it->second;

        throw_if(device::cuda_matmul_plan_creation_forbidden(),
                 "matmul plan forbidden (warmup incomplete).");

        detail::make_bounded_cache_room(plans, cublas_lt_plan_cache_capacity);

        MatmulPlan plan;
        plan.key = key;
        create_matmul_descriptors(plan);

        const bool tune = !device::deterministic_algorithms();

        if (!tune || !load_cached_matmul_plan(plan))
            select_matmul_candidates(plan, tune);

        return plans.emplace(key, std::move(plan)).first->second;
    }

    // --- verifying a candidate from another library -----------------------
    //
    // A cuBLASLt candidate is the same kernel family answering the same
    // descriptor, so the tuner has never had to ask whether a candidate is
    // CORRECT, only which is fastest. A cuDNN candidate is a different
    // library reading the same memory through strides this file derived by
    // hand, and a stride derived wrongly does not fail: it returns a
    // confidently wrong tensor. So every cuDNN candidate is checked against
    // the cuBLASLt answer on the caller's own data before it is timed, and a
    // candidate that disagrees is dropped rather than ranked.
    //
    // The check reads three windows of the destination -- head, middle and
    // tail -- rather than all of it. That is not a sample of a random
    // process: an operand read through a wrong stride, or a bias broadcast
    // along the wrong axis, is wrong in nearly every element, so a few
    // thousand elements settle it, while the windows at the two ends are
    // where a tail-handling bug would hide. It costs three 8 KB copies per
    // candidate and no device memory at all, because it reuses the
    // destination the tuner is already writing into -- run_lt_matmul_cached
    // overwrites it with the real call the moment the tuner returns.
    constexpr size_t verification_window_elements = 4096;

    float bf16_bits_to_float(uint16_t bits)
    {
        const uint32_t widened = uint32_t(bits) << 16;
        float value = 0.0f;
        memcpy(&value, &widened, sizeof(value));
        return value;
    }

    bool read_verification_windows(const void* source, size_t elements,
                                   vector<uint16_t>& windows, DeviceStream stream)
    {
        if (elements == 0) return false;

        const size_t window = min(elements, verification_window_elements);
        const size_t offsets[3] = {0, (elements - window) / 2, elements - window};

        windows.resize(window * 3);

        for (size_t index = 0; index < 3; ++index)
            if (cudaMemcpyAsync(windows.data() + index * window,
                                static_cast<const uint16_t*>(source) + offsets[index],
                                window * sizeof(uint16_t),
                                cudaMemcpyDeviceToHost, stream) != cudaSuccess)
            {
                device::reset_last_error();
                return false;
            }

        if (cudaStreamSynchronize(stream) != cudaSuccess)
        {
            device::reset_last_error();
            return false;
        }

        return true;
    }

    bool verification_windows_agree(const vector<uint16_t>& reference,
                                    const vector<uint16_t>& candidate)
    {
        if (reference.empty() || reference.size() != candidate.size()) return false;

        double sum_of_squares = 0.0;
        for (const uint16_t bits : reference)
        {
            const double value = bf16_bits_to_float(bits);
            sum_of_squares += value * value;
        }
        const double root_mean_square = sqrt(sum_of_squares / double(reference.size()));

        // bf16 carries about three decimal digits, so 2e-2 is the gate the
        // probe used against the same reference. Dividing by the tensor's own
        // RMS rather than by each element keeps a sample that landed on a
        // ReLU zero from manufacturing a failure.
        const double floor_value = max(1e-6, 0.01 * root_mean_square);

        for (size_t index = 0; index < reference.size(); ++index)
        {
            const double want = bf16_bits_to_float(reference[index]);
            const double got  = bf16_bits_to_float(candidate[index]);
            if (fabs(want - got) / max(floor_value, fabs(want)) > 2e-2) return false;
        }

        return true;
    }

    struct CandidateRunner
    {
        MatmulPlan& plan;
        MatmulInvocation invocation;
        void* workspace;

        cublasStatus_t launch_lt(size_t index) const
        {
            const MatmulCandidate& candidate = plan.candidates[index];
            return plan.lt.launch(invocation, plan.lt.descriptor, &candidate.algorithm,
                                  workspace, candidate.workspace_bytes);
        }

        bool launch_cudnn(size_t index) const
        {
            return plan.launch_cudnn(invocation, plan.candidates[index].cudnn_candidate, workspace);
        }
    };

    struct TimingResult
    {
        size_t index;
        float milliseconds;
    };

    // One untimed launch first, so a launch that fails, or that builds a plan
    // of its own on first use, is not what gets timed. The events are this
    // call's own: a plan built inside that first launch times its own.
    optional<float> time_candidate(const function<bool()>& launch, DeviceStream stream, int timed_runs)
    {
        if(!launch()) return nullopt;
        const device::CudaEvent start(cudaEventDefault), stop(cudaEventDefault);
        return device::time_on_device(stream, launch, timed_runs, start, stop);
    }

    // Times every launch, then those within reach of the fastest again in the
    // reverse order, each keeping its better reading. One pass reads each at
    // whatever clock the card has reached by then, and a clock still moving
    // favours those timed at its faster end: two separately tuned runs of the
    // HIGGS network on an RTX 3060 Laptop came out 3% apart. The ranking that
    // decides rests on two readings taken at opposite ends of the drift. A
    // launch that returns false stays at infinity.
    void time_launches(span<float> times, const function<bool(size_t)>& launch,
                       DeviceStream stream, int timed_runs)
    {
        const auto measure = [&](size_t index)
        {
            const optional<float> milliseconds = time_candidate(
                [&] { return launch(index); }, stream, timed_runs);
            if(!milliseconds)
            {
                device::reset_last_error();
                return;
            }
            times[index] = min(times[index], *milliseconds);
        };

        for(size_t index = 0; index < times.size(); ++index) measure(index);

        constexpr float reach = 1.25f;
        const float limit = *min_element(times.begin(), times.end()) * reach;
        if(!(limit < numeric_limits<float>::infinity())) return;
        for(size_t index = times.size(); index-- > 0;)
            if(times[index] <= limit) measure(index);
    }

    TimingResult time_lt_candidates(const CandidateRunner& call, vector<float>& times, int timed_runs)
    {
        time_launches(times, [&](size_t index)
        {
            return !call.plan.candidates[index].is_cudnn()
                && call.launch_lt(index) == CUBLAS_STATUS_SUCCESS;
        }, call.invocation.stream, timed_runs);

        TimingResult best{call.plan.candidates.size(), numeric_limits<float>::infinity()};
        for(size_t index = 0; index < times.size(); ++index)
            if(times[index] < best.milliseconds) best = {index, times[index]};
        return best;
    }

    // cuDNN candidates are checked against the fastest cuBLASLt answer, then
    // timed; the result is the fastest of either library.
    TimingResult time_cudnn_candidates(const CandidateRunner& call,
                                       vector<float>& times,
                                       TimingResult fastest_lt,
                                       bool destination_is_operand,
                                       int timed_runs)
    {
        TimingResult best = fastest_lt;
        if(!call.plan.cudnn_plan) return best;

        const size_t elements = destination_bytes(call.plan.key.problem) / sizeof(uint16_t);
        vector<uint16_t> reference;
        vector<uint16_t> candidate;
        const bool comparable = fastest_lt.index < call.plan.candidates.size()
            && !destination_is_operand && elements > 0
            && call.launch_lt(fastest_lt.index) == CUBLAS_STATUS_SUCCESS
            && read_verification_windows(call.invocation.d, elements, reference, call.invocation.stream);
        if(!comparable) device::reset_last_error();

        for(size_t index = 0; comparable && index < call.plan.candidates.size(); ++index)
        {
            const MatmulCandidate& option = call.plan.candidates[index];
            if(!option.is_cudnn() || !call.launch_cudnn(index)) continue;
            if(cudaStreamSynchronize(call.invocation.stream) != cudaSuccess)
            {
                device::reset_last_error();
                continue;
            }
            if(!read_verification_windows(call.invocation.d, elements, candidate, call.invocation.stream)) continue;
            if(!verification_windows_agree(reference, candidate))
            {
                logging::warning() << "cudnn matmul: candidate "
                    << matmul::cudnn::candidate(
                           call.plan.cudnn_plan.get(), option.cudnn_candidate).name
                    << " disagreed with cuBLASLt and was dropped.\n";
                continue;
            }

            const optional<float> milliseconds = time_candidate(
                [&] { return call.launch_cudnn(index); }, call.invocation.stream, timed_runs);
            if(!milliseconds)
            {
                device::reset_last_error();
                continue;
            }
            times[index] = *milliseconds;
            if(*milliseconds < best.milliseconds) best = {index, *milliseconds};
        }
        return best;
    }

    // The energy model is valid only within cuBLASLt. Cross-library selection
    // uses measured time because cuDNN does not expose tile traffic.
    size_t select_energy_aware_lt(const MatmulPlan& plan, span<const float> times, TimingResult fastest)
    {
        constexpr float tolerance = float(lt_tile_tolerance_percent) / 100.0f;
        constexpr float traffic_budget = float(lt_traffic_budget_per_10000) / 10000.0f;

        size_t best = fastest.index;
        if(best >= plan.candidates.size()) return best;

        const float allowed_ms = fastest.milliseconds * (1.0f + tolerance);
        const float allowed_energy = fastest.milliseconds
                                   * tile_power_watts(plan.candidates[best].traffic);
        float least_traffic = plan.candidates[best].traffic;
        for(size_t index = 0; index < plan.candidates.size(); ++index)
        {
            const MatmulCandidate& candidate = plan.candidates[index];
            if(candidate.is_cudnn()
               || candidate.traffic > traffic_budget
               || candidate.traffic > least_traffic
               || times[index] > allowed_ms
               || times[index] * tile_power_watts(candidate.traffic) >= allowed_energy)
                continue;

            constexpr float resolvable = 0.02f;
            if(candidate.traffic == least_traffic
               && times[index] >= times[best] * (1.0f - resolvable))
                continue;
            least_traffic = candidate.traffic;
            best = index;
        }
        return best;
    }

    size_t select_cross_source(const MatmulPlan& plan, span<const float> times,
                               size_t best_lt, TimingResult fastest_any)
    {
        if(fastest_any.index >= plan.candidates.size()
           || !plan.candidates[fastest_any.index].is_cudnn()
           || best_lt >= plan.candidates.size())
            return best_lt;

        constexpr float gain = float(cross_source_gain_percent) / 100.0f;
        return fastest_any.milliseconds * (1.0f + gain) < times[best_lt]
             ? fastest_any.index : best_lt;
    }

    // One trace line for a cuBLASLt tuning (device::log_kernel_choice), whose
    // `totals` hold each candidate's time over `timed_runs` calls. The problem
    // is the product's shape as cuBLASLt sees it, column-major: m, n, k, the
    // operations on A and B, the three types and the epilogue, then `flags`.
    // A winning cuBLASLt kernel, `algorithm`, is named by its algorithm, its
    // tile, by shape when lt_known_tiles has it, and its split, and `winner`
    // follows; without one `winner` is the whole name.
    void log_lt_choice(string_view site, const matmul::cudnn::Problem& problem, bool tf32, string_view flags,
                       const cublasLtMatmulAlgo_t* algorithm, string_view winner,
                       span<const float> totals, int timed_runs)
    {
        if (!logging::enabled(logging::Level::Debug)) return;

        string name;
        if (algorithm)
        {
            const auto config = [algorithm](cublasLtMatmulAlgoConfigAttributes_t attribute)
            {
                int value = 0;
                size_t written = 0;
                cublasLtMatmulAlgoConfigGetAttribute(algorithm, attribute, &value, sizeof(value), &written);
                return value;
            };
            const int tile = config(CUBLASLT_ALGO_CONFIG_TILE_ID);
            const LtTile* const known = ranges::find(lt_known_tiles, tile, &LtTile::id);
            name = format("cuBLASLt algo {} tile ", config(CUBLASLT_ALGO_CONFIG_ID));
            name += known == ranges::end(lt_known_tiles) ? format("id {}", tile)
                                                         : format("{}x{}", known->rows, known->columns);
            if (const int split = config(CUBLASLT_ALGO_CONFIG_SPLITK_NUM); split > 1)
                name += format(" split-k {}", split);
        }
        name += winner;

        const auto named = [](const auto& names, int value) -> string_view
        {
            for (const auto& [listed, label] : names)
                if (listed == value) return label;
            return " other";
        };
        constexpr pair<int, string_view> types[] = {
            {CUDA_R_32F, " fp32"}, {CUDA_R_16BF, " bf16"}, {CUDA_R_16F, " fp16"}, {CUDA_R_8I, " int8"}};
        constexpr pair<int, string_view> epilogues[] = {
            {CUBLASLT_EPILOGUE_DEFAULT, ""}, {CUBLASLT_EPILOGUE_RELU, " relu"}, {CUBLASLT_EPILOGUE_BIAS, " bias"},
            {CUBLASLT_EPILOGUE_RELU_BIAS, " bias relu"}, {CUBLASLT_EPILOGUE_RELU_AUX_BIAS, " bias relu mask"},
            {CUBLASLT_EPILOGUE_GELU_AUX_BIAS, " bias gelu aux"}, {CUBLASLT_EPILOGUE_BGRADA, " bias gradient"}};
        constexpr string_view operations = "NTC";

        string text = format("m={} n={} k={} {}{}{}{} to{}{}{}{}{}", problem.m, problem.n, problem.k,
                             operations[size_t(problem.transA)], operations[size_t(problem.transB)],
                             named(types, problem.dtype_a), named(types, problem.dtype_b),
                             named(types, problem.out_dtype), named(epilogues, problem.epilogue),
                             problem.beta_is_zero ? "" : " accumulate", tf32 ? " tf32" : "", flags);
        if (problem.lda || problem.ldb || problem.ldd)
            text += format(" ld {} {} {}", problem.lda, problem.ldb, problem.ldd);

        vector<float> milliseconds;
        for (const float total : totals) milliseconds.push_back(total / float(timed_runs));
        device::log_kernel_choice(site, text, name, milliseconds);
    }

    // Nothing can be timed on a stream being captured into a graph; the plan
    // stays untuned until a call outside the capture. A plan is never left
    // untuned in deterministic mode (get_matmul_plan).
    void autotune_matmul_plan(MatmulPlan& plan, const MatmulInvocation& invocation)
    {
        PROFILE_SCOPE_HOST("lt:autotune");
        if(device::stream_capturing(invocation.stream)) return;

        // A cuDNN graph has no alpha node, so only alpha == 1 is comparable.
        if(plan.cudnn_plan && invocation.alpha != 1.0f)
        {
            plan.release_cudnn();
            erase_if(plan.candidates, [](const MatmulCandidate& candidate) {
                return candidate.is_cudnn();
            });
            if(plan.candidates.size() <= 1) return plan.drop_candidates();
        }

        if(device::lanes_available() > 1) device::synchronize();
        size_t workspace_bytes = 0;
        for(const MatmulCandidate& candidate : plan.candidates)
            workspace_bytes = max(workspace_bytes, candidate.workspace_bytes);

        // When D is also C, the timed runs write a destination of their own, so
        // that C is added once. It skips the block cache and is freed on return:
        // in the shared scratch or the cache, which only grow, it would stay
        // resident for good. The scratch is ensured first, through the cache.
        const bool destination_is_operand =
            invocation.beta != 0.0f && invocation.c == invocation.d;
        optional<device::CudaBlockCacheBypass> release_destination;
        Buffer destination(Device::CUDA);
        void* workspace = nullptr;
        try
        {
            workspace = ensure_shared_scratch(workspace_bytes);
            if (destination_is_operand) release_destination.emplace();
            if (destination_is_operand) destination.grow_to(Index(destination_bytes(plan.key.problem)));
        }
        catch(const exception&)
        {
            return plan.drop_candidates();
        }

        CandidateRunner call{plan, invocation, workspace};
        if (destination_is_operand)
            call.invocation.d = destination.data();
        constexpr int timed_runs = 7;
        vector<float> times(plan.candidates.size(), numeric_limits<float>::infinity());

        const TimingResult fastest_lt = time_lt_candidates(call, times, timed_runs);
        const TimingResult fastest_any =
            time_cudnn_candidates(call, times, fastest_lt, destination_is_operand, timed_runs);

        const size_t best_lt = select_energy_aware_lt(plan, times, fastest_lt);

        if(best_lt < plan.candidates.size())
            plan.lt.select_algorithm(plan.candidates[best_lt].algorithm, plan.candidates[best_lt].workspace_bytes);

        const size_t chosen = select_cross_source(plan, times, best_lt, fastest_any);
        const bool cudnn_chosen = chosen < plan.candidates.size()
                               && plan.candidates[chosen].is_cudnn();
        if(cudnn_chosen)
        {
            plan.cudnn_candidate = plan.candidates[chosen].cudnn_candidate;
            plan.cudnn_workspace_bytes = plan.candidates[chosen].workspace_bytes;
        }
        else
            plan.release_cudnn();

        // The times are every candidate's in the order they were gathered: the
        // heuristic's ranking, the wide tiles, then cuDNN's engines. A tuning
        // has no baseline. "by energy" marks a cuBLASLt kernel that the energy
        // rule took over the fastest one.
        const bool lt_chosen = !cudnn_chosen && best_lt < plan.candidates.size();
        log_lt_choice("cuBLASLt autotune", plan.key.problem, plan.key.tf32, "",
                      lt_chosen ? &plan.candidates[best_lt].algorithm : nullptr,
                      cudnn_chosen ? format("cuDNN engine {}",
                                            matmul::cudnn::candidate(plan.cudnn_plan.get(),
                                                                     plan.cudnn_candidate).name)
                      : !lt_chosen ? "cuBLASLt heuristic default"
                      : best_lt != fastest_lt.index ? " by energy" : "",
                      times, timed_runs);

        plan.candidates.clear();
        if(fastest_lt.milliseconds < numeric_limits<float>::infinity())
            store_cached_matmul_plan(plan);
    }

    // --- strided-batched products --------------------------------------------
    //
    // Materialized attention multiplies one small matrix per batch and head,
    // and those products went to cublasGemmStridedBatchedEx with cuBLAS's
    // default kernel. At a translation transformer's 130-token sequences the
    // scores are 130 wide, which no aligned tensor-core kernel loads, and the
    // default answered with kernels that cuBLASLt's own candidates beat. Each
    // shape is now timed once against those candidates -- for TF32 also the
    // full-fp32 ones, never less accurate -- with the default among them, so a
    // shape it serves best keeps it.
    struct BatchedGemmKey
    {
        MatmulPlanKey product;
        long long stride_a;
        long long stride_b;
        long long stride_c;
        int batch;
        long long stride_bias = 0;

        bool operator==(const BatchedGemmKey&) const noexcept = default;
    };

    struct BatchedGemmKeyHash
    {
        size_t operator()(const BatchedGemmKey& key) const noexcept
        {
            return hash_combine(MatmulPlanKeyHash{}(key.product), key.stride_a, key.stride_b,
                                key.stride_c, key.batch, key.stride_bias);
        }
    };

    // The bytes the shared scratch already holds on this lane. Only kernels
    // that fit in them are candidates, so tuning never raises the footprint.
    size_t shared_scratch_bytes()
    {
        return size_t(thread_state().workspaces[size_t(device::active_lane())]
                          [size_t(device::GraphWorkspaceKind::SharedScratch)].byte_size());
    }

    cublasStatus_t launch_batched_default(const BatchedGemmKey& key, const MatmulInvocation& call)
    {
        const auto& p = key.product.problem;
        if (p.epilogue != CUBLASLT_EPILOGUE_DEFAULT) return CUBLAS_STATUS_NOT_SUPPORTED;

        return cublasGemmStridedBatchedEx(device::get_cublas_handle(), p.transA, p.transB,
                                          p.m, p.n, p.k, &call.alpha,
                                          call.a, p.dtype_a, p.lda, key.stride_a,
                                          call.b, p.dtype_b, p.ldb, key.stride_b,
                                          &call.beta, call.d, p.out_dtype, p.ldd, key.stride_c,
                                          key.batch, key.product.compute_type(), CUBLAS_GEMM_DEFAULT);
    }

    // Times the default and the cuBLASLt candidates on the call's own
    // operands; beta is 0, so the repeated runs only rewrite the output the
    // caller is about to write. A bias epilogue has no default to time: with
    // no candidate the plan stays empty and the caller takes its other path.
    void tune_batched_gemm(const BatchedGemmKey& key, const MatmulInvocation& call, LtPlan& plan)
    {
        const auto& problem = key.product.problem;
        create_matmul_layouts(plan, problem);
        const auto set_batch = [&](const LtLayout& layout, int64_t stride)
        {
            set_attribute(layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, key.batch);
            set_attribute(layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, stride);
        };
        set_batch(plan.a, key.stride_a);
        set_batch(plan.b, key.stride_b);
        set_batch(plan.output, key.stride_c);

        PROFILE_SCOPE_HOST("lt:batched_autotune");

        const auto primary = key.product.compute_type();
        vector<cublasComputeType_t> computes{primary};
        if (primary == CUBLAS_COMPUTE_32F_FAST_TF32) computes.push_back(CUBLAS_COMPUTE_32F);

        struct Candidate
        {
            size_t compute;
            cublasLtMatmulAlgo_t algorithm;
            size_t workspace_bytes;
        };

        vector<LtDescriptor> descriptors;
        vector<Candidate> candidates;
        const uint64_t workspace_limit = shared_scratch_bytes();

        constexpr int requested = 16;
        for (size_t index = 0; index < computes.size(); ++index)
        {
            auto& descriptor = descriptors.emplace_back(lt_descriptor(computes[index], problem.transA, problem.transB));
            if (problem.epilogue != CUBLASLT_EPILOGUE_DEFAULT)
            {
                set_attribute(descriptor, CUBLASLT_MATMUL_DESC_EPILOGUE, problem.epilogue);
                set_attribute(descriptor, CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE, int64_t(key.stride_bias));
                set_attribute(descriptor, CUBLASLT_MATMUL_DESC_BIAS_POINTER, call.bias);
            }
            vector<cublasLtMatmulHeuristicResult_t> results;
            if (query_lt_heuristics(plan, descriptor,
                                    workspace_limit, requested, results) != CUBLAS_STATUS_SUCCESS)
                continue;
            for (const auto& result : results)
                candidates.push_back({index, result.algo, result.workspaceSize});
        }

        void* const workspace = workspace_limit > 0 ? ensure_shared_scratch(workspace_limit) : nullptr;
        constexpr int timed_runs = 7;

        // Index candidates.size() is cuBLAS's default.
        const auto launch = [&](size_t index)
        {
            if (index == candidates.size()) return launch_batched_default(key, call) == CUBLAS_STATUS_SUCCESS;
            const Candidate& candidate = candidates[index];
            return plan.launch(call, descriptors[candidate.compute], &candidate.algorithm,
                               workspace, candidate.workspace_bytes)
                   == CUBLAS_STATUS_SUCCESS;
        };

        vector<float> times(candidates.size() + 1, numeric_limits<float>::infinity());
        time_launches(times, launch, call.stream, timed_runs);

        // Index candidates.size() is the default, which needs no plan.
        const size_t best = size_t(min_element(times.begin(), times.end()) - times.begin());
        const bool served = times[best] < numeric_limits<float>::infinity();

        // The times are each cuBLASLt candidate's, in the heuristic's order for
        // the key's compute type and then, under TF32, for full fp32, and last
        // the default kernel's, infinite with a bias epilogue, which has none.
        const bool lt_chosen = served && best < candidates.size();
        log_lt_choice("strided-batched GEMM", problem, key.product.tf32,
                      format(" batch {} stride {} {} {} {}", key.batch, key.stride_a, key.stride_b,
                             key.stride_c, key.stride_bias),
                      lt_chosen ? &candidates[best].algorithm : nullptr,
                      !served ? "no batched kernel"
                      : !lt_chosen ? "cuBLAS default"
                      : candidates[best].compute > 0 ? " full fp32" : "",
                      times, timed_runs);

        if (!lt_chosen) return;

        plan.descriptor = std::move(descriptors[candidates[best].compute]);
        plan.select_algorithm(candidates[best].algorithm, candidates[best].workspace_bytes);
    }

    // Both entry points share the cache. An empty descriptor records a win
    // for the default kernel, or the absence of a usable bias epilogue.
    bool try_batched_lt(const BatchedGemmKey& key, const MatmulInvocation& call)
    {
        thread_local unordered_map<BatchedGemmKey, LtPlan, BatchedGemmKeyHash> plans;
        auto found = plans.find(key);
        if (found == plans.end())
        {
            if (!device::variant_timing_allowed()) return false;
            LtPlan plan;
            tune_batched_gemm(key, call, plan);
            detail::make_bounded_cache_room(plans, cublas_lt_plan_cache_capacity);
            found = plans.emplace(key, std::move(plan)).first;
        }

        const LtPlan& plan = found->second;
        if (!plan.descriptor) return false;
        // The layout is cached, but a new batch may have a different bias buffer.
        if (key.product.problem.epilogue != CUBLASLT_EPILOGUE_DEFAULT)
            set_attribute(plan.descriptor, CUBLASLT_MATMUL_DESC_BIAS_POINTER, call.bias);
        plan.run(call);
        return true;
    }
}

void* ensure_workspace_bytes(device::GraphWorkspaceKind kind, Index minimum_bytes)
{
    if (device::active_lane() == 0)
        if (const optional<void*> graph_workspace =
                device::graph_workspace_override(kind, minimum_bytes))
            return *graph_workspace;

    Buffer& buffer = thread_state().workspaces[static_cast<size_t>(device::active_lane())][static_cast<size_t>(kind)];
    if (minimum_bytes > buffer.byte_size() && buffer.data())
    {
        throw_if(device::cuda_allocation_growth_forbidden(),
                 "workspace growth forbidden (warmup incomplete).");
        device::synchronize(device::get_compute_stream());
    }
    const Index before = buffer.byte_size();
    void* pointer = buffer.ensure<uint8_t>(minimum_bytes);
    if (buffer.byte_size() > before)
        memory_debug::record(string("workspace.") + device::graph_workspace_labels[static_cast<size_t>(kind)],
                             device::graph_workspace_labels[static_cast<size_t>(kind)],
                             buffer.byte_size() - before, "high_water");
    return pointer;
}

void release_thread_workspaces()
{
    device::synchronize(device::get_compute_stream());
    for (auto& lane : thread_state().workspaces)
        for (Buffer& buffer : lane)
            buffer.resize_bytes(0, Device::CUDA);
}

string device::lt_plan_cache_directory() noexcept
{
    try
    {
        return lt_plan_cache_path().string();
    }
    catch (const exception&)
    {
        return {};
    }
}

optional<int> device::remembered_choice(const string& name)
{
    if (deterministic_algorithms() || lt_plan_cache_path().empty()) return nullopt;

    ifstream stream(remembered_choice_file(name));
    string stored_name;
    int choice = 0;
    if (!getline(stream, stored_name) || stored_name != name || !(stream >> choice)) return nullopt;
    return choice;
}

void device::remember_choice(const string& name, int choice)
{
    if (deterministic_algorithms() || lt_plan_cache_path().empty()) return;
    write_tuning_cache_file(remembered_choice_file(name), format("{}\n{}\n", name, choice));
}

static cublasLtEpilogue_t native_epilogue(const LinearEpilogue epilogue)
{
    switch(epilogue)
    {
    case LinearEpilogue::Default:      return CUBLASLT_EPILOGUE_DEFAULT;
    case LinearEpilogue::Relu:         return CUBLASLT_EPILOGUE_RELU;
    case LinearEpilogue::Bias:         return CUBLASLT_EPILOGUE_BIAS;
    case LinearEpilogue::ReluBias:     return CUBLASLT_EPILOGUE_RELU_BIAS;
    case LinearEpilogue::ReluAuxBias:  return CUBLASLT_EPILOGUE_RELU_AUX_BIAS;
    case LinearEpilogue::GeluAuxBias:  return CUBLASLT_EPILOGUE_GELU_AUX_BIAS;
    case LinearEpilogue::BiasGradient: return CUBLASLT_EPILOGUE_BGRADA;
    }
    return CUBLASLT_EPILOGUE_DEFAULT;
}

void run_lt_matmul_cached(
    int m, int n, int k,
    BlasOperation transA,
    BlasOperation transB,
    LinearEpilogue epilogue,
    const void* a_data, const void* b_data, void* d_data,
    const void* bias_pointer,
    DeviceDataType dtype_a,
    DeviceDataType dtype_b,
    DeviceDataType out_dtype,
    const void* aux_pointer,
    const void* addend,
    float alpha,
    float beta,
    int lda, int ldb, int ldd)
{
    // beta used to be derived from this pointer, so the combination could not
    // be asked for; now that it is a parameter, an addend at beta 0 is an
    // operand the kernel reads and discards. Say so rather than compute the
    // wrong sum quietly.
    throw_if(addend && beta == 0.0f,
             "run_lt_matmul_cached: an addend with beta 0 is a discarded operand.");

    const MatmulPlanKey key{
        {m, n, k, transA, transB, native_epilogue(epilogue), dtype_a, dtype_b, out_dtype,
         lda, ldb, ldd, beta == 0.0f},
        device::allow_tf32()
    };
    MatmulPlan& plan = get_matmul_plan(key);

    set_attribute(plan.lt.descriptor, CUBLASLT_MATMUL_DESC_BIAS_POINTER, bias_pointer);

    if (aux_pointer)
        set_attribute(plan.lt.descriptor, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER, aux_pointer);

    // C is the addend when there is one and the destination otherwise; at
    // beta 0 the kernel reads neither, which is why aliasing it to D was
    // always safe and still is.
    const void* const c_data = addend ? addend : d_data;

    const MatmulInvocation invocation{
        a_data, b_data, c_data, d_data, bias_pointer, alpha, beta,
        device::get_compute_stream()
    };
    if (!plan.candidates.empty()) autotune_matmul_plan(plan, invocation);

    if (!plan.try_cudnn(invocation, aux_pointer)) plan.lt.run(invocation);
}

void gemm_strided_batched_cuda(cublasOperation_t transa, cublasOperation_t transb,
                               int m, int n, int k,
                               const void* A, cudaDataType_t Atype, int lda, long long stride_a,
                               const void* B, cudaDataType_t Btype, int ldb, long long stride_b,
                               void* C, cudaDataType_t Ctype, int ldc, long long stride_c,
                               int batch_count,
                               float alpha, float beta)
{
    const MatmulPlanKey product{{m, n, k, transa, transb, CUBLASLT_EPILOGUE_DEFAULT,
                                 Atype, Btype, Ctype, lda, ldb, ldc, beta == 0.0f}, device::allow_tf32()};
    const BatchedGemmKey key{product, stride_a, stride_b, stride_c, batch_count};
    const MatmulInvocation call{A, B, C, C, nullptr, alpha, beta, device::get_compute_stream()};

    // A nonzero beta reads C, so repeated tuning launches would accumulate.
    if (beta != 0.0f || !try_batched_lt(key, call))
        CHECK_CUBLAS(launch_batched_default(key, call));
}

bool gemm_strided_batched_bias_cuda(int m, int n, int k,
                                    const void* A, long long stride_a,
                                    const void* B,
                                    void* D, long long stride_d,
                                    const void* bias, long long stride_bias,
                                    cudaDataType_t type, int batch_count)
{
    const MatmulPlanKey product{{m, n, k, CUBLAS_OP_N, CUBLAS_OP_N, CUBLASLT_EPILOGUE_BIAS,
                                 type, type, type, m, k, m}, device::allow_tf32()};
    const BatchedGemmKey key{product, stride_a, 0, stride_d, batch_count, stride_bias};
    return try_batched_lt(key, {A, B, D, D, bias, 1.0f, 0.0f, device::get_compute_stream()});
}

bool device::stream_capturing(DeviceStream stream)
{
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if(cudaStreamIsCapturing(stream, &capture) != cudaSuccess)
    {
        reset_last_error();
        return true;
    }
    return capture != cudaStreamCaptureStatusNone;
}

bool device::variant_timing_allowed()
{
    return !deterministic_algorithms() && !cuda_matmul_plan_creation_forbidden()
        && !stream_capturing(get_compute_stream());
}

void device::log_kernel_choice(string_view site, string_view problem, string_view winner,
                               span<const float> milliseconds)
{
    if (!logging::enabled(logging::Level::Debug)) return;

    // '|' separates the fields, so that a parser can split the line on it.
    const auto field = [](string_view text) { string clean(text); ranges::replace(clean, '|', '/'); return clean; };

    string line = format("kernel choice: {} | {} | {}", field(site), field(problem), field(winner));
    if (!milliseconds.empty())
    {
        line += " |";
        for (const float time : milliseconds) line += format(" {:.4g}", time);
        line += " ms";
    }
    logging::write(logging::Level::Debug, line + '\n');
}

optional<float> device::time_on_device(DeviceStream stream, const function<bool()>& launch, int runs,
                                       const CudaEvent& start, const CudaEvent& stop)
{
    // Enough for the host to queue a cuDNN graph per run, quadrupled while
    // the device still reaches the start event before the calls are queued.
    unsigned long long hold_nanoseconds = 20'000ULL + 30'000ULL * (unsigned long long)max(runs, 1);
    constexpr int most_holds = 3;

    for(int hold = 1; ; ++hold, hold_nanoseconds *= 4)
    {
        hold_stream(stream, hold_nanoseconds);
        record_event(start.get(), stream);
        bool ok = true;
        for(int run = 0; run < runs && ok; ++run) ok = launch();
        record_event(stop.get(), stream);

        const cudaError_t started = cudaEventQuery(start.get());
        if(started != cudaSuccess) reset_last_error();
        synchronize_event(stop.get());
        if(!ok) return nullopt;
        if(started != cudaErrorNotReady && hold < most_holds) continue;

        float milliseconds = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&milliseconds, start.get(), stop.get()));
        return milliseconds;
    }
}

int device::fastest_variant(const function<void()>& run_baseline,
                            const function<bool(int)>& run_variant, int variants,
                            float margin, vector<float>* milliseconds)
{
    if (milliseconds) milliseconds->clear();
    if (variants <= 0) return -1;

    constexpr int timed_runs = 3;
    constexpr float unserved = numeric_limits<float>::infinity();

    // Index `variants` is the baseline, timed only when some variant served.
    vector<float> times(size_t(variants) + 1, unserved);
    const auto served = [&] {
        return any_of(times.begin(), times.end() - 1, [](float time) { return time < unserved; });
    };
    time_launches(times, [&](size_t index)
    {
        if (index < size_t(variants)) return run_variant(int(index));
        if (!served()) return false;
        run_baseline();
        return true;
    }, get_compute_stream(), timed_runs);

    if (milliseconds)
        for (const float time : times) milliseconds->push_back(time / float(timed_runs));

    const int best = int(min_element(times.begin(), times.end() - 1) - times.begin());
    return times[size_t(best)] < times.back() * margin ? best : -1;
}

}

#else

namespace opennn
{

string device::lt_plan_cache_directory() noexcept { return {}; }

}

#endif
