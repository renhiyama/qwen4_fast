#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>
#if !defined(_WIN32)
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#endif
#if defined(__linux__)
#include <malloc.h>
#endif

// Fallback so this header also builds standalone; engine.cu / engine_iq.cu define
// CUDA_CHECK before including it and the real macro wins there.
#ifndef CUDA_CHECK
#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while(0)
#endif

namespace q4iq {

// ============================================================================
// Fast zero-copy CSV int64 parser (std::from_chars) + IEEE CRC32 for GEN_D IPC
// ============================================================================
static inline std::vector<int64_t> parse_i64_csv_fast(const char* p, size_t len) {
    std::vector<int64_t> v;
    if (!p || len == 0) return v;
    v.reserve(len / 5 + 8);
    const char* cur = p;
    const char* end = p + len;
    while (cur < end) {
        while (cur < end && (*cur == ',' || *cur == ' ' || *cur == '\t')) ++cur;
        if (cur >= end) break;
        const char* tok_end = cur;
        while (tok_end < end && *tok_end != ',') ++tok_end;
        int64_t val = 0;
        auto res = std::from_chars(cur, tok_end, val);
        if (res.ec == std::errc{}) {
            v.push_back(val);
        }
        cur = (tok_end < end) ? (tok_end + 1) : end;
    }
    return v;
}

static inline std::vector<int64_t> parse_i64_csv_fast(const std::string& s) {
    return parse_i64_csv_fast(s.data(), s.size());
}

// Standard IEEE 802.3 CRC32 over little-endian int64_t token bytes (matches Python zlib.crc32(array('q', ids))).
static inline uint32_t crc32_i64_prefix(const int64_t* ids, size_t n) {
    static uint32_t table[256];
    static bool inited = false;
    if (!inited) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            table[i] = c;
        }
        inited = true;
    }
    uint32_t crc = 0xFFFFFFFFu;
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(ids);
    const size_t nbytes = n * sizeof(int64_t);
    for (size_t i = 0; i < nbytes; ++i) {
        crc = table[(crc ^ bytes[i]) & 0xFFu] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFFu;
}

// ============================================================================
// Hybrid Prefix Cache for Qwen4-35B-A3B (30x GDN + PLE + 10x QSA tail + DF2)
// Shared cleanly by both engine_iq.cu (GdnConvT=float, ~73.0 MiB/slot) and
// Blackwell engine.cu (GdnConvT=__nv_bfloat16, ~71.6 MiB/slot).
//
// Checkpoints are strictly 64-token aligned (pos % 64 == 0), matching QSA's
// compress_ratio=4 and GDN Chunk-64 WY. All QSA KV for tokens [0..pos-1] stays
// valid in-place in VRAM; only GDN/PLE/indexer/DFlash state is copied out.
// ============================================================================
static constexpr int64_t Q4_PC_IMAGE_PAD_TOKEN = 248056;

static inline size_t pc_count_image_runs(const std::vector<int64_t>& ids, size_t upto) {
    size_t lim = std::min(upto, ids.size());
    size_t runs = 0;
    for (size_t i = 0; i < lim; ++i) {
        if (ids[i] == Q4_PC_IMAGE_PAD_TOKEN && (i == 0 || ids[i - 1] != Q4_PC_IMAGE_PAD_TOKEN)) {
            ++runs;
        }
    }
    return runs;
}

static inline bool pc_vis_hashes_match(
    const std::vector<int64_t>& ids,
    size_t upto,
    const std::vector<uint64_t>& cached_vh,
    const std::vector<uint64_t>* incoming_vh
) {
    size_t n = pc_count_image_runs(ids, upto);
    if (n == 0) return true;
    if (!incoming_vh || cached_vh.size() < n || incoming_vh->size() < n) return false;
    return std::memcmp(cached_vh.data(), incoming_vh->data(), n * sizeof(uint64_t)) == 0;
}

template<
    typename GdnConvT = float,
    int GDN_CONV_D    = 8192,
    int HC_D          = 8192,
    int NUM_QSA       = 10,
    int DF_WIN        = 2048,
    int DF_LAYERS     = 5
>
struct HybridPrefixCacheT {
    static constexpr size_t GDN_STATE_BYTES = 32ULL * 128 * 128 * sizeof(float);              // 2 MiB
    static constexpr size_t GDN_CONV_BYTES  = 3ULL * (size_t)GDN_CONV_D * sizeof(GdnConvT);   // 96 KiB (f32) / 48 KiB (bf16)
    static constexpr size_t PLE_CONV_BYTES  = 9ULL * (size_t)HC_D * sizeof(__nv_bfloat16);    // 144 KiB
    static constexpr size_t PLE_PREV_BYTES  = 2ULL * sizeof(int64_t);                         // 16 B
    static constexpr size_t IDX_TAIL_BYTES  = 3ULL * 128 * sizeof(__nv_bfloat16);             // 768 B
    static constexpr size_t DF_KV_BYTES     = (size_t)DF_WIN * 2 * 128 * sizeof(__nv_bfloat16); // 1 MiB

    struct Slot {
        int pos = 0; // token count captured (always > 0 and pos % 64 == 0 when valid)
        uint64_t stamp = 0;
        std::vector<int64_t> prefix_ids;
        std::vector<uint64_t> vis_hashes;
        uint8_t* h_blob = nullptr;
        size_t blob_bytes = 0;
        bool has_df = false;

        // Offsets inside h_blob
        size_t off_gdn_state = 0;
        size_t off_gdn_conv  = 0;
        size_t off_ple_conv  = 0;
        size_t off_ple_prev  = 0;
        size_t off_idx_tail  = 0;
        size_t off_df_k      = 0;
        size_t off_df_v      = 0;
    };

    // Invariant: every valid slot's prefix_ids is a prefix of the tokens
    // currently resident in KV. A miss/reset invalidates all slots, a hit
    // invalidates slots deeper than the restored pos, and only prefill
    // saves new slots -- so matching compares slot.prefix_ids to the new
    // ids alone, with no separate live-token tracking.
    std::vector<Slot> slots;
    uint64_t clock_tick = 0;
    bool enabled = false;

    static size_t align64(size_t n) { return (n + 63ULL) & ~63ULL; }

    void init(int num_slots, bool with_dflash) {
        destroy();
        if (num_slots <= 0) {
            enabled = false;
            return;
        }
        slots.resize(num_slots);
        for (int i = 0; i < num_slots; ++i) {
            Slot& s = slots[i];
            s.has_df = with_dflash;
            size_t cur = 0;
            s.off_gdn_state = cur; cur += align64(30ULL * GDN_STATE_BYTES);
            s.off_gdn_conv  = cur; cur += align64(30ULL * GDN_CONV_BYTES);
            s.off_ple_conv  = cur; cur += align64(PLE_CONV_BYTES);
            s.off_ple_prev  = cur; cur += align64(PLE_PREV_BYTES);
            s.off_idx_tail  = cur; cur += align64((size_t)NUM_QSA * IDX_TAIL_BYTES);
            if (with_dflash) {
                s.off_df_k = cur; cur += align64((size_t)DF_LAYERS * DF_KV_BYTES);
                s.off_df_v = cur; cur += align64((size_t)DF_LAYERS * DF_KV_BYTES);
            }
            s.blob_bytes = cur;
            cudaError_t rc = cudaHostAlloc(&s.h_blob, s.blob_bytes, cudaHostAllocDefault);
            if (rc != cudaSuccess) {
                cudaGetLastError();
                fprintf(stderr, "WARNING: HybridPrefixCache failed to allocate %.1f MiB pinned RAM for slot %d; truncating to %d slots.\n",
                        (double)s.blob_bytes / (1024.0 * 1024.0), i, i);
                slots.resize(i);
                break;
            }
        }
        enabled = !slots.empty();
        if (enabled) {
            double mb_each = (double)slots[0].blob_bytes / (1024.0 * 1024.0);
            fprintf(stderr, "HybridPrefixCache initialized: %zu slots x %.1f MiB = %.1f MiB pinned RAM\n",
                   slots.size(), mb_each, mb_each * (double)slots.size());
        }
    }

    void destroy() {
        for (auto& s : slots) {
            if (s.h_blob) {
                cudaError_t rc = cudaFreeHost(s.h_blob);
                if (rc != cudaSuccess && rc != cudaErrorCudartUnloading) cudaGetLastError();
                s.h_blob = nullptr;
            }
        }
        slots.clear();
        enabled = false;
    }

    ~HybridPrefixCacheT() { destroy(); }

    void invalidate_all() {
        for (auto& s : slots) {
            s.pos = 0;
            s.prefix_ids.clear();
        }
    }

    // Drop checkpoints deeper than the restored prefix (and anything that
    // diverged from it is already gone via invalidate_all on miss).
    void invalidate_after(int valid_len) {
        for (auto& s : slots) {
            if (s.pos > valid_len) {
                s.pos = 0;
                s.prefix_ids.clear();
            }
        }
    }

    // Find the deepest slot whose prefix_ids exactly match new_ids, with
    // pos < new_ids.size() so at least 1 token remains for prefill.
    int find_best_slot(const std::vector<int64_t>& new_ids, bool need_df = false, const std::vector<uint64_t>* incoming_vh = nullptr) const {
        if (!enabled || new_ids.size() <= 64) return -1;
        int best_idx = -1;
        int best_pos = 0;
        for (int i = 0; i < (int)slots.size(); ++i) {
            const Slot& s = slots[i];
            if (s.pos <= 0 || (size_t)s.pos >= new_ids.size()) continue;
            if (need_df && !s.has_df) continue;
            if ((int)s.prefix_ids.size() != s.pos) continue;
            if (std::memcmp(s.prefix_ids.data(), new_ids.data(), (size_t)s.pos * sizeof(int64_t)) == 0 &&
                pc_vis_hashes_match(new_ids, (size_t)s.pos, s.vis_hashes, incoming_vh)) {
                if (s.pos > best_pos) {
                    best_pos = s.pos;
                    best_idx = i;
                }
            }
        }
        return best_idx;
    }

    int choose_victim_slot(int pos) const {
        for (int i = 0; i < (int)slots.size(); ++i) {
            if (slots[i].pos == pos) return i;
        }
        for (int i = 0; i < (int)slots.size(); ++i) {
            if (slots[i].pos == 0) return i;
        }
        int victim = 0;
        uint64_t min_stamp = slots[0].stamp;
        for (int i = 1; i < (int)slots.size(); ++i) {
            if (slots[i].stamp < min_stamp) {
                min_stamp = slots[i].stamp;
                victim = i;
            }
        }
        return victim;
    }

    void save_checkpoint(
        int pos,
        const int64_t* tokens_ptr,
        float* const* d_gdn_state,
        GdnConvT* const* d_gdn_conv_state,
        const __nv_bfloat16* d_ple_conv_state,
        const int64_t* d_ple_prev,
        __nv_bfloat16* const* d_idx_tail,
        __nv_bfloat16* const* d_df_k_cache,
        __nv_bfloat16* const* d_df_v_cache,
        bool has_dflash,
        cudaStream_t stream,
        const std::vector<uint64_t>* vis_hashes_ptr = nullptr
    ) {
        if (!enabled || pos <= 0 || (pos & 63) != 0) return;
        int idx = choose_victim_slot(pos);
        Slot& s = slots[idx];
        s.pos = pos;
        s.stamp = ++clock_tick;
        s.has_df = has_dflash && (s.off_df_k > 0 || s.off_df_v > 0);
        s.prefix_ids.assign(tokens_ptr, tokens_ptr + pos);
        if (vis_hashes_ptr && !vis_hashes_ptr->empty()) {
            size_t n_runs = pc_count_image_runs(s.prefix_ids, (size_t)pos);
            size_t take = std::min(n_runs, vis_hashes_ptr->size());
            s.vis_hashes.assign(vis_hashes_ptr->begin(), vis_hashes_ptr->begin() + take);
        } else {
            s.vis_hashes.clear();
        }

        for (int i = 0; i < 30; ++i) {
            CUDA_CHECK(cudaMemcpyAsync(s.h_blob + s.off_gdn_state + (size_t)i * GDN_STATE_BYTES,
                            d_gdn_state[i], GDN_STATE_BYTES, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(s.h_blob + s.off_gdn_conv + (size_t)i * GDN_CONV_BYTES,
                            d_gdn_conv_state[i], GDN_CONV_BYTES, cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(s.h_blob + s.off_ple_conv, d_ple_conv_state, PLE_CONV_BYTES, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(s.h_blob + s.off_ple_prev, d_ple_prev, PLE_PREV_BYTES, cudaMemcpyDeviceToHost, stream));
        if (d_idx_tail) {
            for (int q = 0; q < NUM_QSA; ++q) {
                if (d_idx_tail[q]) {
                    CUDA_CHECK(cudaMemcpyAsync(s.h_blob + s.off_idx_tail + (size_t)q * IDX_TAIL_BYTES,
                                    d_idx_tail[q], IDX_TAIL_BYTES, cudaMemcpyDeviceToHost, stream));
                }
            }
        }
        if (has_dflash && s.has_df && d_df_k_cache && d_df_v_cache) {
            for (int l = 0; l < DF_LAYERS; ++l) {
                if (d_df_k_cache[l]) {
                    CUDA_CHECK(cudaMemcpyAsync(s.h_blob + s.off_df_k + (size_t)l * DF_KV_BYTES,
                                    d_df_k_cache[l], DF_KV_BYTES, cudaMemcpyDeviceToHost, stream));
                }
                if (d_df_v_cache[l]) {
                    CUDA_CHECK(cudaMemcpyAsync(s.h_blob + s.off_df_v + (size_t)l * DF_KV_BYTES,
                                    d_df_v_cache[l], DF_KV_BYTES, cudaMemcpyDeviceToHost, stream));
                }
            }
        }
    }

    int restore_checkpoint(
        int slot_idx,
        float* const* d_gdn_state,
        GdnConvT* const* d_gdn_conv_state,
        __nv_bfloat16* d_ple_conv_state,
        int64_t* d_ple_prev,
        __nv_bfloat16* const* d_idx_tail,
        __nv_bfloat16* const* d_df_k_cache,
        __nv_bfloat16* const* d_df_v_cache,
        bool has_dflash,
        cudaStream_t stream
    ) {
        Slot& s = slots[slot_idx];
        s.stamp = ++clock_tick;
        for (int i = 0; i < 30; ++i) {
            CUDA_CHECK(cudaMemcpyAsync(d_gdn_state[i], s.h_blob + s.off_gdn_state + (size_t)i * GDN_STATE_BYTES,
                            GDN_STATE_BYTES, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_gdn_conv_state[i], s.h_blob + s.off_gdn_conv + (size_t)i * GDN_CONV_BYTES,
                            GDN_CONV_BYTES, cudaMemcpyHostToDevice, stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(d_ple_conv_state, s.h_blob + s.off_ple_conv, PLE_CONV_BYTES, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_ple_prev, s.h_blob + s.off_ple_prev, PLE_PREV_BYTES, cudaMemcpyHostToDevice, stream));
        if (d_idx_tail) {
            for (int q = 0; q < NUM_QSA; ++q) {
                if (d_idx_tail[q]) {
                    CUDA_CHECK(cudaMemcpyAsync(d_idx_tail[q], s.h_blob + s.off_idx_tail + (size_t)q * IDX_TAIL_BYTES,
                                    IDX_TAIL_BYTES, cudaMemcpyHostToDevice, stream));
                }
            }
        }
        if (has_dflash && s.has_df && d_df_k_cache && d_df_v_cache) {
            for (int l = 0; l < DF_LAYERS; ++l) {
                if (d_df_k_cache[l]) {
                    CUDA_CHECK(cudaMemcpyAsync(d_df_k_cache[l], s.h_blob + s.off_df_k + (size_t)l * DF_KV_BYTES,
                                    DF_KV_BYTES, cudaMemcpyHostToDevice, stream));
                }
                if (d_df_v_cache[l]) {
                    CUDA_CHECK(cudaMemcpyAsync(d_df_v_cache[l], s.h_blob + s.off_df_v + (size_t)l * DF_KV_BYTES,
                                    DF_KV_BYTES, cudaMemcpyHostToDevice, stream));
                }
            }
        }
        return s.pos;
    }

    // Deepest slot whose captured prefix is exactly toks[0..pos-1] (used to
    // attach a checkpoint to the outgoing live context at swap-out time).
    int find_slot_for_tokens(const std::vector<int64_t>& toks) const {
        int best_idx = -1;
        size_t best_pos = 0;
        for (int i = 0; i < (int)slots.size(); ++i) {
            const Slot& s = slots[i];
            if (s.pos <= 0 || (size_t)s.pos > toks.size()) continue;
            if ((int)s.prefix_ids.size() != s.pos) continue;
            if (std::memcmp(s.prefix_ids.data(), toks.data(), (size_t)s.pos * sizeof(int64_t)) == 0) {
                if ((size_t)s.pos > best_pos) { best_pos = (size_t)s.pos; best_idx = i; }
            }
        }
        return best_idx;
    }

    // Deepest valid slot (the #22 invariant makes its prefix_ids a prefix
    // of the currently resident KV). Used by ContextPool swap-out, which
    // needs exactly that prefix + blob; -1 when no slot is valid.
    int find_deepest_valid_slot() const {
        int best_idx = -1;
        int best_pos = 0;
        for (int i = 0; i < (int)slots.size(); ++i) {
            const Slot& s = slots[i];
            if (s.pos <= 0 || (int)s.prefix_ids.size() != s.pos) continue;
            if (s.pos > best_pos) { best_pos = s.pos; best_idx = i; }
        }
        return best_idx;
    }

    // Restore recurrent/DF state from an owned copy of a slot blob (see
    // ContextPool below). Blob layout/offsets are those of slots[0] (all slots
    // share one layout from init()).
    void restore_from_blob(
        const uint8_t* blob,
        bool entry_has_df,
        float* const* d_gdn_state,
        float* const* d_gdn_conv_state,
        __nv_bfloat16* d_ple_conv_state,
        int64_t* d_ple_prev,
        __nv_bfloat16* const* d_idx_tail,
        __nv_bfloat16* const* d_df_k_cache,
        __nv_bfloat16* const* d_df_v_cache,
        bool has_dflash,
        cudaStream_t stream
    ) {
        if (slots.empty() || blob == nullptr) return;
        const Slot& s = slots[0];
        for (int i = 0; i < 30; ++i) {
            cudaMemcpyAsync(d_gdn_state[i], blob + s.off_gdn_state + (size_t)i * GDN_STATE_BYTES,
                            GDN_STATE_BYTES, cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_gdn_conv_state[i], blob + s.off_gdn_conv + (size_t)i * GDN_CONV_BYTES,
                            GDN_CONV_BYTES, cudaMemcpyHostToDevice, stream);
        }
        cudaMemcpyAsync(d_ple_conv_state, blob + s.off_ple_conv, PLE_CONV_BYTES, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_ple_prev, blob + s.off_ple_prev, PLE_PREV_BYTES, cudaMemcpyHostToDevice, stream);
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            cudaMemcpyAsync(d_idx_tail[q], blob + s.off_idx_tail + (size_t)q * IDX_TAIL_BYTES,
                            IDX_TAIL_BYTES, cudaMemcpyHostToDevice, stream);
        }
        if (has_dflash && entry_has_df && s.has_df) {
            for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                cudaMemcpyAsync(d_df_k_cache[l], blob + s.off_df_k + (size_t)l * DF_KV_BYTES,
                                DF_KV_BYTES, cudaMemcpyHostToDevice, stream);
                cudaMemcpyAsync(d_df_v_cache[l], blob + s.off_df_v + (size_t)l * DF_KV_BYTES,
                                DF_KV_BYTES, cudaMemcpyHostToDevice, stream);
            }
        }
    }
};

// ============================================================================
// ContextPool: host-RAM snapshots of whole contexts (multi-context KV swap)
//
// The prefix cache above can only resume when the *previous* request left the
// matching QSA KV in VRAM (single global live chain). An interleaved divergent
// request (title generation, a second session, ...) forces reset_state() and
// destroys that chain. The pool fixes this by snapshotting the outgoing
// context to host RAM before it is overwritten:
//
//   - kv[]   : QSA K/V data + scales + indexer groups for tokens
//              [0..resume_pos), per QSA layer, in device layout order.
//              (Pageable host memory: the OS may swap it out under pressure.)
//   - blob[] : owned copy of the aligned recurrent checkpoint slot blob
//              (GDN/conv/PLE/idx-tail/DF state at resume_pos).
//   - tokens : full token stream that was live at swap-out (for matching).
//
// resume_pos is always a HybridPrefixCache slot pos (pf_chunk-aligned), so a
// swap-in resumes through exactly the same chunk-aligned tail re-feed (and
// hence the same logits) as an in-VRAM prefix-cache hit.
// ============================================================================
struct ContextPool {
    struct Entry {
        std::vector<int64_t> tokens;   // full live token stream at swap-out
        std::vector<uint64_t> vis_hashes;
        int resume_pos = 0;            // aligned checkpoint pos (KV bytes cover [0..resume_pos))
        int live_len = 0;
        uint64_t stamp = 0;
        bool has_df = false;
        size_t blob_bytes = 0;
        std::vector<uint8_t> kv;       // QSA KV/scales/idx-groups snapshot, engine layout (RAM mode)
        std::vector<uint8_t> blob;     // recurrent checkpoint copy (slot layout, RAM mode)
        bool on_disk = false;          // true if backed by disk_path directory
        std::string disk_path;         // backing directory: ctxdir_<pid>_<stamp> (contains chunks.bin + meta.bin)
        size_t chunks_bytes = 0;       // exact committed byte length of chunks.bin
        size_t disk_bytes = 0;         // total committed on-disk bytes (chunks.bin + meta.bin)
    };

    static constexpr uint32_t DISK_MAGIC = 0x43545850u;   // "CTXP"
    static constexpr uint32_t DISK_VERSION = 3u;          // v3: append-only chunked segments + atomic meta.bin
    static constexpr size_t DISK_META_HEADER_BYTES = 60ULL; // 4+4+8+4+4+1+3+8+8+8+8
    static constexpr uint32_t SEG_MAGIC = 0x53454733u;    // "SEG3"
    static constexpr size_t SEG_HEADER_BYTES = 16ULL;

    std::vector<Entry> entries;
    int max_entries = 0;
    uint64_t clock_tick = 0;
    uint64_t swap_outs = 0;
    uint64_t swap_ins = 0;
    uint64_t swap_saved_tokens = 0;
    size_t budget_bytes = 0;              // host-RAM cap for RAM snapshots
    std::string disk_dir;                 // root dir for disk-backed chat dirs (empty = disabled)
    int max_disk_entries = 48;
    size_t max_disk_bytes = 64ULL << 30;  // total on-disk cap (64 GiB)
    uint64_t compat_hash = 0;             // model/config compatibility fingerprint
    bool persist_disk = true;             // keep ctxdir_* across crash/restart

    bool enabled() const { return max_entries > 0; }
    int ram_count() const {
        int c = 0;
        for (const auto& e : entries) if (!e.on_disk && e.resume_pos > 0) c++;
        return c;
    }
    int disk_count() const {
        int c = 0;
        for (const auto& e : entries) if (e.on_disk && e.resume_pos > 0) c++;
        return c;
    }
    size_t total_disk_bytes() const {
        size_t t = 0;
        for (const auto& e : entries) if (e.on_disk && e.resume_pos > 0) t += e.disk_bytes;
        return t;
    }

    ~ContextPool() {
        if (!persist_disk) {
            for (auto& e : entries) {
                if (!e.disk_path.empty()) remove_ctx_dir(e.disk_path);
            }
        }
    }

    static void trim_heap() {
#if defined(__linux__)
        (void)malloc_trim(0);
#endif
    }

    static uint64_t fnv1a_u64(uint64_t h, const void* data, size_t n) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < n; ++i) {
            h ^= (uint64_t)p[i];
            h *= 1099511628211ULL;
        }
        return h;
    }

    static uint64_t compute_compat_hash(
        const std::string& model_path,
        int kv_mode,
        int max_seq,
        int num_qsa,
        int pf_chunk,
        bool has_dflash,
        size_t blob_bytes
    ) {
        uint64_t h = 14695981039346656037ULL;
        const uint8_t ver = (uint8_t)DISK_VERSION;
        const uint8_t hdf = has_dflash ? 1 : 0;
        h = fnv1a_u64(h, &ver, sizeof(ver));
        h = fnv1a_u64(h, &kv_mode, sizeof(kv_mode));
        h = fnv1a_u64(h, &max_seq, sizeof(max_seq));
        h = fnv1a_u64(h, &num_qsa, sizeof(num_qsa));
        h = fnv1a_u64(h, &pf_chunk, sizeof(pf_chunk));
        h = fnv1a_u64(h, &hdf, sizeof(hdf));
        h = fnv1a_u64(h, &blob_bytes, sizeof(blob_bytes));
        size_t slash = model_path.find_last_of("/\\");
        const std::string base = (slash == std::string::npos) ? model_path : model_path.substr(slash + 1);
        h = fnv1a_u64(h, base.data(), base.size());
#if !defined(_WIN32)
        struct stat st{};
        if (stat(model_path.c_str(), &st) == 0) {
            int64_t fsz = (int64_t)st.st_size;
            int64_t fmt = (int64_t)st.st_mtime;
            h = fnv1a_u64(h, &fsz, sizeof(fsz));
            h = fnv1a_u64(h, &fmt, sizeof(fmt));
        }
#endif
        return h;
    }

    static size_t avail_ram_bytes() {
#if defined(__linux__)
        FILE* f = fopen("/proc/meminfo", "r");
        if (!f) return SIZE_MAX;
        char line[256];
        size_t avail = SIZE_MAX;
        while (fgets(line, sizeof(line), f)) {
            unsigned long long kb = 0;
            if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                avail = (size_t)kb * 1024ULL;
                break;
            }
        }
        fclose(f);
        return avail;
#else
        return SIZE_MAX;
#endif
    }

    static void remove_ctx_dir(const std::string& dir) {
#if !defined(_WIN32)
        if (dir.empty()) return;
        remove((dir + "/chunks.bin").c_str());
        remove((dir + "/chunks.bin.tmp").c_str());
        remove((dir + "/meta.bin").c_str());
        remove((dir + "/meta.bin.tmp").c_str());
        remove((dir + "/vis_hashes.bin").c_str());
        remove((dir + "/vis_hashes.bin.tmp").c_str());
        rmdir(dir.c_str());
#else
        (void)dir;
#endif
    }

    static std::string chunks_file(const std::string& dir) { return dir + "/chunks.bin"; }
    static std::string meta_file(const std::string& dir)   { return dir + "/meta.bin"; }
    static std::string vhash_file(const std::string& dir)  { return dir + "/vis_hashes.bin"; }
    static void write_vis_hashes_sidecar(const std::string& dir, const std::vector<uint64_t>& vh) {
        if (dir.empty()) return;
        if (vh.empty()) { remove(vhash_file(dir).c_str()); return; }
        std::string tmp = vhash_file(dir) + ".tmp";
        FILE* f = fopen(tmp.c_str(), "wb");
        if (!f) return;
        uint32_t cnt = (uint32_t)vh.size();
        bool ok = fwrite(&cnt, 4, 1, f) == 1 && fwrite(vh.data(), sizeof(uint64_t), cnt, f) == cnt;
        if (fclose(f) == 0 && ok) rename(tmp.c_str(), vhash_file(dir).c_str());
        else remove(tmp.c_str());
    }
    static void read_vis_hashes_sidecar(const std::string& dir, std::vector<uint64_t>& out) {
        out.clear();
        FILE* f = fopen(vhash_file(dir).c_str(), "rb");
        if (!f) return;
        uint32_t cnt = 0;
        if (fread(&cnt, 4, 1, f) == 1 && cnt > 0 && cnt <= 4096) {
            out.resize(cnt);
            if (fread(out.data(), sizeof(uint64_t), cnt, f) != cnt) out.clear();
        }
        fclose(f);
    }

    static bool write_seg_header(FILE* f, uint32_t start_pos, uint32_t n_tok) {
        uint32_t magic = SEG_MAGIC;
        uint32_t rsv = 0;
        return fwrite(&magic, 4, 1, f) == 1 &&
               fwrite(&start_pos, 4, 1, f) == 1 &&
               fwrite(&n_tok, 4, 1, f) == 1 &&
               fwrite(&rsv, 4, 1, f) == 1;
    }

    static bool read_seg_header(FILE* f, uint32_t& start_pos, uint32_t& n_tok) {
        uint32_t magic = 0, rsv = 0;
        return fread(&magic, 4, 1, f) == 1 && magic == SEG_MAGIC &&
               fread(&start_pos, 4, 1, f) == 1 &&
               fread(&n_tok, 4, 1, f) == 1 &&
               fread(&rsv, 4, 1, f) == 1 &&
               n_tok > 0 && ((n_tok & 63u) == 0u) && ((start_pos & 63u) == 0u);
    }

    static bool write_meta_header(FILE* f, uint64_t compat_hash, int resume_pos, int live_len, bool has_df,
                                  size_t blob_bytes, size_t chunks_bytes, size_t token_count, uint64_t stamp) {
        uint32_t magic = DISK_MAGIC;
        uint32_t version = DISK_VERSION;
        uint8_t hdf = has_df ? 1 : 0;
        uint8_t pad[3] = {0, 0, 0};
        return fwrite(&magic, 4, 1, f) == 1 &&
               fwrite(&version, 4, 1, f) == 1 &&
               fwrite(&compat_hash, 8, 1, f) == 1 &&
               fwrite(&resume_pos, 4, 1, f) == 1 &&
               fwrite(&live_len, 4, 1, f) == 1 &&
               fwrite(&hdf, 1, 1, f) == 1 &&
               fwrite(pad, 3, 1, f) == 1 &&
               fwrite(&blob_bytes, 8, 1, f) == 1 &&
               fwrite(&chunks_bytes, 8, 1, f) == 1 &&
               fwrite(&token_count, 8, 1, f) == 1 &&
               fwrite(&stamp, 8, 1, f) == 1;
    }

    static bool read_meta_header(FILE* f, uint64_t& compat_hash, int& resume_pos, int& live_len, bool& has_df,
                                 size_t& blob_bytes, size_t& chunks_bytes, size_t& token_count, uint64_t& stamp) {
        uint32_t magic = 0, version = 0;
        uint8_t hdf = 0, pad[3] = {0, 0, 0};
        bool ok = true;
        ok = ok && fread(&magic, 4, 1, f) == 1 && magic == DISK_MAGIC;
        ok = ok && fread(&version, 4, 1, f) == 1 && version == DISK_VERSION;
        ok = ok && fread(&compat_hash, 8, 1, f) == 1;
        ok = ok && fread(&resume_pos, 4, 1, f) == 1 && resume_pos > 0;
        ok = ok && fread(&live_len, 4, 1, f) == 1;
        ok = ok && fread(&hdf, 1, 1, f) == 1;
        ok = ok && fread(pad, 3, 1, f) == 1;
        ok = ok && fread(&blob_bytes, 8, 1, f) == 1;
        ok = ok && fread(&chunks_bytes, 8, 1, f) == 1;
        ok = ok && fread(&token_count, 8, 1, f) == 1;
        ok = ok && fread(&stamp, 8, 1, f) == 1;
        has_df = (hdf != 0);
        return ok && token_count >= (size_t)resume_pos && ((resume_pos & 63) == 0);
    }

    static bool fwrite_chunked(FILE* f, const uint8_t* ptr, size_t nbytes, size_t chunk = (64ULL << 20)) {
        size_t off = 0;
        while (off < nbytes) {
            size_t n = std::min(chunk, nbytes - off);
            if (fwrite(ptr + off, 1, n, f) != n) return false;
            off += n;
        }
        return true;
    }

    static bool write_meta_atomic(const std::string& dir, uint64_t compat_hash, int resume_pos, int live_len,
                                  bool has_df, const std::vector<int64_t>& tokens,
                                  const uint8_t* blob_ptr, size_t blob_bytes,
                                  size_t chunks_bytes, uint64_t stamp) {
#if defined(_WIN32)
        (void)dir; (void)compat_hash; (void)resume_pos; (void)live_len; (void)has_df;
        (void)tokens; (void)blob_ptr; (void)blob_bytes; (void)chunks_bytes; (void)stamp;
        return false;
#else
        std::string tmp_path = meta_file(dir) + ".tmp";
        std::string fin_path = meta_file(dir);
        FILE* f = fopen(tmp_path.c_str(), "wb");
        if (!f) return false;
        bool ok = write_meta_header(f, compat_hash, resume_pos, live_len, has_df,
                                    blob_bytes, chunks_bytes, tokens.size(), stamp);
        if (ok && !tokens.empty())
            ok = fwrite(tokens.data(), sizeof(int64_t), tokens.size(), f) == tokens.size();
        if (ok && blob_bytes > 0)
            ok = fwrite_chunked(f, blob_ptr, blob_bytes);
        if (ok) ok = (fflush(f) == 0);
        if (ok) {
            int fd = fileno(f);
            if (fd >= 0) {
                (void)fdatasync(fd);
                (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            }
        }
        if (fclose(f) != 0) ok = false;
        if (ok && rename(tmp_path.c_str(), fin_path.c_str()) != 0) ok = false;
        if (!ok) remove(tmp_path.c_str());
        return ok;
#endif
    }

    std::string make_ctx_dir_path(uint64_t stamp) const {
#if defined(_WIN32)
        (void)stamp;
        return std::string();
#else
        char path[512];
        snprintf(path, sizeof(path), "%s/ctxdir_%08x_%016llx",
                 disk_dir.c_str(), (unsigned)getpid(), (unsigned long long)stamp);
        return std::string(path);
#endif
    }

    std::string make_unique_ctx_dir(uint64_t& stamp) {
#if defined(_WIN32)
        (void)stamp;
        return std::string();
#else
        std::string path = make_ctx_dir_path(stamp);
        struct stat st{};
        while (stat(path.c_str(), &st) == 0) {
            stamp = ++clock_tick;
            path = make_ctx_dir_path(stamp);
        }
        return path;
#endif
    }

    static void clear_entry(Entry& e) {
        if (!e.disk_path.empty()) remove_ctx_dir(e.disk_path);
        e = Entry{};
    }

    void clear_disk_dir() {
#if !defined(_WIN32)
        if (disk_dir.empty()) return;
        mkdir(disk_dir.c_str(), 0755);
        DIR* d = opendir(disk_dir.c_str());
        if (!d) return;
        struct dirent* ent;
        while ((ent = readdir(d)) != nullptr) {
            std::string name(ent->d_name);
            if (name == "." || name == "..") continue;
            if (name.compare(0, 7, "ctxdir_") == 0) {
                remove_ctx_dir(disk_dir + "/" + name);
            } else if (name.compare(0, 4, "ctx_") == 0) {
                remove((disk_dir + "/" + name).c_str());
            }
        }
        closedir(d);
#endif
    }

    void load_disk_index(int max_seq, size_t expected_blob_bytes, const std::function<size_t(int)>& kv_bytes_fn) {
#if defined(_WIN32)
        (void)max_seq; (void)expected_blob_bytes; (void)kv_bytes_fn;
        return;
#else
        if (disk_dir.empty()) return;
        mkdir(disk_dir.c_str(), 0755);
        DIR* d = opendir(disk_dir.c_str());
        if (!d) return;
        std::vector<std::string> dirs;
        int removed = 0;
        struct dirent* ent;
        while ((ent = readdir(d)) != nullptr) {
            std::string name(ent->d_name);
            if (name == "." || name == "..") continue;
            // Clean up legacy flat v1/v2 ctx_*.bin / ctx_*.tmp files
            if (name.size() > 8 && name.compare(0, 4, "ctx_") == 0 &&
                (name.compare(name.size() - 4, 4, ".bin") == 0 ||
                 name.compare(name.size() - 4, 4, ".tmp") == 0)) {
                remove((disk_dir + "/" + name).c_str());
                removed++;
                continue;
            }
            if (name.size() > 8 && name.compare(0, 7, "ctxdir_") == 0) {
                dirs.push_back(disk_dir + "/" + name);
            }
        }
        closedir(d);

        uint64_t max_stamp = 0;
        for (const auto& dir : dirs) {
            // Remove any leftover .tmp files from crash mid-write
            remove((meta_file(dir) + ".tmp").c_str());
            remove((chunks_file(dir) + ".tmp").c_str());

            std::string mp = meta_file(dir);
            std::string cp = chunks_file(dir);
            struct stat mst{}, cst{};
            if (stat(mp.c_str(), &mst) != 0 || mst.st_size < (off_t)DISK_META_HEADER_BYTES ||
                stat(cp.c_str(), &cst) != 0) {
                remove_ctx_dir(dir);
                removed++;
                continue;
            }
            FILE* f = fopen(mp.c_str(), "rb");
            if (!f) {
                remove_ctx_dir(dir);
                removed++;
                continue;
            }
            uint64_t hdr_compat = 0, hdr_stamp = 0;
            int resume_pos = 0, live_len = 0;
            bool has_df = false;
            size_t blob_bytes = 0, chunks_bytes = 0, token_count = 0;
            bool ok = read_meta_header(f, hdr_compat, resume_pos, live_len, has_df,
                                       blob_bytes, chunks_bytes, token_count, hdr_stamp);
            if (ok) {
                const size_t min_chunks = SEG_HEADER_BYTES + kv_bytes_fn(resume_pos);
                const size_t expected_msz = DISK_META_HEADER_BYTES + token_count * sizeof(int64_t) + blob_bytes;
                ok = (hdr_compat == compat_hash) &&
                     (resume_pos > 0) && ((resume_pos & 63) == 0) && (resume_pos < max_seq) &&
                     (blob_bytes == expected_blob_bytes) &&
                     (token_count <= (size_t)max_seq + 64ULL) &&
                     ((size_t)mst.st_size == expected_msz) &&
                     (chunks_bytes >= min_chunks) &&
                     ((size_t)cst.st_size >= chunks_bytes);
            }
            std::vector<int64_t> toks;
            if (ok && token_count > 0) {
                toks.resize(token_count);
                ok = (fread(toks.data(), sizeof(int64_t), token_count, f) == token_count);
            }
            int fd = fileno(f);
            if (fd >= 0) (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            fclose(f);
            if (!ok) {
                remove_ctx_dir(dir);
                removed++;
                continue;
            }
            // Roll back any uncommitted trailing bytes from a crash mid-append
            if ((size_t)cst.st_size > chunks_bytes) {
                (void)truncate(cp.c_str(), (off_t)chunks_bytes);
            }
            Entry e;
            e.tokens = std::move(toks);
            e.resume_pos = resume_pos;
            e.live_len = live_len;
            e.has_df = has_df;
            e.blob_bytes = blob_bytes;
            e.stamp = (hdr_stamp > 0) ? hdr_stamp : (uint64_t)mst.st_mtime;
            e.on_disk = true;
            e.disk_path = dir;
            e.chunks_bytes = chunks_bytes;
            e.disk_bytes = chunks_bytes + (size_t)mst.st_size;
            read_vis_hashes_sidecar(dir, e.vis_hashes);
            if (e.stamp > max_stamp) max_stamp = e.stamp;
            entries.push_back(std::move(e));
        }
        if (max_stamp > clock_tick) clock_tick = max_stamp;
        cleanup_disk();
        trim_heap();
        fprintf(stderr, "[kv-swap] ContextPool v3: restored %d disk chat(s) (%.1f MiB), removed %d stale/tmp, cap=%d / %.1f GiB\n",
                disk_count(), (double)total_disk_bytes() / (1024.0 * 1024.0), removed,
                max_disk_entries, (double)max_disk_bytes / (1024.0 * 1024.0 * 1024.0));
        fflush(stderr);
#endif
    }

    size_t total_snapshot_bytes() const {
        size_t t = 0;
        for (const auto& e : entries)
            t += e.kv.capacity() + e.blob.capacity() + e.tokens.capacity() * sizeof(int64_t);
        return t;
    }

    // Save a RAM-resident entry into a single-segment v3 directory on disk.
    // Note: RAM entry stores layer-major kv[], so write_ram_kv_segment converts
    // cleanly if a caller passes a layout callback; default writes flat blob.
    bool save_to_disk(Entry& e, int num_qsa, const std::function<size_t(int)>& layer_bytes_fn) {
#if defined(_WIN32)
        (void)e; (void)num_qsa; (void)layer_bytes_fn;
        return false;
#else
        if (disk_dir.empty() || e.resume_pos <= 0) return false;
        if (e.on_disk && !e.disk_path.empty()) {
            std::vector<uint8_t>().swap(e.kv);
            std::vector<uint8_t>().swap(e.blob);
            return true;
        }
        mkdir(disk_dir.c_str(), 0755);
        uint64_t stamp = (e.stamp > 0) ? e.stamp : ++clock_tick;
        std::string dir = make_unique_ctx_dir(stamp);
        if (mkdir(dir.c_str(), 0755) != 0) return false;

        FILE* cf = fopen(chunks_file(dir).c_str(), "wb");
        if (!cf) { remove_ctx_dir(dir); return false; }
        const size_t per_layer = layer_bytes_fn(e.resume_pos);
        bool ok = write_seg_header(cf, 0u, (uint32_t)e.resume_pos);
        if (ok && e.kv.size() == per_layer * (size_t)num_qsa && !e.kv.empty()) {
            ok = fwrite_chunked(cf, e.kv.data(), e.kv.size());
        } else {
            ok = false;
        }
        if (ok) ok = (fflush(cf) == 0);
        if (ok) {
            int fd = fileno(cf);
            if (fd >= 0) {
                (void)fdatasync(fd);
                (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            }
        }
        if (fclose(cf) != 0) ok = false;
        const size_t chunks_bytes = SEG_HEADER_BYTES + e.kv.size();
        if (ok) {
            ok = write_meta_atomic(dir, compat_hash, e.resume_pos, e.live_len, e.has_df,
                                   e.tokens, e.blob.data(), e.blob.size(), chunks_bytes, stamp);
        }
        if (!ok) {
            remove_ctx_dir(dir);
            return false;
        }
        e.stamp = stamp;
        e.disk_path = dir;
        e.chunks_bytes = chunks_bytes;
        e.disk_bytes = chunks_bytes + DISK_META_HEADER_BYTES + e.tokens.size() * sizeof(int64_t) + e.blob.size();
        e.on_disk = true;
        std::vector<uint8_t>().swap(e.kv);
        std::vector<uint8_t>().swap(e.blob);
        trim_heap();
        return true;
#endif
    }

    bool spill_lru_to_disk(int num_qsa, const std::function<size_t(int)>& layer_bytes_fn, int exclude_idx = -1) {
        if (disk_dir.empty()) return false;
        int victim = -1;
        uint64_t min_stamp = UINT64_MAX;
        for (int i = 0; i < (int)entries.size(); ++i) {
            if (i == exclude_idx) continue;
            if (entries[i].resume_pos <= 0 || entries[i].on_disk) continue;
            if (entries[i].stamp < min_stamp) { min_stamp = entries[i].stamp; victim = i; }
        }
        if (victim < 0) return false;
        if (!save_to_disk(entries[victim], num_qsa, layer_bytes_fn)) return false;
        cleanup_disk();
        return true;
    }

    void spill_all_ram_to_disk(int num_qsa, const std::function<size_t(int)>& layer_bytes_fn, int exclude_idx = -1) {
        if (disk_dir.empty()) return;
        while (ram_count() > 0) {
            if (!spill_lru_to_disk(num_qsa, layer_bytes_fn, exclude_idx)) break;
        }
        trim_heap();
    }

    // Weighted-LRU retention score: bigger contexts cost more to re-prefill, so they
    // survive longer (~pos^0.6), but age grows in the denominator so stale big chats
    // still evict cleanly and never pin cache forever.
    double eviction_score(const Entry& e) const {
        const double pos = (double)std::max(e.resume_pos, 1024);
        const double age = (clock_tick > e.stamp) ? (double)(clock_tick - e.stamp) : 0.0;
        return std::pow(pos, 0.6) / (age + 4.0);
    }

    void cleanup_disk() {
        while (disk_count() > max_disk_entries ||
               (max_disk_bytes > 0 && disk_count() > 1 && total_disk_bytes() > max_disk_bytes)) {
            int victim = -1;
            double min_score = 1e300;
            for (int i = 0; i < (int)entries.size(); ++i) {
                if (!entries[i].on_disk || entries[i].resume_pos <= 0) continue;
                double sc = eviction_score(entries[i]);
                if (sc < min_score) { min_score = sc; victim = i; }
            }
            if (victim < 0) break;
            clear_entry(entries[victim]);
        }
    }

    void enforce_budget(int num_qsa, const std::function<size_t(int)>& layer_bytes_fn, int keep_idx = -1) {
        if (budget_bytes == 0) return;
        while (total_snapshot_bytes() > budget_bytes) {
            if (!disk_dir.empty() && spill_lru_to_disk(num_qsa, layer_bytes_fn, keep_idx)) continue;
            if (keep_idx >= 0 && !disk_dir.empty() && spill_lru_to_disk(num_qsa, layer_bytes_fn, -1)) continue;
            int victim = -1;
            double min_score = 1e300;
            for (int i = 0; i < (int)entries.size(); ++i) {
                if (i == keep_idx || entries[i].resume_pos <= 0) continue;
                double sc = eviction_score(entries[i]);
                if (sc < min_score) { min_score = sc; victim = i; }
            }
            if (victim < 0 && keep_idx >= 0 && entries[keep_idx].resume_pos > 0) victim = keep_idx;
            if (victim < 0) break;
            clear_entry(entries[victim]);
        }
    }

    static size_t lcp_len(const std::vector<int64_t>& a, const std::vector<int64_t>& b) {
        size_t lim = std::min(a.size(), b.size());
        size_t l = 0;
        while (l < lim && a[l] == b[l]) ++l;
        return l;
    }

    int find_best(const std::vector<int64_t>& ids, const std::vector<uint64_t>* incoming_vh = nullptr) {
        int best_idx = -1;
        int best_resume = 0;
        uint64_t best_stamp = 0;
        for (int i = 0; i < (int)entries.size(); ++i) {
            const Entry& e = entries[i];
            if (e.resume_pos <= 0 || (size_t)e.resume_pos >= ids.size()) continue;
            if (lcp_len(e.tokens, ids) < (size_t)e.resume_pos) continue;
            if (!pc_vis_hashes_match(ids, (size_t)e.resume_pos, e.vis_hashes, incoming_vh)) continue;
            if (e.resume_pos > best_resume ||
                (e.resume_pos == best_resume && e.stamp > best_stamp)) {
                best_resume = e.resume_pos;
                best_stamp = e.stamp;
                best_idx = i;
            }
        }
        if (best_idx >= 0) entries[best_idx].stamp = ++clock_tick;
        return best_idx;
    }

    int find_longest_prefix(const std::vector<int64_t>& toks) const {
        int best_idx = -1;
        int best_resume = 0;
        uint64_t best_stamp = 0;
        for (int i = 0; i < (int)entries.size(); ++i) {
            const Entry& e = entries[i];
            if (e.resume_pos <= 0 || (size_t)e.resume_pos > toks.size()) continue;
            if (lcp_len(e.tokens, toks) < (size_t)e.resume_pos) continue;
            if (e.resume_pos > best_resume ||
                (e.resume_pos == best_resume && e.stamp > best_stamp)) {
                best_resume = e.resume_pos;
                best_stamp = e.stamp;
                best_idx = i;
            }
        }
        return best_idx;
    }

    int find_empty_slot() const {
        for (int i = 0; i < (int)entries.size(); ++i) {
            if (entries[i].resume_pos <= 0 && !entries[i].on_disk) return i;
        }
        return -1;
    }

    Entry& obtain(const std::vector<int64_t>& toks, int num_qsa,
                  const std::function<size_t(int)>& layer_bytes_fn, bool for_disk = false) {
        for (auto& e : entries) {
            if (e.resume_pos > 0 && e.tokens == toks) {
                clear_entry(e);
                e.stamp = ++clock_tick;
                return e;
            }
        }
        if (!for_disk) {
            while (ram_count() >= max_entries) {
                if (!spill_lru_to_disk(num_qsa, layer_bytes_fn)) break;
            }
        }
        if (for_disk || ram_count() < max_entries) {
            int empty = find_empty_slot();
            if (empty >= 0) {
                clear_entry(entries[empty]);
                entries[empty].stamp = ++clock_tick;
                return entries[empty];
            }
            int cap = max_entries + (disk_dir.empty() ? 0 : max_disk_entries);
            if ((int)entries.size() < cap) {
                entries.emplace_back();
                Entry& e = entries.back();
                e.stamp = ++clock_tick;
                return e;
            }
            int oldest = -1;
            uint64_t min_stamp = UINT64_MAX;
            for (int i = 0; i < (int)entries.size(); ++i) {
                if (!entries[i].on_disk || entries[i].resume_pos <= 0) continue;
                if (entries[i].stamp < min_stamp) { min_stamp = entries[i].stamp; oldest = i; }
            }
            if (oldest >= 0) {
                clear_entry(entries[oldest]);
                entries[oldest].stamp = ++clock_tick;
                return entries[oldest];
            }
        }
        int victim = 0;
        uint64_t ms = entries[0].stamp;
        for (int i = 1; i < (int)entries.size(); ++i) {
            if (entries[i].stamp < ms) { ms = entries[i].stamp; victim = i; }
        }
        clear_entry(entries[victim]);
        entries[victim].stamp = ++clock_tick;
        return entries[victim];
    }
};

using HybridPrefixCache = HybridPrefixCacheT<float, 8192, 8192, 10, 2048, 5>;

} // namespace q4iq
