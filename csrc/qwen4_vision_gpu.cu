// Persistent CUDA/cuBLAS vision encoder for Qwen4-35B-A3B mmproj-BF16.gguf.
// Keeps BF16 ViT + merger weights permanently resident on GPU (~861 MiB).
//
// Usage:
//   One-shot: qwen4_vision_gpu <mmproj.gguf> <rgb_f32_chw.bin> <H> <W> <out_bf16.bin>
//   Daemon:   qwen4_vision_gpu <mmproj.gguf> --serve-stdin
//     Prints "READY\n" on stdout when weights are loaded on GPU.
//     Loop: reads uint32 H, uint32 W, float32[3*H*W] from stdin;
//           writes uint32 n_tok, bf16[n_tok*proj_dim] to stdout (flushed).
//     Exits cleanly on stdin EOF or H==0.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#define CUDA_CHECK(expr)                                                                 \
    do {                                                                                 \
        cudaError_t _e = (expr);                                                         \
        if (_e != cudaSuccess) {                                                         \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,           \
                         cudaGetErrorString(_e));                                        \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

#define CUBLAS_CHECK(expr)                                                               \
    do {                                                                                 \
        cublasStatus_t _s = (expr);                                                      \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                               \
            std::fprintf(stderr, "cuBLAS error %s:%d: status=%d\n", __FILE__, __LINE__,  \
                         (int)_s);                                                       \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

namespace {

struct TensorView {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = 0; // 0=F32, 30=BF16
    uint64_t offset = 0;
    const uint8_t* ptr = nullptr;
    size_t numel = 0;
};

inline uint16_t f32_to_bf16_host(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

inline float bf16_to_f32_host(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

struct GGUFReader {
    int fd = -1;
    uint8_t* base = nullptr;
    size_t file_size = 0;
    uint64_t data_offset = 0;
    std::unordered_map<std::string, TensorView> tensors;

    int image_size = 768;
    int patch_size = 16;
    int n_embd = 1152;
    int n_ff = 4304;
    int n_layer = 27;
    int n_head = 16;
    int merge_size = 2;
    int proj_dim = 2048;
    float eps = 1e-6f;

    static uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

    static std::string read_str(const uint8_t*& p, const uint8_t* end) {
        if (p + 8 > end) { std::fprintf(stderr, "ERROR: truncated GGUF string len\n"); std::exit(1); }
        uint64_t n;
        std::memcpy(&n, p, 8);
        p += 8;
        if (p + n > end) { std::fprintf(stderr, "ERROR: truncated GGUF string\n"); std::exit(1); }
        std::string s(reinterpret_cast<const char*>(p), n);
        p += n;
        return s;
    }

    template <typename T>
    static T read_pod(const uint8_t*& p, const uint8_t* end) {
        if (p + sizeof(T) > end) { std::fprintf(stderr, "ERROR: truncated GGUF pod\n"); std::exit(1); }
        T v;
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }

    void skip_val(const uint8_t*& p, const uint8_t* end, uint32_t t, const std::string& key) {
        switch (t) {
            case 0: case 1: case 7: p += 1; break;
            case 2: case 3: p += 2; break;
            case 4: {
                uint32_t v = read_pod<uint32_t>(p, end);
                if (key == "clip.vision.image_size") image_size = (int)v;
                else if (key == "clip.vision.patch_size") patch_size = (int)v;
                else if (key == "clip.vision.embedding_length") n_embd = (int)v;
                else if (key == "clip.vision.feed_forward_length") n_ff = (int)v;
                else if (key == "clip.vision.block_count") n_layer = (int)v;
                else if (key == "clip.vision.attention.head_count") n_head = (int)v;
                else if (key == "clip.vision.spatial_merge_size") merge_size = (int)v;
                else if (key == "clip.vision.projection_dim") proj_dim = (int)v;
                break;
            }
            case 5: {
                int32_t v = read_pod<int32_t>(p, end);
                if (key == "clip.vision.image_size") image_size = v;
                else if (key == "clip.vision.patch_size") patch_size = v;
                else if (key == "clip.vision.embedding_length") n_embd = v;
                else if (key == "clip.vision.feed_forward_length") n_ff = v;
                else if (key == "clip.vision.block_count") n_layer = v;
                else if (key == "clip.vision.attention.head_count") n_head = v;
                else if (key == "clip.vision.spatial_merge_size") merge_size = v;
                else if (key == "clip.vision.projection_dim") proj_dim = v;
                break;
            }
            case 6: {
                float v = read_pod<float>(p, end);
                if (key == "clip.vision.attention.layer_norm_epsilon") eps = v;
                break;
            }
            case 8: (void)read_str(p, end); break;
            case 9: {
                uint32_t et = read_pod<uint32_t>(p, end);
                uint64_t cnt = read_pod<uint64_t>(p, end);
                for (uint64_t i = 0; i < cnt; ++i) skip_val(p, end, et, "");
                break;
            }
            case 10: case 11: case 12: p += 8; break;
            default:
                std::fprintf(stderr, "ERROR: unknown GGUF kv type %u for %s\n", t, key.c_str());
                std::exit(1);
        }
    }

    explicit GGUFReader(const char* path) {
        fd = ::open(path, O_RDONLY);
        if (fd < 0) { std::perror("open mmproj"); std::exit(1); }
        struct stat st{};
        if (::fstat(fd, &st) != 0) { std::perror("fstat mmproj"); std::exit(1); }
        file_size = (size_t)st.st_size;
        void* m = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (m == MAP_FAILED) { std::perror("mmap mmproj"); std::exit(1); }
        base = static_cast<uint8_t*>(m);
        ::madvise(base, file_size, MADV_SEQUENTIAL);

        const uint8_t* p = base;
        const uint8_t* end = base + file_size;
        if (std::memcmp(p, "GGUF", 4) != 0) { std::fprintf(stderr, "ERROR: invalid GGUF magic\n"); std::exit(1); }
        p += 4;
        uint32_t ver = read_pod<uint32_t>(p, end);
        if (ver < 2 || ver > 3) { std::fprintf(stderr, "ERROR: unsupported GGUF ver %u\n", ver); std::exit(1); }
        uint64_t nt = read_pod<uint64_t>(p, end);
        uint64_t nkv = read_pod<uint64_t>(p, end);

        uint64_t alignment = 32;
        for (uint64_t i = 0; i < nkv; ++i) {
            std::string k = read_str(p, end);
            uint32_t t = read_pod<uint32_t>(p, end);
            if (k == "general.alignment" && t == 4) {
                alignment = read_pod<uint32_t>(p, end);
            } else {
                skip_val(p, end, t, k);
            }
        }
        std::vector<TensorView> list;
        list.reserve((size_t)nt);
        for (uint64_t i = 0; i < nt; ++i) {
            TensorView tv;
            tv.name = read_str(p, end);
            uint32_t nd = read_pod<uint32_t>(p, end);
            tv.dims.resize(nd);
            tv.numel = 1;
            for (uint32_t d = 0; d < nd; ++d) {
                tv.dims[d] = read_pod<uint64_t>(p, end);
                tv.numel *= (size_t)tv.dims[d];
            }
            tv.type = read_pod<uint32_t>(p, end);
            tv.offset = read_pod<uint64_t>(p, end);
            list.push_back(std::move(tv));
        }
        data_offset = align_up((uint64_t)(p - base), alignment);
        for (auto& tv : list) {
            tv.ptr = base + data_offset + tv.offset;
            tensors.emplace(tv.name, std::move(tv));
        }
    }

    const TensorView& get(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            std::fprintf(stderr, "ERROR: missing tensor %s in mmproj\n", name.c_str());
            std::exit(1);
        }
        return it->second;
    }

    ~GGUFReader() {
        if (base) ::munmap(base, file_size);
        if (fd >= 0) ::close(fd);
    }
};

// ---------------- CUDA kernels ----------------

__global__ void k_add_bias_bf16(__nv_bfloat16* out, const float* bias, int M, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * N;
    if (idx < total) {
        int col = idx % N;
        out[idx] = __float2bfloat16(__bfloat162float(out[idx]) + bias[col]);
    }
}

__global__ void k_add_residual_bf16(__nv_bfloat16* x, const __nv_bfloat16* y, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        x[idx] = __float2bfloat16(__bfloat162float(x[idx]) + __bfloat162float(y[idx]));
    }
}

__global__ void k_add_pos_emb_bf16(
    __nv_bfloat16* x, const float* pos_emb,
    const int* pos_y, const int* pos_x,
    int n_pos, int D, int orig, int ph, int pw
) {
    int i = blockIdx.x;
    if (i >= n_pos) return;
    float gy = (ph > 1) ? ((float)pos_y[i] * (orig - 1) / (float)(ph - 1)) : 0.0f;
    float gx = (pw > 1) ? ((float)pos_x[i] * (orig - 1) / (float)(pw - 1)) : 0.0f;
    int y0 = (int)floorf(gy), y1 = min(y0 + 1, orig - 1);
    int x0 = (int)floorf(gx), x1 = min(x0 + 1, orig - 1);
    float wy = gy - y0, wx = gx - x0;
    float w00 = (1.0f - wy) * (1.0f - wx);
    float w01 = (1.0f - wy) * wx;
    float w10 = wy * (1.0f - wx);
    float w11 = wy * wx;
    const float* r00 = pos_emb + (size_t)(y0 * orig + x0) * D;
    const float* r01 = pos_emb + (size_t)(y0 * orig + x1) * D;
    const float* r10 = pos_emb + (size_t)(y1 * orig + x0) * D;
    const float* r11 = pos_emb + (size_t)(y1 * orig + x1) * D;
    __nv_bfloat16* dst = x + (size_t)i * D;
    for (int j = threadIdx.x; j < D; j += blockDim.x) {
        float v = __bfloat162float(dst[j])
                + w00 * r00[j] + w01 * r01[j] + w10 * r10[j] + w11 * r11[j];
        dst[j] = __float2bfloat16(v);
    }
}

__global__ void k_layernorm_bf16(
    const __nv_bfloat16* x, const float* w, const float* b,
    __nv_bfloat16* out, int N, int D, float eps
) {
    int row = blockIdx.x;
    if (row >= N) return;
    const __nv_bfloat16* xi = x + (size_t)row * D;
    __nv_bfloat16* oi = out + (size_t)row * D;

    __shared__ double smem[256];
    int tid = threadIdx.x;
    double sum = 0.0;
    for (int j = tid; j < D; j += blockDim.x) {
        sum += (double)__bfloat162float(xi[j]);
    }
    smem[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float mean = (float)(smem[0] / (double)D);

    double var = 0.0;
    for (int j = tid; j < D; j += blockDim.x) {
        float d = __bfloat162float(xi[j]) - mean;
        var += (double)d * (double)d;
    }
    smem[tid] = var;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float inv = rsqrtf((float)(smem[0] / (double)D) + eps);

    for (int j = tid; j < D; j += blockDim.x) {
        float v = (__bfloat162float(xi[j]) - mean) * inv * w[j] + b[j];
        oi[j] = __float2bfloat16(v);
    }
}

__global__ void k_gelu_tanh_bf16(__nv_bfloat16* x, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = __bfloat162float(x[idx]);
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        constexpr float kCoeff = 0.044715f;
        float inner = kSqrt2OverPi * (v + kCoeff * v * v * v);
        x[idx] = __float2bfloat16(0.5f * v * (1.0f + tanhf(inner)));
    }
}

__global__ void k_vision_rope_bf16(
    __nv_bfloat16* qkv, int stride, int n_pos, int n_head, int d_head,
    const int* pos_y, const int* pos_x, const float* inv_freq, int q_or_k_offset
) {
    int p = blockIdx.x;
    int h = blockIdx.y;
    int k = threadIdx.x;
    int sec = d_head / 4;
    int half = d_head / 2;
    if (p >= n_pos || h >= n_head || k >= sec) return;

    __nv_bfloat16* xh = qkv + (size_t)p * stride + q_or_k_offset + h * d_head;
    float py = (float)pos_y[p];
    float px = (float)pos_x[p];
    float freq = inv_freq[k];

    float ty = py * freq;
    float sy, cy;
    sincosf(ty, &sy, &cy);
    float a = __bfloat162float(xh[k]);
    float b = __bfloat162float(xh[k + half]);
    xh[k]        = __float2bfloat16(a * cy - b * sy);
    xh[k + half] = __float2bfloat16(a * sy + b * cy);

    float tx = px * freq;
    float sx, cx;
    sincosf(tx, &sx, &cx);
    float c = __bfloat162float(xh[k + sec]);
    float d = __bfloat162float(xh[k + sec + half]);
    xh[k + sec]        = __float2bfloat16(c * cx - d * sx);
    xh[k + sec + half] = __float2bfloat16(c * sx + d * cx);
}

// In-place row softmax: scores [n_pos, n_pos] FP32 -> probs [n_pos, n_pos] BF16
__global__ void k_softmax_f32_to_bf16(
    const float* scores, __nv_bfloat16* probs, int n_pos, float scale
) {
    int row = blockIdx.x;
    if (row >= n_pos) return;
    const float* sr = scores + (size_t)row * n_pos;
    __nv_bfloat16* pr = probs + (size_t)row * n_pos;

    __shared__ float smax[256];
    __shared__ double ssum[256];
    int tid = threadIdx.x;

    float mx = -1e30f;
    for (int j = tid; j < n_pos; j += blockDim.x) {
        float v = sr[j] * scale;
        if (v > mx) mx = v;
    }
    smax[tid] = mx;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) smax[tid] = fmaxf(smax[tid], smax[tid + s]);
        __syncthreads();
    }
    float row_max = smax[0];

    double sum = 0.0;
    for (int j = tid; j < n_pos; j += blockDim.x) {
        sum += (double)expf(sr[j] * scale - row_max);
    }
    ssum[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) ssum[tid] += ssum[tid + s];
        __syncthreads();
    }
    float inv = 1.0f / (float)ssum[0];
    for (int j = tid; j < n_pos; j += blockDim.x) {
        pr[j] = __float2bfloat16(expf(sr[j] * scale - row_max) * inv);
    }
}

__global__ void k_f32_to_bf16(const float* src, __nv_bfloat16* dst, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __float2bfloat16(src[idx]);
}

// ---------------- Upload helpers ----------------

void* upload_bf16(const TensorView& tv, size_t& bytes_out) {
    void* d = nullptr;
    bytes_out = tv.numel * sizeof(uint16_t);
    CUDA_CHECK(cudaMalloc(&d, bytes_out));
    if (tv.type == 30) {
        CUDA_CHECK(cudaMemcpy(d, tv.ptr, bytes_out, cudaMemcpyHostToDevice));
    } else if (tv.type == 0) {
        std::vector<uint16_t> tmp(tv.numel);
        const float* src = reinterpret_cast<const float*>(tv.ptr);
        for (size_t i = 0; i < tv.numel; ++i) tmp[i] = f32_to_bf16_host(src[i]);
        CUDA_CHECK(cudaMemcpy(d, tmp.data(), bytes_out, cudaMemcpyHostToDevice));
    } else {
        std::fprintf(stderr, "ERROR: unsupported type %u for %s\n", tv.type, tv.name.c_str());
        std::exit(1);
    }
    return d;
}

float* upload_f32(const TensorView& tv, size_t& bytes_out) {
    float* d = nullptr;
    bytes_out = tv.numel * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d, bytes_out));
    if (tv.type == 0) {
        CUDA_CHECK(cudaMemcpy(d, tv.ptr, bytes_out, cudaMemcpyHostToDevice));
    } else if (tv.type == 30) {
        std::vector<float> tmp(tv.numel);
        const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.ptr);
        for (size_t i = 0; i < tv.numel; ++i) tmp[i] = bf16_to_f32_host(src[i]);
        CUDA_CHECK(cudaMemcpy(d, tmp.data(), bytes_out, cudaMemcpyHostToDevice));
    } else {
        std::fprintf(stderr, "ERROR: unsupported type %u for %s\n", tv.type, tv.name.c_str());
        std::exit(1);
    }
    return d;
}

struct LayerWeights {
    float *ln1_w, *ln1_b, *ln2_w, *ln2_b;
    __nv_bfloat16 *qkv_w, *out_w, *ff_up_w, *ff_dn_w;
    float *qkv_b, *out_b, *ff_up_b, *ff_dn_b;
};

struct VisionGPU {
    cublasHandle_t cublas = nullptr;
    int orig_image_size = 768;
    int P = 16, D = 1152, FF = 4304, L = 27, NH = 16, HD = 72, M = 2, PD = 2048;
    int patch_dim = 768;
    int orig_grid = 48;
    float eps = 1e-6f;
    float attn_scale = 0.0f;
    size_t weight_bytes = 0;

    // Weights
    __nv_bfloat16 *patch_w = nullptr;
    float *patch_b = nullptr;
    float *pos_emb = nullptr;
    std::vector<LayerWeights> layers;
    float *post_ln_w = nullptr, *post_ln_b = nullptr;
    __nv_bfloat16 *mm0_w = nullptr, *mm2_w = nullptr;
    float *mm0_b = nullptr, *mm2_b = nullptr;
    float *d_inv_freq = nullptr;

    // Dynamic activation scratch (grown as needed, reused across calls)
    int cap_n_pos = 0;
    float *d_patches_f32 = nullptr;
    __nv_bfloat16 *d_patches = nullptr;
    __nv_bfloat16 *d_x = nullptr;
    __nv_bfloat16 *d_normed = nullptr;
    __nv_bfloat16 *d_qkv = nullptr;
    __nv_bfloat16 *d_attn_out = nullptr;
    __nv_bfloat16 *d_proj_out = nullptr;
    __nv_bfloat16 *d_ff = nullptr;
    float *d_scores = nullptr;         // [n_pos, n_pos] FP32 (single head at a time -> tiny VRAM)
    __nv_bfloat16 *d_probs = nullptr;  // [n_pos, n_pos] BF16
    __nv_bfloat16 *d_mm0 = nullptr;
    __nv_bfloat16 *d_out = nullptr;
    int *d_pos_y = nullptr, *d_pos_x = nullptr;

    void load(const char* mmproj_path) {
        CUBLAS_CHECK(cublasCreate(&cublas));
        GGUFReader gg(mmproj_path);
        orig_image_size = gg.image_size;
        P = gg.patch_size;
        D = gg.n_embd;
        FF = gg.n_ff;
        L = gg.n_layer;
        NH = gg.n_head;
        HD = D / NH;
        M = gg.merge_size;
        PD = gg.proj_dim;
        eps = gg.eps;
        patch_dim = 3 * P * P;
        orig_grid = orig_image_size / P;
        attn_scale = 1.0f / std::sqrt((float)HD);

        size_t b = 0;
        // Patch embedding: sum weight + weight.1 for static image
        {
            const auto& t0 = gg.get("v.patch_embd.weight");
            const auto& t1 = gg.get("v.patch_embd.weight.1");
            std::vector<uint16_t> merged(t0.numel);
            for (size_t i = 0; i < t0.numel; ++i) {
                float v0 = (t0.type == 30) ? bf16_to_f32_host(reinterpret_cast<const uint16_t*>(t0.ptr)[i])
                                         : reinterpret_cast<const float*>(t0.ptr)[i];
                float v1 = (t1.type == 30) ? bf16_to_f32_host(reinterpret_cast<const uint16_t*>(t1.ptr)[i])
                                         : reinterpret_cast<const float*>(t1.ptr)[i];
                merged[i] = f32_to_bf16_host(v0 + v1);
            }
            size_t nb = merged.size() * sizeof(uint16_t);
            CUDA_CHECK(cudaMalloc(&patch_w, nb));
            CUDA_CHECK(cudaMemcpy(patch_w, merged.data(), nb, cudaMemcpyHostToDevice));
            weight_bytes += nb;
        }
        patch_b = upload_f32(gg.get("v.patch_embd.bias"), b); weight_bytes += b;
        pos_emb = upload_f32(gg.get("v.position_embd.weight"), b); weight_bytes += b;

        layers.resize(L);
        for (int il = 0; il < L; ++il) {
            auto& lw = layers[il];
            std::string pfx = "v.blk." + std::to_string(il) + ".";
            lw.ln1_w = upload_f32(gg.get(pfx + "ln1.weight"), b); weight_bytes += b;
            lw.ln1_b = upload_f32(gg.get(pfx + "ln1.bias"), b); weight_bytes += b;
            lw.qkv_w = static_cast<__nv_bfloat16*>(upload_bf16(gg.get(pfx + "attn_qkv.weight"), b)); weight_bytes += b;
            lw.qkv_b = upload_f32(gg.get(pfx + "attn_qkv.bias"), b); weight_bytes += b;
            lw.out_w = static_cast<__nv_bfloat16*>(upload_bf16(gg.get(pfx + "attn_out.weight"), b)); weight_bytes += b;
            lw.out_b = upload_f32(gg.get(pfx + "attn_out.bias"), b); weight_bytes += b;
            lw.ln2_w = upload_f32(gg.get(pfx + "ln2.weight"), b); weight_bytes += b;
            lw.ln2_b = upload_f32(gg.get(pfx + "ln2.bias"), b); weight_bytes += b;
            lw.ff_up_w = static_cast<__nv_bfloat16*>(upload_bf16(gg.get(pfx + "ffn_up.weight"), b)); weight_bytes += b;
            lw.ff_up_b = upload_f32(gg.get(pfx + "ffn_up.bias"), b); weight_bytes += b;
            lw.ff_dn_w = static_cast<__nv_bfloat16*>(upload_bf16(gg.get(pfx + "ffn_down.weight"), b)); weight_bytes += b;
            lw.ff_dn_b = upload_f32(gg.get(pfx + "ffn_down.bias"), b); weight_bytes += b;
        }
        post_ln_w = upload_f32(gg.get("v.post_ln.weight"), b); weight_bytes += b;
        post_ln_b = upload_f32(gg.get("v.post_ln.bias"), b); weight_bytes += b;
        mm0_w = static_cast<__nv_bfloat16*>(upload_bf16(gg.get("mm.0.weight"), b)); weight_bytes += b;
        mm0_b = upload_f32(gg.get("mm.0.bias"), b); weight_bytes += b;
        mm2_w = static_cast<__nv_bfloat16*>(upload_bf16(gg.get("mm.2.weight"), b)); weight_bytes += b;
        mm2_b = upload_f32(gg.get("mm.2.bias"), b); weight_bytes += b;

        int half = HD / 2, sec = HD / 4;
        std::vector<float> inv_freq(sec);
        for (int k = 0; k < sec; ++k) inv_freq[k] = std::pow(10000.0f, -2.0f * k / (float)half);
        CUDA_CHECK(cudaMalloc(&d_inv_freq, sec * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_inv_freq, inv_freq.data(), sec * sizeof(float), cudaMemcpyHostToDevice));
        weight_bytes += sec * sizeof(float);
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    void free_scratch() {
        auto fre = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        fre(d_patches_f32); fre(d_patches); fre(d_x); fre(d_normed); fre(d_qkv);
        fre(d_attn_out); fre(d_proj_out); fre(d_ff); fre(d_scores); fre(d_probs);
        fre(d_mm0); fre(d_out); fre(d_pos_y); fre(d_pos_x);
        cap_n_pos = 0;
    }

    void ensure_scratch(int n_pos) {
        if (n_pos <= cap_n_pos) return;
        free_scratch();
        int n_tok = n_pos / (M * M);
        int MD = M * M * D;
        CUDA_CHECK(cudaMalloc(&d_patches_f32, (size_t)n_pos * patch_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_patches,     (size_t)n_pos * patch_dim * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_x,           (size_t)n_pos * D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_normed,      (size_t)n_pos * D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_qkv,         (size_t)n_pos * 3 * D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_attn_out,    (size_t)n_pos * D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_proj_out,    (size_t)n_pos * D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ff,          (size_t)n_pos * FF * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_scores,      (size_t)n_pos * n_pos * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_probs,       (size_t)n_pos * n_pos * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_mm0,         (size_t)n_tok * MD * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_out,         (size_t)n_tok * PD * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_pos_y,       (size_t)n_pos * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_pos_x,       (size_t)n_pos * sizeof(int)));
        cap_n_pos = n_pos;
    }

    // out[M, N] = x[M, K] @ W[N, K]^T + b[N]
    void linear(const __nv_bfloat16* x, const __nv_bfloat16* W, const float* bias,
                __nv_bfloat16* out, int M_rows, int K, int N_cols) {
        const float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(
            cublas,
            CUBLAS_OP_T, CUBLAS_OP_N,
            N_cols, M_rows, K,
            &alpha,
            W, CUDA_R_16BF, K,
            x, CUDA_R_16BF, K,
            &beta,
            out, CUDA_R_16BF, N_cols,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        ));
        int total = M_rows * N_cols;
        k_add_bias_bf16<<<(total + 255) / 256, 256>>>(out, bias, M_rows, N_cols);
    }

    void encode(const float* img_f32_chw, int H, int W, std::vector<uint16_t>& out_bf16, int& n_tok_out) {
        if (H <= 0 || W <= 0 || (H % (P * M)) != 0 || (W % (P * M)) != 0) {
            std::fprintf(stderr, "ERROR: H=%d W=%d must be positive multiples of %d\n", H, W, P * M);
            std::exit(1);
        }
        const int ph = H / P, pw = W / P;
        const int n_pos = ph * pw;
        const int n_tok = n_pos / (M * M);
        n_tok_out = n_tok;
        ensure_scratch(n_pos);

        // 1. Repack image into 2x2 spatial patch order on host
        std::vector<float> patches((size_t)n_pos * patch_dim);
        std::vector<int> pos_y(n_pos), pos_x(n_pos);
        {
            int idx = 0;
            for (int by = 0; by < ph; by += M) {
                for (int bx = 0; bx < pw; bx += M) {
                    for (int dy = 0; dy < M; ++dy) {
                        for (int dx = 0; dx < M; ++dx) {
                            int py = by + dy, px = bx + dx;
                            pos_y[idx] = py;
                            pos_x[idx] = px;
                            float* dst = patches.data() + (size_t)idx * patch_dim;
                            for (int c = 0; c < 3; ++c) {
                                const float* ch = img_f32_chw + (size_t)c * H * W;
                                for (int r = 0; r < P; ++r) {
                                    std::memcpy(dst + (c * P + r) * P,
                                                ch + (size_t)(py * P + r) * W + px * P,
                                                P * sizeof(float));
                                }
                            }
                            ++idx;
                        }
                    }
                }
            }
        }
        CUDA_CHECK(cudaMemcpy(d_patches_f32, patches.data(), patches.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos_y, pos_y.data(), n_pos * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos_x, pos_x.data(), n_pos * sizeof(int), cudaMemcpyHostToDevice));
        {
            size_t n = (size_t)n_pos * patch_dim;
            k_f32_to_bf16<<<(n + 255) / 256, 256>>>(d_patches_f32, d_patches, n);
        }

        // Patch linear + bilinear position embedding
        linear(d_patches, patch_w, patch_b, d_x, n_pos, patch_dim, D);
        k_add_pos_emb_bf16<<<n_pos, 256>>>(d_x, pos_emb, d_pos_y, d_pos_x, n_pos, D, orig_grid, ph, pw);

        const float alpha = 1.0f, beta = 0.0f;
        const size_t x_numel = (size_t)n_pos * D;
        const size_t ff_numel = (size_t)n_pos * FF;
        dim3 rope_grid(n_pos, NH);

        // 2. 27 ViT layers
        for (int il = 0; il < L; ++il) {
            const auto& lw = layers[il];
            k_layernorm_bf16<<<n_pos, 256>>>(d_x, lw.ln1_w, lw.ln1_b, d_normed, n_pos, D, eps);
            linear(d_normed, lw.qkv_w, lw.qkv_b, d_qkv, n_pos, D, 3 * D);

            k_vision_rope_bf16<<<rope_grid, HD / 4>>>(d_qkv, 3 * D, n_pos, NH, HD, d_pos_y, d_pos_x, d_inv_freq, 0);
            k_vision_rope_bf16<<<rope_grid, HD / 4>>>(d_qkv, 3 * D, n_pos, NH, HD, d_pos_y, d_pos_x, d_inv_freq, D);

            // Multi-head attention (1 head at a time -> only ~21 MiB scratch at 768x768)
            for (int h = 0; h < NH; ++h) {
                const __nv_bfloat16* Qh = d_qkv + h * HD;
                const __nv_bfloat16* Kh = d_qkv + D + h * HD;
                const __nv_bfloat16* Vh = d_qkv + 2 * D + h * HD;
                __nv_bfloat16* Oh = d_attn_out + h * HD;

                // scores^T [n_pos, n_pos] = K [n_pos, HD] @ Q^T [HD, n_pos]
                CUBLAS_CHECK(cublasGemmEx(
                    cublas,
                    CUBLAS_OP_T, CUBLAS_OP_N,
                    n_pos, n_pos, HD,
                    &alpha,
                    Kh, CUDA_R_16BF, 3 * D,
                    Qh, CUDA_R_16BF, 3 * D,
                    &beta,
                    d_scores, CUDA_R_32F, n_pos,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
                ));
                k_softmax_f32_to_bf16<<<n_pos, 256>>>(d_scores, d_probs, n_pos, attn_scale);

                // out^T [HD, n_pos] = V^T [HD, n_pos] @ P^T [n_pos, n_pos]
                CUBLAS_CHECK(cublasGemmEx(
                    cublas,
                    CUBLAS_OP_N, CUBLAS_OP_N,
                    HD, n_pos, n_pos,
                    &alpha,
                    Vh, CUDA_R_16BF, 3 * D,
                    d_probs, CUDA_R_16BF, n_pos,
                    &beta,
                    Oh, CUDA_R_16BF, D,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
                ));
            }

            linear(d_attn_out, lw.out_w, lw.out_b, d_proj_out, n_pos, D, D);
            k_add_residual_bf16<<<(x_numel + 255) / 256, 256>>>(d_x, d_proj_out, x_numel);

            k_layernorm_bf16<<<n_pos, 256>>>(d_x, lw.ln2_w, lw.ln2_b, d_normed, n_pos, D, eps);
            linear(d_normed, lw.ff_up_w, lw.ff_up_b, d_ff, n_pos, D, FF);
            k_gelu_tanh_bf16<<<(ff_numel + 255) / 256, 256>>>(d_ff, ff_numel);
            linear(d_ff, lw.ff_dn_w, lw.ff_dn_b, d_proj_out, n_pos, FF, D);
            k_add_residual_bf16<<<(x_numel + 255) / 256, 256>>>(d_x, d_proj_out, x_numel);
        }

        // 3. Post-LN + 2x2 merger
        k_layernorm_bf16<<<n_pos, 256>>>(d_x, post_ln_w, post_ln_b, d_normed, n_pos, D, eps);
        int MD = M * M * D;
        linear(d_normed, mm0_w, mm0_b, d_mm0, n_tok, MD, MD);
        {
            size_t n = (size_t)n_tok * MD;
            k_gelu_tanh_bf16<<<(n + 255) / 256, 256>>>(d_mm0, n);
        }
        linear(d_mm0, mm2_w, mm2_b, d_out, n_tok, MD, PD);

        out_bf16.resize((size_t)n_tok * PD);
        CUDA_CHECK(cudaMemcpy(out_bf16.data(), d_out, out_bf16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    }

    ~VisionGPU() {
        free_scratch();
        auto fre = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        fre(patch_w); fre(patch_b); fre(pos_emb);
        for (auto& lw : layers) {
            fre(lw.ln1_w); fre(lw.ln1_b); fre(lw.qkv_w); fre(lw.qkv_b);
            fre(lw.out_w); fre(lw.out_b); fre(lw.ln2_w); fre(lw.ln2_b);
            fre(lw.ff_up_w); fre(lw.ff_up_b); fre(lw.ff_dn_w); fre(lw.ff_dn_b);
        }
        fre(post_ln_w); fre(post_ln_b);
        fre(mm0_w); fre(mm0_b); fre(mm2_w); fre(mm2_b); fre(d_inv_freq);
        if (cublas) cublasDestroy(cublas);
    }
};

bool read_exact(int fd, void* buf, size_t n) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t got = 0;
    while (got < n) {
        ssize_t r = ::read(fd, p + got, n - got);
        if (r <= 0) return false;
        got += (size_t)r;
    }
    return true;
}

bool write_exact(int fd, const void* buf, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t sent = 0;
    while (sent < n) {
        ssize_t w = ::write(fd, p + sent, n - sent);
        if (w <= 0) return false;
        sent += (size_t)w;
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::strcmp(argv[2], "--serve-stdin") == 0) {
        VisionGPU vg;
        vg.load(argv[1]);
        std::fprintf(stderr, "[vision-gpu] loaded %s (%.1f MiB VRAM weights, resident)\n",
                     argv[1], vg.weight_bytes / (1024.0 * 1024.0));
        std::fflush(stderr);
        const char ready[] = "READY\n";
        if (!write_exact(STDOUT_FILENO, ready, sizeof(ready) - 1)) return 1;

        std::vector<float> img;
        std::vector<uint16_t> out_bf16;
        while (true) {
            uint32_t hw[2] = {0, 0};
            if (!read_exact(STDIN_FILENO, hw, sizeof(hw))) break;
            uint32_t H = hw[0], W = hw[1];
            if (H == 0 || W == 0) break;
            size_t img_numel = (size_t)3 * H * W;
            img.resize(img_numel);
            if (!read_exact(STDIN_FILENO, img.data(), img_numel * sizeof(float))) {
                std::fprintf(stderr, "[vision-gpu] truncated image read (%ux%u)\n", H, W);
                return 1;
            }
            int n_tok = 0;
            vg.encode(img.data(), (int)H, (int)W, out_bf16, n_tok);
            uint32_t hdr = (uint32_t)n_tok;
            if (!write_exact(STDOUT_FILENO, &hdr, sizeof(hdr))) return 1;
            if (!write_exact(STDOUT_FILENO, out_bf16.data(), out_bf16.size() * sizeof(uint16_t))) return 1;
        }
        return 0;
    }

    if (argc == 6) {
        VisionGPU vg;
        vg.load(argv[1]);
        int H = std::atoi(argv[3]);
        int W = std::atoi(argv[4]);
        size_t img_numel = (size_t)3 * H * W;
        std::vector<float> img(img_numel);
        FILE* f = std::fopen(argv[2], "rb");
        if (!f) { std::perror("open img"); return 1; }
        size_t got = std::fread(img.data(), sizeof(float), img_numel, f);
        std::fclose(f);
        if (got != img_numel) {
            std::fprintf(stderr, "ERROR: img size mismatch got=%zu want=%zu\n", got, img_numel);
            return 1;
        }
        std::vector<uint16_t> out_bf16;
        int n_tok = 0;
        vg.encode(img.data(), H, W, out_bf16, n_tok);
        FILE* of = std::fopen(argv[5], "wb");
        if (!of) { std::perror("open out"); return 1; }
        size_t wrote = std::fwrite(out_bf16.data(), sizeof(uint16_t), out_bf16.size(), of);
        std::fclose(of);
        if (wrote != out_bf16.size()) {
            std::fprintf(stderr, "ERROR: short write %zu/%zu\n", wrote, out_bf16.size());
            return 1;
        }
        return 0;
    }

    std::fprintf(stderr,
                 "Usage:\n  %s <mmproj.gguf> <rgb_f32_chw.bin> <H> <W> <out_bf16.bin>\n"
                 "  %s <mmproj.gguf> --serve-stdin\n",
                 argv[0], argv[0]);
    return 1;
}
