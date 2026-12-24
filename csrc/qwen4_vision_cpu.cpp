// Standalone on-demand CPU vision encoder for Qwen4-35B-A3B mmproj-BF16.gguf.
// Loads mmproj via mmap, runs Qwen3-VL 27-layer ViT + 2x2 merger on CPU (OpenBLAS + OpenMP),
// writes [n_vis_tokens, 2048] BF16 embeddings, and exits immediately (0 MiB resident after return).
//
// Usage:
//   qwen4_vision_cpu <mmproj.gguf> <rgb_f32_chw.bin> <height> <width> <out_bf16.bin>
//   (height and width must be positive multiples of 32)

#include <cblas.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <omp.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

struct TensorView {
    std::string name;
    std::vector<uint64_t> dims; // GGUF order (innermost first)
    uint32_t type = 0;          // 0=F32, 30=BF16
    uint64_t offset = 0;
    const uint8_t* ptr = nullptr;
    size_t numel = 0;
};

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    // Round-to-nearest-even
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

inline void load_f32(const TensorView& tv, std::vector<float>& out) {
    out.resize(tv.numel);
    if (tv.type == 0) {
        std::memcpy(out.data(), tv.ptr, tv.numel * sizeof(float));
    } else if (tv.type == 30) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.ptr);
        #pragma omp parallel for schedule(static) if(tv.numel > 65536)
        for (size_t i = 0; i < tv.numel; ++i) {
            out[i] = bf16_to_f32(src[i]);
        }
    } else {
        std::fprintf(stderr, "ERROR: unsupported tensor type %u for %s\n", tv.type, tv.name.c_str());
        std::exit(1);
    }
}

struct GGUFReader {
    int fd = -1;
    uint8_t* base = nullptr;
    size_t file_size = 0;
    uint64_t data_offset = 0;
    std::unordered_map<std::string, TensorView> tensors;

    // ViT hyperparams with defaults matching Qwen4-35B-A3B mmproj-BF16.gguf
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

// LayerNorm in-place: x is [N, D] row-major
void layernorm(const float* x, const float* w, const float* b, float* out, int N, int D, float eps) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        const float* xi = x + (size_t)i * D;
        float* oi = out + (size_t)i * D;
        double sum = 0.0;
        for (int j = 0; j < D; ++j) sum += xi[j];
        float mean = (float)(sum / D);
        double var = 0.0;
        for (int j = 0; j < D; ++j) {
            float d = xi[j] - mean;
            var += (double)d * d;
        }
        float inv = 1.0f / std::sqrt((float)(var / D) + eps);
        for (int j = 0; j < D; ++j) {
            oi[j] = (xi[j] - mean) * inv * w[j] + b[j];
        }
    }
}

// GELU tanh approximation (matching PyTorch gelu_pytorch_tanh / ggml_gelu)
inline float gelu_tanh(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    float inner = kSqrt2OverPi * (x + kCoeff * x * x * x);
    return 0.5f * x * (1.0f + std::tanh(inner));
}

// out[M, N] = x[M, K] @ W[N, K]^T + b[N]
// Note: GGUF 2D weight tensor dims=[K, N] is stored row-major as [N, K]!
void linear(const float* x, const float* W, const float* b, float* out, int M, int K, int N) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                M, N, K,
                1.0f, x, K, W, K,
                0.0f, out, N);
    if (b) {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < M; ++i) {
            float* oi = out + (size_t)i * N;
            for (int j = 0; j < N; ++j) oi[j] += b[j];
        }
    }
}

// Qwen3-VL 2D vision RoPE on Q or K: [N, n_head * d_head], in-place
// sections = [d_head/4, d_head/4, d_head/4, d_head/4] = [18, 18, 18, 18]
// pair (k, k + d_head/2): k in [0..17] uses pos_y; k in [18..35] uses pos_x.
void apply_vision_rope(float* qk, int stride, int N, int n_head, int d_head,
                       const std::vector<int>& pos_y, const std::vector<int>& pos_x,
                       float freq_base = 10000.0f) {
    const int half = d_head / 2;   // 36
    const int sec = d_head / 4;    // 18
    std::vector<float> inv_freq(sec);
    for (int k = 0; k < sec; ++k) {
        inv_freq[k] = std::pow(freq_base, -2.0f * k / (float)half);
    }
    #pragma omp parallel for schedule(static)
    for (int p = 0; p < N; ++p) {
        float py = (float)pos_y[p];
        float px = (float)pos_x[p];
        float* row = qk + (size_t)p * stride;
        for (int h = 0; h < n_head; ++h) {
            float* xh = row + h * d_head;
            for (int k = 0; k < sec; ++k) {
                float ty = py * inv_freq[k];
                float cy = std::cos(ty), sy = std::sin(ty);
                float a = xh[k], b = xh[k + half];
                xh[k]        = a * cy - b * sy;
                xh[k + half] = a * sy + b * cy;

                float tx = px * inv_freq[k];
                float cx = std::cos(tx), sx = std::sin(tx);
                float c = xh[k + sec], d = xh[k + sec + half];
                xh[k + sec]        = c * cx - d * sx;
                xh[k + sec + half] = c * sx + d * cx;
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 6) {
        std::fprintf(stderr, "Usage: %s <mmproj.gguf> <rgb_f32_chw.bin> <H> <W> <out_bf16.bin>\n", argv[0]);
        return 1;
    }
    const char* mmproj_path = argv[1];
    const char* img_path = argv[2];
    int H = std::atoi(argv[3]);
    int W = std::atoi(argv[4]);
    const char* out_path = argv[5];

    GGUFReader gg(mmproj_path);
    const int P = gg.patch_size;
    const int D = gg.n_embd;
    const int FF = gg.n_ff;
    const int L = gg.n_layer;
    const int NH = gg.n_head;
    const int HD = D / NH;
    const int M = gg.merge_size;
    const int PD = gg.proj_dim;
    const float eps = gg.eps;

    if (H <= 0 || W <= 0 || (H % (P * M)) != 0 || (W % (P * M)) != 0) {
        std::fprintf(stderr, "ERROR: H=%d W=%d must be positive multiples of %d\n", H, W, P * M);
        return 1;
    }
    const int ph = H / P;
    const int pw = W / P;
    const int n_pos = ph * pw;
    const int n_tok = n_pos / (M * M);

    // Load input image [3, H, W] float32
    const size_t img_numel = (size_t)3 * H * W;
    std::vector<float> img(img_numel);
    {
        FILE* f = std::fopen(img_path, "rb");
        if (!f) { std::perror("open img"); return 1; }
        size_t got = std::fread(img.data(), sizeof(float), img_numel, f);
        std::fclose(f);
        if (got != img_numel) {
            std::fprintf(stderr, "ERROR: img size mismatch got=%zu want=%zu\n", got, img_numel);
            return 1;
        }
    }

    // 1. Patch embedding + 2x2 spatial block ordering
    // Order: for by in [0..ph/2), bx in [0..pw/2), dy in {0,1}, dx in {0,1}
    const int patch_dim = 3 * P * P;
    std::vector<float> patches((size_t)n_pos * patch_dim);
    std::vector<int> pos_y(n_pos), pos_x(n_pos);
    {
        int idx = 0;
        for (int by = 0; by < ph; by += M) {
            for (int bx = 0; bx < pw; bx += M) {
                for (int dy = 0; dy < M; ++dy) {
                    for (int dx = 0; dx < M; ++dx) {
                        int py = by + dy;
                        int px = bx + dx;
                        pos_y[idx] = py;
                        pos_x[idx] = px;
                        float* dst = patches.data() + (size_t)idx * patch_dim;
                        for (int c = 0; c < 3; ++c) {
                            const float* ch = img.data() + (size_t)c * H * W;
                            for (int r = 0; r < P; ++r) {
                                const float* src = ch + (size_t)(py * P + r) * W + px * P;
                                std::memcpy(dst + (c * P + r) * P, src, P * sizeof(float));
                            }
                        }
                        ++idx;
                    }
                }
            }
        }
    }
    img.clear(); img.shrink_to_fit();

    // Load patch_embd.weight + patch_embd.weight.1 (temporal conv3d depth=2 -> sum for static image)
    std::vector<float> pw0, pw1, pb;
    load_f32(gg.get("v.patch_embd.weight"), pw0);
    load_f32(gg.get("v.patch_embd.weight.1"), pw1);
    load_f32(gg.get("v.patch_embd.bias"), pb);
    for (size_t i = 0; i < pw0.size(); ++i) pw0[i] += pw1[i];
    pw1.clear(); pw1.shrink_to_fit();

    std::vector<float> x((size_t)n_pos * D);
    linear(patches.data(), pw0.data(), pb.data(), x.data(), n_pos, patch_dim, D);
    patches.clear(); patches.shrink_to_fit();
    pw0.clear(); pw0.shrink_to_fit();
    pb.clear(); pb.shrink_to_fit();

    // 2. Bilinearly resize v.position_embd.weight [orig_h*orig_w, D] -> [ph, pw, D] in 2x2 order
    {
        const int orig = gg.image_size / P; // 48
        std::vector<float> pos_emb;
        load_f32(gg.get("v.position_embd.weight"), pos_emb);
        for (int i = 0; i < n_pos; ++i) {
            float gy = (ph > 1) ? ((float)pos_y[i] * (orig - 1) / (float)(ph - 1)) : 0.0f;
            float gx = (pw > 1) ? ((float)pos_x[i] * (orig - 1) / (float)(pw - 1)) : 0.0f;
            int y0 = (int)std::floor(gy), y1 = std::min(y0 + 1, orig - 1);
            int x0 = (int)std::floor(gx), x1 = std::min(x0 + 1, orig - 1);
            float wy = gy - y0, wx = gx - x0;
            float w00 = (1.0f - wy) * (1.0f - wx);
            float w01 = (1.0f - wy) * wx;
            float w10 = wy * (1.0f - wx);
            float w11 = wy * wx;
            const float* r00 = pos_emb.data() + (size_t)(y0 * orig + x0) * D;
            const float* r01 = pos_emb.data() + (size_t)(y0 * orig + x1) * D;
            const float* r10 = pos_emb.data() + (size_t)(y1 * orig + x0) * D;
            const float* r11 = pos_emb.data() + (size_t)(y1 * orig + x1) * D;
            float* dst = x.data() + (size_t)i * D;
            for (int j = 0; j < D; ++j) {
                dst[j] += w00 * r00[j] + w01 * r01[j] + w10 * r10[j] + w11 * r11[j];
            }
        }
    }

    // Reusable activation and weight scratch buffers
    std::vector<float> normed((size_t)n_pos * D);
    std::vector<float> qkv((size_t)n_pos * 3 * D);
    std::vector<float> attn_out((size_t)n_pos * D);
    std::vector<float> proj_out((size_t)n_pos * D);
    std::vector<float> ff_buf((size_t)n_pos * FF);
    std::vector<float> w_buf, b_buf, ln_w, ln_b;
    const float attn_scale = 1.0f / std::sqrt((float)HD);

    // 3. 27 ViT blocks
    for (int il = 0; il < L; ++il) {
        const std::string pfx = "v.blk." + std::to_string(il) + ".";

        // LN1
        load_f32(gg.get(pfx + "ln1.weight"), ln_w);
        load_f32(gg.get(pfx + "ln1.bias"), ln_b);
        layernorm(x.data(), ln_w.data(), ln_b.data(), normed.data(), n_pos, D, eps);

        // QKV
        load_f32(gg.get(pfx + "attn_qkv.weight"), w_buf);
        load_f32(gg.get(pfx + "attn_qkv.bias"), b_buf);
        linear(normed.data(), w_buf.data(), b_buf.data(), qkv.data(), n_pos, D, 3 * D);

        // 2D RoPE on Q (offset 0) and K (offset D)
        apply_vision_rope(qkv.data(),     3 * D, n_pos, NH, HD, pos_y, pos_x, 10000.0f);
        apply_vision_rope(qkv.data() + D, 3 * D, n_pos, NH, HD, pos_y, pos_x, 10000.0f);

        // Full bidirectional multi-head attention (parallel over heads)
        #pragma omp parallel
        {
            std::vector<float> scores((size_t)n_pos);
            #pragma omp for schedule(static)
            for (int h = 0; h < NH; ++h) {
                for (int i = 0; i < n_pos; ++i) {
                    const float* qi = qkv.data() + (size_t)i * 3 * D + h * HD;
                    float max_s = -1e30f;
                    for (int j = 0; j < n_pos; ++j) {
                        const float* kj = qkv.data() + (size_t)j * 3 * D + D + h * HD;
                        float dot = 0.0f;
                        for (int k = 0; k < HD; ++k) dot += qi[k] * kj[k];
                        float s = dot * attn_scale;
                        scores[j] = s;
                        if (s > max_s) max_s = s;
                    }
                    double sum_e = 0.0;
                    for (int j = 0; j < n_pos; ++j) {
                        float e = std::exp(scores[j] - max_s);
                        scores[j] = e;
                        sum_e += e;
                    }
                    float inv_e = 1.0f / (float)sum_e;
                    float* oi = attn_out.data() + (size_t)i * D + h * HD;
                    for (int k = 0; k < HD; ++k) oi[k] = 0.0f;
                    for (int j = 0; j < n_pos; ++j) {
                        float p = scores[j] * inv_e;
                        const float* vj = qkv.data() + (size_t)j * 3 * D + 2 * D + h * HD;
                        for (int k = 0; k < HD; ++k) oi[k] += p * vj[k];
                    }
                }
            }
        }

        // Attn out proj + residual
        load_f32(gg.get(pfx + "attn_out.weight"), w_buf);
        load_f32(gg.get(pfx + "attn_out.bias"), b_buf);
        linear(attn_out.data(), w_buf.data(), b_buf.data(), proj_out.data(), n_pos, D, D);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < x.size(); ++i) x[i] += proj_out[i];

        // LN2
        load_f32(gg.get(pfx + "ln2.weight"), ln_w);
        load_f32(gg.get(pfx + "ln2.bias"), ln_b);
        layernorm(x.data(), ln_w.data(), ln_b.data(), normed.data(), n_pos, D, eps);

        // FFN up + GELU + down + residual
        load_f32(gg.get(pfx + "ffn_up.weight"), w_buf);
        load_f32(gg.get(pfx + "ffn_up.bias"), b_buf);
        linear(normed.data(), w_buf.data(), b_buf.data(), ff_buf.data(), n_pos, D, FF);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < ff_buf.size(); ++i) ff_buf[i] = gelu_tanh(ff_buf[i]);

        load_f32(gg.get(pfx + "ffn_down.weight"), w_buf);
        load_f32(gg.get(pfx + "ffn_down.bias"), b_buf);
        linear(ff_buf.data(), w_buf.data(), b_buf.data(), proj_out.data(), n_pos, FF, D);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < x.size(); ++i) x[i] += proj_out[i];
    }

    // Free large per-layer buffers before merger
    qkv.clear(); qkv.shrink_to_fit();
    attn_out.clear(); attn_out.shrink_to_fit();
    proj_out.clear(); proj_out.shrink_to_fit();
    ff_buf.clear(); ff_buf.shrink_to_fit();

    // 4. Post-LN
    load_f32(gg.get("v.post_ln.weight"), ln_w);
    load_f32(gg.get("v.post_ln.bias"), ln_b);
    layernorm(x.data(), ln_w.data(), ln_b.data(), normed.data(), n_pos, D, eps);
    x.clear(); x.shrink_to_fit();

    // 5. qwen3vl_merger: reshape [n_tok, 4*D] -> mm.0 -> GELU -> mm.2 [n_tok, PD]
    const int MD = M * M * D; // 4608
    std::vector<float> mm0_out((size_t)n_tok * MD);
    load_f32(gg.get("mm.0.weight"), w_buf);
    load_f32(gg.get("mm.0.bias"), b_buf);
    linear(normed.data(), w_buf.data(), b_buf.data(), mm0_out.data(), n_tok, MD, MD);
    normed.clear(); normed.shrink_to_fit();
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < mm0_out.size(); ++i) mm0_out[i] = gelu_tanh(mm0_out[i]);

    std::vector<float> out_f32((size_t)n_tok * PD);
    load_f32(gg.get("mm.2.weight"), w_buf);
    load_f32(gg.get("mm.2.bias"), b_buf);
    linear(mm0_out.data(), w_buf.data(), b_buf.data(), out_f32.data(), n_tok, MD, PD);

    // 6. Write BF16 output [n_tok, PD]
    std::vector<uint16_t> out_bf16((size_t)n_tok * PD);
    for (size_t i = 0; i < out_f32.size(); ++i) out_bf16[i] = f32_to_bf16(out_f32[i]);

    FILE* of = std::fopen(out_path, "wb");
    if (!of) { std::perror("open out"); return 1; }
    size_t wrote = std::fwrite(out_bf16.data(), sizeof(uint16_t), out_bf16.size(), of);
    std::fclose(of);
    if (wrote != out_bf16.size()) {
        std::fprintf(stderr, "ERROR: short write %zu/%zu\n", wrote, out_bf16.size());
        return 1;
    }
    return 0;
}
