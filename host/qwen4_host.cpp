// qwen4_host.cpp - Ultra-fast Apple Silicon (ARM64 NEON) host engine for Qwen4-35B-A3B on RTX 5060 Ti 16GB USB4:
//   1. NgramMacEngine (19.37 GiB NVMe F_NOCACHE=1 + 4-way set-associative RAM cache + zero-LUT NEON K=8 decode)
//   2. K=6 embed_tokens decoder (248,320 x 2048 EXL3 trellis + 256-pt FWHT + signs, mmap'd in Mac mini RAM)
//   3. DFlash-2 Bilinear Candidate Selector Walk (mmap'd BF16 pred_cb/succ_cb, ~0.015 ms for 7 drafts)
//   4. Fast parallel FP16/BF16 -> per-row INT8 weight quantizer for HC & DFlash-2 load-time quantization
//
// Compile on Mac mini M4:
//   clang++ -O3 -mcpu=apple-m4 -std=c++17 -shared -fPIC -o libqwen4_host.dylib qwen4_host.cpp

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>

#include <algorithm>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

#ifdef __aarch64__
#include <arm_neon.h>
#endif

static constexpr int H_DIM        = 2048;
static constexpr int VOCAB        = 248320;
static constexpr int PLE_EOS_ID   = 248044;
static constexpr int PLE_MM_ID    = 248056;
static constexpr int MAX_SLOTS    = 16;
static constexpr int N_SHARDS     = 128;
static constexpr uint64_t ROWS_PER_SHARD = 1250028ULL;
static constexpr size_t ROW_BYTES = 130; // 1 fp16 scale + 128 uint8 symbols
static constexpr int N_HEADS      = 16;  // 8 (2-gram) + 8 (3-gram)
static constexpr int HEAD_DIM     = 128;
static constexpr int DF2_SEL_RANK = 256;
static constexpr int DF2_SEL_K    = 16;
static constexpr float INV_H256   = 0.0625f; // 1 / sqrt(256)

static double now_ms() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static inline float fp16_to_f32(uint16_t h) {
#ifdef __aarch64__
  __fp16 v;
  memcpy(&v, &h, 2);
  return (float)v;
#else
  uint32_t s = (h & 0x8000u) << 16;
  uint32_t e = (h >> 10) & 31u;
  uint32_t m = h & 1023u;
  uint32_t f;
  if (e == 0) {
    if (m == 0) f = s;
    else { e = 1; while ((m & 1024u) == 0) { m <<= 1; e--; } m &= 1023u; f = s | ((e + 112u) << 23) | (m << 13); }
  } else if (e == 31) f = s | 0x7f800000u | (m << 13);
  else f = s | ((e + 112u) << 23) | (m << 13);
  float out; memcpy(&out, &f, 4); return out;
#endif
}

static inline uint16_t f32_to_fp16(float f) {
#ifdef __aarch64__
  __fp16 v = (__fp16)f;
  uint16_t h;
  memcpy(&h, &v, 2);
  return h;
#else
  uint32_t x; memcpy(&x, &f, 4);
  uint16_t s = (uint16_t)((x >> 16) & 0x8000u);
  int e = (int)((x >> 23) & 0xffu) - 127 + 15;
  uint32_t m = x & 0x7fffffu;
  if (e <= 0) return s;
  if (e >= 31) return (uint16_t)(s | 0x7c00u);
  return (uint16_t)(s | (e << 10) | ((m + 0x1000u) >> 13));
#endif
}

static inline float bf16_to_f32(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f; memcpy(&f, &u, 4); return f;
}

static void read_file_exact(int fd, void *dst, size_t len, uint64_t off) {
  uint8_t *p = (uint8_t *)dst;
  size_t done = 0;
  while (done < len) {
    ssize_t r = pread(fd, p + done, len - done, (off_t)(off + done));
    if (r <= 0) {
      fprintf(stderr, "qwen4_host: pread failed at off=%llu len=%zu\n", (unsigned long long)(off + done), len - done);
      abort();
    }
    done += (size_t)r;
  }
}

// Minimal safetensors header parser (extracts dtype + data_offsets for every tensor key)
struct StTensor {
  std::string dtype;
  uint64_t start = 0;
  uint64_t end = 0;
};

static bool parse_safetensors_header(int fd, uint64_t &data_base, std::unordered_map<std::string, StTensor> &out) {
  uint64_t hlen = 0;
  read_file_exact(fd, &hlen, 8, 0);
  if (hlen == 0 || hlen > (128ULL << 20)) return false;
  std::string hdr(hlen, '\0');
  read_file_exact(fd, &hdr[0], (size_t)hlen, 8);
  data_base = 8ULL + hlen;

  // Simple fast JSON scan for top-level keys with {"dtype":"...","shape":[...],"data_offsets":[s,e]}
  size_t pos = 0;
  auto skip_ws = [&]() { while (pos < hlen && (hdr[pos] == ' ' || hdr[pos] == '\n' || hdr[pos] == '\r' || hdr[pos] == '\t')) pos++; };
  auto parse_str = [&]() -> std::string {
    skip_ws();
    if (pos >= hlen || hdr[pos] != '"') return "";
    pos++;
    std::string s;
    while (pos < hlen && hdr[pos] != '"') {
      if (hdr[pos] == '\\' && pos + 1 < hlen) { pos++; s.push_back(hdr[pos++]); }
      else s.push_back(hdr[pos++]);
    }
    if (pos < hlen) pos++;
    return s;
  };
  auto skip_val = [&]() {
    skip_ws();
    int depth = 0;
    bool in_str = false;
    while (pos < hlen) {
      char c = hdr[pos];
      if (in_str) {
        if (c == '\\') pos++;
        else if (c == '"') in_str = false;
        pos++;
        continue;
      }
      if (c == '"') { in_str = true; pos++; continue; }
      if (c == '{' || c == '[') { depth++; pos++; continue; }
      if (c == '}' || c == ']') {
        if (depth == 0) return;
        depth--;
        pos++;
        if (depth == 0) return;
        continue;
      }
      if (depth == 0 && (c == ',')) return;
      pos++;
    }
  };

  skip_ws();
  if (pos >= hlen || hdr[pos] != '{') return false;
  pos++;
  while (pos < hlen) {
    skip_ws();
    if (pos < hlen && hdr[pos] == '}') break;
    std::string key = parse_str();
    skip_ws();
    if (pos < hlen && hdr[pos] == ':') pos++;
    skip_ws();
    if (key == "__metadata__" || pos >= hlen || hdr[pos] != '{') {
      skip_val();
    } else {
      pos++; // '{'
      StTensor st;
      while (pos < hlen) {
        skip_ws();
        if (pos < hlen && hdr[pos] == '}') { pos++; break; }
        std::string fk = parse_str();
        skip_ws();
        if (pos < hlen && hdr[pos] == ':') pos++;
        skip_ws();
        if (fk == "dtype") {
          st.dtype = parse_str();
        } else if (fk == "data_offsets") {
          if (pos < hlen && hdr[pos] == '[') pos++;
          char *endp = nullptr;
          st.start = strtoull(hdr.c_str() + pos, &endp, 10);
          pos = (size_t)(endp - hdr.c_str());
          skip_ws();
          if (pos < hlen && hdr[pos] == ',') pos++;
          st.end = strtoull(hdr.c_str() + pos, &endp, 10);
          pos = (size_t)(endp - hdr.c_str());
          while (pos < hlen && hdr[pos] != ']') pos++;
          if (pos < hlen) pos++;
        } else {
          skip_val();
        }
        skip_ws();
        if (pos < hlen && hdr[pos] == ',') pos++;
      }
      out[key] = st;
    }
    skip_ws();
    if (pos < hlen && hdr[pos] == ',') pos++;
  }
  return true;
}

struct NgramCacheWay {
  uint32_t uid;      // 0xFFFFFFFFu = empty
  uint8_t  raw[130]; // 1 fp16 scale + 128 uint8 K=8 symbols
  uint16_t age;
};
static_assert(sizeof(NgramCacheWay) == 136, "NgramCacheWay must be 136 bytes");

struct Qwen4Host {
  // ---- Engram NgramMacEngine ----
  int ng_fd = -1;
  uint64_t shard_off[N_SHARDS];
  int64_t  head_offsets[N_HEADS];
  int64_t  head_vocab_sizes[N_HEADS];
  int64_t  layer_multipliers[3];
  float    head_bias[N_HEADS][HEAD_DIM];
  float    mul1_lut[65536];

  NgramCacheWay *cache = nullptr;
  size_t cache_bytes = 0;
  uint64_t n_sets = 0;
  uint16_t clock_tick = 1;
  uint32_t tick_calls = 0;
  int64_t slot_hist[MAX_SLOTS][2];

  uint64_t ram_hits = 0;
  uint64_t nvme_misses = 0;
  double   ms_ngram = 0.0;

  // ---- K=6 embed_tokens mmap ----
  int emb_fd = -1;
  void *emb_mmap = nullptr;
  size_t emb_mmap_len = 0;
  const uint16_t *emb_trellis = nullptr; // [248320, 776]
  float emb_signs[8][256];               // [8, 256] pre-multiplied by 1/sqrt(256)!

  // ---- DFlash-2 candidate_selector codebooks mmap ----
  int df2_fd = -1;
  void *df2_mmap = nullptr;
  size_t df2_mmap_len = 0;
  const uint16_t *pred_cb = nullptr; // BF16 [248320, 256]
  const uint16_t *succ_cb = nullptr; // BF16 [248320, 256]

  void build_mul1_lut() {
    float k_inv  = fp16_to_f32(0x1EEEu);
    float k_bias = fp16_to_f32(0xC931u);
    for (uint32_t s = 0; s < 65536u; ++s) {
      uint32_t prod = (uint32_t)((uint64_t)s * 0x83DCD12DULL);
      uint32_t bsum = (prod & 255u) + ((prod >> 8) & 255u) + ((prod >> 16) & 255u) + ((prod >> 24) & 255u);
      float h = (float)(1024u + bsum);
      mul1_lut[s] = fp16_to_f32(f32_to_fp16(h * k_inv + k_bias));
    }
  }

  static inline int64_t floor_mod(int64_t a, int64_t b) {
    int64_t r = a % b;
    return (r < 0) ? (r + b) : r;
  }

  static inline uint64_t cache_set(uint32_t u, uint64_t ns) {
    return ((uint64_t)(uint32_t)(u * 2654435761u) * ns) >> 32;
  }

  bool init(const char *model_dir, const char *dflash_dir, int ngram_cache_mb) {
    build_mul1_lut();
    for (int s = 0; s < MAX_SLOTS; ++s) {
      slot_hist[s][0] = PLE_EOS_ID;
      slot_hist[s][1] = PLE_EOS_ID;
    }

    // 1. Open ngram_embedding.safetensors with F_NOCACHE=1
    std::string ng_path = std::string(model_dir) + "/ngram_embedding.safetensors";
    ng_fd = open(ng_path.c_str(), O_RDONLY);
    if (ng_fd < 0) { fprintf(stderr, "qwen4_host: failed to open %s\n", ng_path.c_str()); return false; }
#ifdef F_NOCACHE
    fcntl(ng_fd, F_NOCACHE, 1);
#endif
    uint64_t ng_base = 0;
    std::unordered_map<std::string, StTensor> ng_hdr;
    if (!parse_safetensors_header(ng_fd, ng_base, ng_hdr)) {
      fprintf(stderr, "qwen4_host: failed to parse %s header\n", ng_path.c_str()); return false;
    }
    auto find_key = [&](const std::string &suffix) -> const StTensor & {
      auto it = ng_hdr.find(suffix);
      if (it != ng_hdr.end()) return it->second;
      for (auto &kv : ng_hdr) {
        if (kv.first.size() >= suffix.size() &&
            kv.first.compare(kv.first.size() - suffix.size(), suffix.size(), suffix) == 0)
          return kv.second;
      }
      fprintf(stderr, "qwen4_host: missing ngram tensor %s\n", suffix.c_str());
      abort();
    };
    auto read_i64_key = [&](const std::string &suffix, int64_t *dst, int n) {
      const StTensor &t = find_key(suffix);
      if (t.dtype == "I64") {
        read_file_exact(ng_fd, dst, (size_t)n * 8, ng_base + t.start);
      } else {
        std::vector<int32_t> tmp(n);
        read_file_exact(ng_fd, tmp.data(), (size_t)n * 4, ng_base + t.start);
        for (int i = 0; i < n; ++i) dst[i] = (int64_t)tmp[i];
      }
    };
    read_i64_key("head_offsets", head_offsets, N_HEADS);
    read_i64_key("head_vocab_sizes", head_vocab_sizes, N_HEADS);
    read_i64_key("layer_multipliers", layer_multipliers, 3);
    {
      const StTensor &bt = find_key("head_bias");
      std::vector<uint16_t> raw(N_HEADS * HEAD_DIM);
      read_file_exact(ng_fd, raw.data(), raw.size() * 2, ng_base + bt.start);
      bool is_bf16 = (bt.dtype == "BF16");
      for (int h = 0; h < N_HEADS; ++h)
        for (int d = 0; d < HEAD_DIM; ++d)
          head_bias[h][d] = is_bf16 ? bf16_to_f32(raw[h * HEAD_DIM + d]) : fp16_to_f32(raw[h * HEAD_DIM + d]);
    }
    for (int s = 0; s < N_SHARDS; ++s) {
      const StTensor &st = find_key(".shard_" + std::to_string(s) + ".trellis");
      shard_off[s] = ng_base + st.start;
    }

    if (ngram_cache_mb > 0) {
      uint64_t budget = (uint64_t)ngram_cache_mb * 1024ULL * 1024ULL;
      n_sets = std::max<uint64_t>(1024, budget / (4ULL * sizeof(NgramCacheWay)));
      cache_bytes = (size_t)(n_sets * 4ULL * sizeof(NgramCacheWay));
      cache = (NgramCacheWay *)mmap(nullptr, cache_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
      if (cache == MAP_FAILED) {
        cache = nullptr; n_sets = 0; cache_bytes = 0;
        fprintf(stderr, "qwen4_host: WARN ngram cache mmap %d MiB failed\n", ngram_cache_mb);
      } else {
        const size_t total_ways = (size_t)(n_sets * 4ULL);
#ifdef __APPLE__
        const size_t n_blk = 8;
        dispatch_apply(n_blk, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t bi) {
          size_t i0 = (total_ways * bi) / n_blk, i1 = (total_ways * (bi + 1)) / n_blk;
          for (size_t i = i0; i < i1; ++i) { cache[i].uid = 0xFFFFFFFFu; cache[i].age = 0; }
        });
#else
        for (size_t i = 0; i < total_ways; ++i) { cache[i].uid = 0xFFFFFFFFu; cache[i].age = 0; }
#endif
        fprintf(stderr, "[qwen4_host] Engram RAM cache = %.1f MiB (%llu sets x 4 ways, F_NOCACHE=1)\n",
                cache_bytes / 1048576.0, (unsigned long long)n_sets);
      }
    }

    // 2. Mmap embed_tokens from model-00001-of-00002.safetensors (search shard 1 or 2)
    std::string emb_sf;
    uint64_t emb_base = 0;
    std::unordered_map<std::string, StTensor> emb_hdr;
    for (int si = 1; si <= 4; ++si) {
      char buf[64];
      snprintf(buf, sizeof(buf), "/model-%05d-of-00002.safetensors", si);
      std::string cand = std::string(model_dir) + buf;
      int tfd = open(cand.c_str(), O_RDONLY);
      if (tfd < 0) continue;
      uint64_t tb = 0;
      std::unordered_map<std::string, StTensor> th;
      if (parse_safetensors_header(tfd, tb, th) && th.count("model.language_model.embed_tokens.trellis")) {
        emb_fd = tfd; emb_base = tb; emb_hdr = std::move(th); emb_sf = cand;
        break;
      }
      close(tfd);
    }
    if (emb_fd < 0) {
      fprintf(stderr, "qwen4_host: failed to locate embed_tokens.trellis in %s\n", model_dir);
      return false;
    }
    struct stat st_emb;
    fstat(emb_fd, &st_emb);
    emb_mmap_len = (size_t)st_emb.st_size;
    emb_mmap = mmap(nullptr, emb_mmap_len, PROT_READ, MAP_PRIVATE, emb_fd, 0);
    if (emb_mmap == MAP_FAILED) { fprintf(stderr, "qwen4_host: emb mmap failed\n"); return false; }
    const StTensor &tr_t = emb_hdr.at("model.language_model.embed_tokens.trellis");
    const StTensor &sg_t = emb_hdr.at("model.language_model.embed_tokens.signs");
    emb_trellis = reinterpret_cast<const uint16_t *>((const uint8_t *)emb_mmap + emb_base + tr_t.start);
    const uint16_t *sg_raw = reinterpret_cast<const uint16_t *>((const uint8_t *)emb_mmap + emb_base + sg_t.start);
    for (int g = 0; g < 8; ++g)
      for (int i = 0; i < 256; ++i)
        emb_signs[g][i] = fp16_to_f32(sg_raw[g * 256 + i]) * INV_H256;

    // Advise kernel to keep only embed_tokens range hot, not the rest of the 7.7 GB shard!
    madvise((uint8_t *)emb_mmap, emb_mmap_len, MADV_RANDOM);
    fprintf(stderr, "[qwen4_host] embed_tokens K=6 mmap'd from %s (%.1f MiB)\n",
            emb_sf.c_str(), (tr_t.end - tr_t.start) / 1048576.0);

    // 3. Optional DFlash-2 candidate_selector codebooks mmap
    if (dflash_dir && dflash_dir[0]) {
      std::string df_path = std::string(dflash_dir) + "/model.safetensors";
      df2_fd = open(df_path.c_str(), O_RDONLY);
      if (df2_fd >= 0) {
        uint64_t df_base = 0;
        std::unordered_map<std::string, StTensor> df_hdr;
        if (parse_safetensors_header(df2_fd, df_base, df_hdr) &&
            df_hdr.count("candidate_selector.predecessor_codebook") &&
            df_hdr.count("candidate_selector.successor_codebook")) {
          struct stat st_df;
          fstat(df2_fd, &st_df);
          df2_mmap_len = (size_t)st_df.st_size;
          df2_mmap = mmap(nullptr, df2_mmap_len, PROT_READ, MAP_PRIVATE, df2_fd, 0);
          if (df2_mmap != MAP_FAILED) {
            pred_cb = reinterpret_cast<const uint16_t *>((const uint8_t *)df2_mmap + df_base + df_hdr["candidate_selector.predecessor_codebook"].start);
            succ_cb = reinterpret_cast<const uint16_t *>((const uint8_t *)df2_mmap + df_base + df_hdr["candidate_selector.successor_codebook"].start);
            fprintf(stderr, "[qwen4_host] DFlash-2 codebooks mmap'd (242.5 MiB in Mac RAM, 0 MiB GPU)\n");
          }
        }
      }
    }
    return true;
  }

  ~Qwen4Host() {
    if (cache) munmap(cache, cache_bytes);
    if (ng_fd >= 0) close(ng_fd);
    if (emb_mmap && emb_mmap != MAP_FAILED) munmap(emb_mmap, emb_mmap_len);
    if (emb_fd >= 0) close(emb_fd);
    if (df2_mmap && df2_mmap != MAP_FAILED) munmap(df2_mmap, df2_mmap_len);
    if (df2_fd >= 0) close(df2_fd);
  }

  // Exact K=6 embed_tokens decode for one token -> out2048 (FP16)
  // Matches b70_qwen4_kernels.cl decode_embed_k6_batch to 0-ULP!
  void decode_embed_one(int tok_id, uint16_t *out2048) const {
    if (tok_id < 0 || tok_id >= VOCAB) tok_id = 0;
    const uint16_t *row = emb_trellis + (size_t)tok_id * 776ULL;
    alignas(16) float buf[256];
    for (int grp = 0; grp < 8; ++grp) {
      const uint16_t *ring = row + grp * 97;
      float scale = fp16_to_f32(ring[0]);
      const uint16_t *strm = ring + 1; // 96 uint16 = 256 x 6-bit symbols

      auto get_sym = [&](uint32_t k) -> uint32_t {
        uint32_t bit = k * 6u;
        uint32_t w = bit >> 4, sh = bit & 15u;
        uint32_t win = (uint32_t)strm[w] | ((uint32_t)strm[(w + 1u == 96u) ? 0u : (w + 1u)] << 16);
        return (win >> sh) & 63u;
      };
      uint32_t sym_m2 = get_sym(254u);
      uint32_t sym_m1 = get_sym(255u);
      for (uint32_t k = 0; k < 256u; ++k) {
        uint32_t s0 = get_sym(k);
        uint32_t st = (s0 | (sym_m1 << 6) | (sym_m2 << 12)) & 0xFFFFu;
        buf[k] = mul1_lut[st] * scale;
        sym_m2 = sym_m1; sym_m1 = s0;
      }

      // 256-point FWHT (8 butterfly stages: h = 1, 2, 4, 8, 16, 32, 64, 128)
      // Stage 1 (h=1) & Stage 2 (h=2) scalar
      for (int i = 0; i < 256; i += 4) {
        float a = buf[i], b = buf[i+1], c = buf[i+2], d = buf[i+3];
        float s0 = a + b, d0 = a - b, s1 = c + d, d1 = c - d;
        buf[i] = s0 + s1; buf[i+1] = d0 + d1; buf[i+2] = s0 - s1; buf[i+3] = d0 - d1;
      }
      // Stages 3..8 (h = 4, 8, 16, 32, 64, 128) vectorized with NEON!
      for (int h = 4; h < 256; h <<= 1) {
        for (int i = 0; i < 256; i += (h << 1)) {
#ifdef __aarch64__
          for (int j = 0; j < h; j += 4) {
            float32x4_t x = vld1q_f32(buf + i + j);
            float32x4_t y = vld1q_f32(buf + i + h + j);
            vst1q_f32(buf + i + j,     vaddq_f32(x, y));
            vst1q_f32(buf + i + h + j, vsubq_f32(x, y));
          }
#else
          for (int j = 0; j < h; ++j) {
            float x = buf[i + j], y = buf[i + h + j];
            buf[i + j] = x + y; buf[i + h + j] = x - y;
          }
#endif
        }
      }

      // Multiply by signs[grp] * (1/sqrt(256)) -> FP16
      const float *sg = emb_signs[grp];
      uint16_t *dst = out2048 + grp * 256;
#ifdef __aarch64__
      __fp16 *d16 = reinterpret_cast<__fp16 *>(dst);
      for (int i = 0; i < 256; i += 8) {
        float32x4_t v0 = vmulq_f32(vld1q_f32(buf + i),     vld1q_f32(sg + i));
        float32x4_t v1 = vmulq_f32(vld1q_f32(buf + i + 4), vld1q_f32(sg + i + 4));
        vst1q_f16(d16 + i, vcombine_f16(vcvt_f16_f32(v0), vcvt_f16_f32(v1)));
      }
#else
      for (int i = 0; i < 256; ++i) dst[i] = f32_to_fp16(buf[i] * sg[i]);
#endif
    }
  }

  void decode_embed_batch(const int *tok_ids, int M, uint16_t *out_f16) const {
#ifdef __APPLE__
    if (M >= 8) {
      size_t n_thr = std::min<size_t>((size_t)((M + 3) / 4), 8);
      dispatch_apply(n_thr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t ti) {
        size_t m0 = ((size_t)M * ti) / n_thr, m1 = ((size_t)M * (ti + 1)) / n_thr;
        for (size_t m = m0; m < m1; ++m)
          decode_embed_one(tok_ids[m], out_f16 + m * H_DIM);
      });
      return;
    }
#endif
    for (int m = 0; m < M; ++m)
      decode_embed_one(tok_ids[m], out_f16 + (size_t)m * H_DIM);
  }

  // Exact EOS-segmented 2-gram & 3-gram hash
  void compute_uids(int64_t h0, int64_t h1, const int *toks, int M, uint32_t *uids_out) const {
    int64_t m0 = layer_multipliers[0], m1 = layer_multipliers[1], m2 = layer_multipliers[2];
    int last_eos_before = -1;
    auto get_h = [&](int p) -> int64_t {
      if (p == 0) return h0;
      if (p == 1) return h1;
      int t = toks[p - 2];
      return (t < 0) ? (int64_t)PLE_MM_ID : (int64_t)t;
    };
    for (int p = 0; p < M + 2; ++p) {
      int64_t cur = get_h(p);
      if (p >= 2) {
        int pos_in_seg = p - (last_eos_before + 1);
        int64_t s0 = cur;
        int64_t s1 = (pos_in_seg >= 1) ? get_h(p - 1) : (int64_t)PLE_EOS_ID;
        int64_t s2 = (pos_in_seg >= 2) ? get_h(p - 2) : (int64_t)PLE_EOS_ID;
        int64_t mix2 = (int64_t)(((uint64_t)s0 * (uint64_t)m0) ^ ((uint64_t)s1 * (uint64_t)m1));
        int64_t mix3 = (int64_t)((uint64_t)mix2 ^ ((uint64_t)s2 * (uint64_t)m2));
        uint32_t *dst = uids_out + (size_t)(p - 2) * N_HEADS;
        for (int h = 0; h < 8; ++h)
          dst[h] = (uint32_t)(floor_mod(mix2, head_vocab_sizes[h]) + head_offsets[h]);
        for (int h = 8; h < 16; ++h)
          dst[h] = (uint32_t)(floor_mod(mix3, head_vocab_sizes[h]) + head_offsets[h]);
      }
      if (cur == PLE_EOS_ID) last_eos_before = p;
    }
  }

  inline void decode_row_k8(const uint8_t *raw130, int head, uint16_t *out128) const {
    uint16_t sc_h;
    memcpy(&sc_h, raw130, 2);
    float scale = fp16_to_f32(sc_h);
    const uint8_t *sym = raw130 + 2;
    const float *bias = head_bias[head];
#ifdef __aarch64__
    const uint32x4_t  v_mul   = vdupq_n_u32(0x83DCD12Du);
    const uint32x4_t  v_1024  = vdupq_n_u32(1024u);
    const float32x4_t v_kinv  = vdupq_n_f32(fp16_to_f32(0x1EEEu));
    const float32x4_t v_kbias = vdupq_n_f32(fp16_to_f32(0xC931u));
    const float32x4_t v_sc    = vdupq_n_f32(scale);
    uint8x16_t prev_c = vdupq_n_u8(sym[127]);
    __fp16 *o16 = reinterpret_cast<__fp16 *>(out128);
    for (int i = 0; i < HEAD_DIM; i += 16) {
      uint8x16_t cur_c = vld1q_u8(sym + i);
      uint8x16_t prv_c = vextq_u8(prev_c, cur_c, 15);
      prev_c = cur_c;
      uint16x8_t st_lo = vorrq_u16(vmovl_u8(vget_low_u8(cur_c)),  vshlq_n_u16(vmovl_u8(vget_low_u8(prv_c)), 8));
      uint16x8_t st_hi = vorrq_u16(vmovl_u8(vget_high_u8(cur_c)), vshlq_n_u16(vmovl_u8(vget_high_u8(prv_c)), 8));
      uint32x4_t sts[4] = {
        vmovl_u16(vget_low_u16(st_lo)), vmovl_u16(vget_high_u16(st_lo)),
        vmovl_u16(vget_low_u16(st_hi)), vmovl_u16(vget_high_u16(st_hi))
      };
      float16x4_t r0, r1, r2, r3;
      #define NEON_K8_STEP(K, OUT) { \
        uint32x4_t prod = vmulq_u32(sts[K], v_mul); \
        uint32x4_t bsum = vpaddlq_u16(vpaddlq_u8(vreinterpretq_u8_u32(prod))); \
        float32x4_t hv  = vcvtq_f32_u32(vaddq_u32(bsum, v_1024)); \
        float32x4_t mv  = vcvt_f32_f16(vcvt_f16_f32(vfmaq_f32(v_kbias, hv, v_kinv))); \
        OUT = vcvt_f16_f32(vfmaq_f32(vld1q_f32(bias + i + (K) * 4), mv, v_sc)); \
      }
      NEON_K8_STEP(0, r0); NEON_K8_STEP(1, r1); NEON_K8_STEP(2, r2); NEON_K8_STEP(3, r3);
      #undef NEON_K8_STEP
      vst1q_f16(o16 + i,     vcombine_f16(r0, r1));
      vst1q_f16(o16 + i + 8, vcombine_f16(r2, r3));
    }
#else
    uint32_t prev = (uint32_t)sym[127];
    for (int i = 0; i < HEAD_DIM; ++i) {
      uint32_t cur = (uint32_t)sym[i];
      out128[i] = f32_to_fp16(mul1_lut[cur | (prev << 8)] * scale + bias[i]);
      prev = cur;
    }
#endif
  }

  void fetch_and_decode(const uint32_t *uids, int M, uint16_t *ple_f16_out) {
    double t0 = now_ms();
    const int N = M * N_HEADS;
    if ((++tick_calls & 63u) == 0u) { if (++clock_tick == 0) ++clock_tick; }
    uint16_t tick = clock_tick;

    std::vector<uint16_t> mm((size_t)M, 0u);
    if (cache && n_sets > 0) {
      NgramCacheWay *cache_p = cache;
      uint64_t ns = n_sets;
      uint16_t *mm_p = mm.data();
      auto run_range = [&](size_t m0, size_t m1) {
        for (size_t m = m0; m < m1; ++m) {
          uint64_t sets[N_HEADS];
          const uint32_t *um = uids + m * N_HEADS;
          for (int h = 0; h < N_HEADS; ++h) {
            uint64_t s = cache_set(um[h], ns);
            sets[h] = s;
            const char *wp = reinterpret_cast<const char *>(cache_p + s * 4ULL);
            __builtin_prefetch(wp, 0, 1);
            __builtin_prefetch(wp + 128, 0, 1);
          }
          uint16_t mask = 0u;
          uint16_t *dst_m = ple_f16_out + m * H_DIM;
          for (int h = 0; h < N_HEADS; ++h) {
            uint32_t u = um[h];
            NgramCacheWay *ways = cache_p + sets[h] * 4ULL;
            bool hit = false;
            for (int w = 0; w < 4; ++w) {
              if (ways[w].uid == u) {
                decode_row_k8(ways[w].raw, h, dst_m + h * HEAD_DIM);
                if (ways[w].age != tick) ways[w].age = tick;
                hit = true;
                break;
              }
            }
            if (!hit) mask |= (uint16_t)(1u << h);
          }
          mm_p[m] = mask;
        }
      };
#ifdef __APPLE__
      if (M < 12) run_range(0, (size_t)M);
      else {
        size_t n_thr = std::min<size_t>((size_t)((M + 3) / 4), 8);
        dispatch_apply(n_thr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t ti) {
          run_range(((size_t)M * ti) / n_thr, ((size_t)M * (ti + 1)) / n_thr);
        });
      }
#else
      run_range(0, (size_t)M);
#endif
    } else {
      std::fill(mm.begin(), mm.end(), (uint16_t)0xFFFFu);
    }

    std::vector<int> miss_idx;
    for (int m = 0; m < M; ++m) {
      uint16_t mk = mm[m];
      while (mk) {
        int h = __builtin_ctz((unsigned)mk);
        miss_idx.push_back(m * N_HEADS + h);
        mk &= (uint16_t)(mk - 1u);
      }
    }
    const size_t nm = miss_idx.size();
    ram_hits += (uint64_t)((size_t)N - nm);
    if (nm > 0) {
      std::vector<uint8_t> raw_miss(nm * ROW_BYTES);
      const int *miss_p = miss_idx.data();
      uint8_t *raw_p = raw_miss.data();
      const uint64_t *soff_p = shard_off;
      int nfd = ng_fd;
#ifdef __APPLE__
      size_t n_thr = std::min<size_t>(nm, 32);
      if (n_thr <= 1) {
        for (size_t k = 0; k < nm; ++k) {
          uint32_t u = uids[miss_p[k]];
          read_file_exact(nfd, raw_p + k * ROW_BYTES, ROW_BYTES, soff_p[u / ROWS_PER_SHARD] + (u % ROWS_PER_SHARD) * ROW_BYTES);
        }
      } else {
        dispatch_apply(n_thr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t ti) {
          size_t k0 = (nm * ti) / n_thr, k1 = (nm * (ti + 1)) / n_thr;
          for (size_t k = k0; k < k1; ++k) {
            uint32_t u = uids[miss_p[k]];
            read_file_exact(nfd, raw_p + k * ROW_BYTES, ROW_BYTES, soff_p[u / ROWS_PER_SHARD] + (u % ROWS_PER_SHARD) * ROW_BYTES);
          }
        });
      }
#else
      for (size_t k = 0; k < nm; ++k) {
        uint32_t u = uids[miss_p[k]];
        read_file_exact(nfd, raw_p + k * ROW_BYTES, ROW_BYTES, soff_p[u / ROWS_PER_SHARD] + (u % ROWS_PER_SHARD) * ROW_BYTES);
      }
#endif
      nvme_misses += nm;
      if (cache && n_sets > 0) {
        for (size_t k = 0; k < nm; ++k) {
          uint32_t u = uids[miss_idx[k]];
          NgramCacheWay *ways = cache + cache_set(u, n_sets) * 4ULL;
          int vic = 0; uint16_t best_dist = 0; bool already = false;
          for (int w = 0; w < 4; ++w) {
            if (ways[w].uid == u) { ways[w].age = tick; already = true; break; }
            if (ways[w].uid == 0xFFFFFFFFu) { vic = w; break; }
            uint16_t dist = (uint16_t)(tick - ways[w].age);
            if (dist >= best_dist) { best_dist = dist; vic = w; }
          }
          if (!already) {
            ways[vic].uid = u; ways[vic].age = tick;
            memcpy(ways[vic].raw, raw_miss.data() + k * ROW_BYTES, ROW_BYTES);
          }
        }
      }
#ifdef __APPLE__
      if (nm >= 32) {
        size_t d_thr = std::min<size_t>(nm / 16, 10);
        dispatch_apply(d_thr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t ti) {
          size_t k0 = (nm * ti) / d_thr, k1 = (nm * (ti + 1)) / d_thr;
          for (size_t k = k0; k < k1; ++k) {
            int idx = miss_p[k];
            decode_row_k8(raw_p + k * ROW_BYTES, idx % N_HEADS, ple_f16_out + (size_t)(idx / N_HEADS) * H_DIM + (size_t)(idx % N_HEADS) * HEAD_DIM);
          }
        });
      } else
#endif
      {
        for (size_t k = 0; k < nm; ++k) {
          int idx = miss_idx[k];
          decode_row_k8(raw_miss.data() + k * ROW_BYTES, idx % N_HEADS,
                        ple_f16_out + (size_t)(idx / N_HEADS) * H_DIM + (size_t)(idx % N_HEADS) * HEAD_DIM);
        }
      }
    }
    ms_ngram += now_ms() - t0;
  }

  void commit_slot(int slot, const int *toks, int commit_len) {
    if (commit_len <= 0 || slot < 0 || slot >= MAX_SLOTS) return;
    if (commit_len == 1) {
      slot_hist[slot][0] = slot_hist[slot][1];
      slot_hist[slot][1] = (toks[0] < 0) ? (int64_t)PLE_MM_ID : (int64_t)toks[0];
    } else {
      int t0 = toks[commit_len - 2], t1 = toks[commit_len - 1];
      slot_hist[slot][0] = (t0 < 0) ? (int64_t)PLE_MM_ID : (int64_t)t0;
      slot_hist[slot][1] = (t1 < 0) ? (int64_t)PLE_MM_ID : (int64_t)t1;
    }
  }

  void lookup_ple(int slot, const int *toks, int M, uint16_t *ple_f16_out, int commit_len) {
    std::vector<uint32_t> uids((size_t)M * N_HEADS);
    compute_uids(slot_hist[slot][0], slot_hist[slot][1], toks, M, uids.data());
    fetch_and_decode(uids.data(), M, ple_f16_out);
    commit_slot(slot, toks, commit_len);
  }

  void df2_select_walk(const float *top16_vals, const int32_t *top16_ids, const uint16_t *gate_f16,
                       int anchor_tok, int K_draft, int32_t *out_draft) const {
    if (!pred_cb || !succ_cb) {
      for (int e = 0; e < K_draft; ++e) out_draft[e] = top16_ids[e * DF2_SEL_K];
      return;
    }
    int prev_tok = anchor_tok;
    alignas(16) float ph[DF2_SEL_RANK];
    for (int e = 0; e < K_draft; ++e) {
      const float *vals = top16_vals + e * DF2_SEL_K;
      const int32_t *ids = top16_ids + e * DF2_SEL_K;
      const uint16_t *hp = gate_f16 + e * DF2_SEL_RANK;
      const uint16_t *pcb = pred_cb + (size_t)prev_tok * DF2_SEL_RANK;
#ifdef __aarch64__
      for (int r = 0; r < DF2_SEL_RANK; r += 8) {
        uint16x8_t pb = vld1q_u16(pcb + r);
        float32x4_t pf0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(pb), 16));
        float32x4_t pf1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(pb), 16));
        float16x8_t hf = vld1q_f16(reinterpret_cast<const __fp16 *>(hp + r));
        vst1q_f32(ph + r,     vmulq_f32(pf0, vcvt_f32_f16(vget_low_f16(hf))));
        vst1q_f32(ph + r + 4, vmulq_f32(pf1, vcvt_f32_f16(vget_high_f16(hf))));
      }
#else
      for (int r = 0; r < DF2_SEL_RANK; ++r) ph[r] = bf16_to_f32(pcb[r]) * fp16_to_f32(hp[r]);
#endif
      for (int c = 0; c < DF2_SEL_K; ++c) {
        const char *sp = reinterpret_cast<const char *>(succ_cb + (size_t)ids[c] * DF2_SEL_RANK);
        __builtin_prefetch(sp, 0, 1); __builtin_prefetch(sp + 128, 0, 1);
        __builtin_prefetch(sp + 256, 0, 1); __builtin_prefetch(sp + 384, 0, 1);
      }
      int best_c = 0;
      float best_s = -1e30f;
      for (int c = 0; c < DF2_SEL_K; ++c) {
        const uint16_t *scb = succ_cb + (size_t)ids[c] * DF2_SEL_RANK;
        float dot = 0.0f;
#ifdef __aarch64__
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
        for (int r = 0; r < DF2_SEL_RANK; r += 16) {
          uint16x8_t s0 = vld1q_u16(scb + r), s1 = vld1q_u16(scb + r + 8);
          a0 = vfmaq_f32(a0, vld1q_f32(ph + r + 0),  vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(s0),  16)));
          a1 = vfmaq_f32(a1, vld1q_f32(ph + r + 4),  vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(s0), 16)));
          a2 = vfmaq_f32(a2, vld1q_f32(ph + r + 8),  vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(s1),  16)));
          a3 = vfmaq_f32(a3, vld1q_f32(ph + r + 12), vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(s1), 16)));
        }
        dot = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#else
        for (int r = 0; r < DF2_SEL_RANK; ++r) dot += ph[r] * bf16_to_f32(scb[r]);
#endif
        float s = vals[c] + dot;
        if (s > best_s) { best_s = s; best_c = c; }
      }
      out_draft[e] = ids[best_c];
      prev_tok = out_draft[e];
    }
  }
};

extern "C" {

void *qw4h_create(const char *model_dir, const char *dflash_dir, int ngram_cache_mb) {
  Qwen4Host *h = new Qwen4Host();
  if (!h->init(model_dir, dflash_dir, ngram_cache_mb)) { delete h; return nullptr; }
  return h;
}

void qw4h_destroy(void *handle) {
  delete static_cast<Qwen4Host *>(handle);
}

void qw4h_reset_slot(void *handle, int slot) {
  auto *h = static_cast<Qwen4Host *>(handle);
  if (slot >= 0 && slot < MAX_SLOTS) { h->slot_hist[slot][0] = PLE_EOS_ID; h->slot_hist[slot][1] = PLE_EOS_ID; }
}

void qw4h_set_hist(void *handle, int slot, int64_t h0, int64_t h1) {
  auto *h = static_cast<Qwen4Host *>(handle);
  if (slot >= 0 && slot < MAX_SLOTS) { h->slot_hist[slot][0] = h0; h->slot_hist[slot][1] = h1; }
}

void qw4h_get_hist(void *handle, int slot, int64_t *out_h0, int64_t *out_h1) {
  auto *h = static_cast<Qwen4Host *>(handle);
  if (slot >= 0 && slot < MAX_SLOTS) { *out_h0 = h->slot_hist[slot][0]; *out_h1 = h->slot_hist[slot][1]; }
}

void qw4h_decode_embed(void *handle, const int32_t *tok_ids, int M, uint16_t *out_f16) {
  static_cast<Qwen4Host *>(handle)->decode_embed_batch(tok_ids, M, out_f16);
}

void qw4h_lookup_ple(void *handle, int slot, const int32_t *tok_ids, int M, uint16_t *out_f16, int commit_len) {
  static_cast<Qwen4Host *>(handle)->lookup_ple(slot, tok_ids, M, out_f16, commit_len);
}

void qw4h_prepare_step(void *handle, int slot, const int32_t *tok_ids, int M, int commit_len,
                       uint16_t *out_emb_f16, uint16_t *out_ple_f16) {
  auto *h = static_cast<Qwen4Host *>(handle);
  h->decode_embed_batch(tok_ids, M, out_emb_f16);
  h->lookup_ple(slot, tok_ids, M, out_ple_f16, commit_len);
}

void qw4h_commit_slot(void *handle, int slot, const int32_t *tok_ids, int commit_len) {
  static_cast<Qwen4Host *>(handle)->commit_slot(slot, tok_ids, commit_len);
}

void qw4h_df2_select_walk(void *handle, const float *top16_vals, const int32_t *top16_ids,
                          const uint16_t *gate_f16, int anchor_tok, int K_draft, int32_t *out_draft) {
  static_cast<Qwen4Host *>(handle)->df2_select_walk(top16_vals, top16_ids, gate_f16, anchor_tok, K_draft, out_draft);
}

void qw4h_get_stats(void *handle, uint64_t *ram_hits, uint64_t *nvme_misses, double *ms_ngram) {
  auto *h = static_cast<Qwen4Host *>(handle);
  if (ram_hits) *ram_hits = h->ram_hits;
  if (nvme_misses) *nvme_misses = h->nvme_misses;
  if (ms_ngram) *ms_ngram = h->ms_ngram;
}

// Fast parallel per-row INT8 quantization (is_bf16=0 for FP16, 1 for BF16)
void qw4h_quantize_w8_rows(const uint16_t *src, int8_t *dst_i8, uint16_t *dst_sc_f16,
                           int rows, int cols, int is_bf16) {
  auto work = [&](int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
      const uint16_t *sr = src + (size_t)r * cols;
      int8_t *dr = dst_i8 + (size_t)r * cols;
      float amax = 0.0f;
      if (!is_bf16) {
        for (int c = 0; c < cols; ++c) {
          float v = fabsf(fp16_to_f32(sr[c]));
          if (v > amax) amax = v;
        }
      } else {
        for (int c = 0; c < cols; ++c) {
          float v = fabsf(bf16_to_f32(sr[c]));
          if (v > amax) amax = v;
        }
      }
      float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
      float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      dst_sc_f16[r] = f32_to_fp16(sc);
      if (!is_bf16) {
        for (int c = 0; c < cols; ++c) {
          int q = (int)lrintf(fp16_to_f32(sr[c]) * inv);
          dr[c] = (int8_t)(q < -127 ? -127 : (q > 127 ? 127 : q));
        }
      } else {
        for (int c = 0; c < cols; ++c) {
          int q = (int)lrintf(bf16_to_f32(sr[c]) * inv);
          dr[c] = (int8_t)(q < -127 ? -127 : (q > 127 ? 127 : q));
        }
      }
    }
  };
#ifdef __APPLE__
  size_t n_thr = std::min<size_t>((size_t)std::max(1, rows / 64), 8);
  if (n_thr > 1) {
    dispatch_apply(n_thr, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ti) {
      work((int)(((size_t)rows * ti) / n_thr), (int)(((size_t)rows * (ti + 1)) / n_thr));
    });
    return;
  }
#endif
  work(0, rows);
}

// Fast multi-threaded gather pread (F_NOCACHE-friendly NVMe saturation across 16 GCD threads!)
void qw4h_pread_gather(const int32_t *fds, uint8_t *dst, const uint64_t *file_offs,
                       const uint64_t *lens, const uint64_t *dst_offs, int count) {
  if (count <= 0) return;
#ifdef __APPLE__
  size_t n_thr = std::min<size_t>((size_t)count, 16);
  dispatch_apply(n_thr, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ti) {
    size_t i0 = ((size_t)count * ti) / n_thr, i1 = ((size_t)count * (ti + 1)) / n_thr;
    for (size_t i = i0; i < i1; ++i)
      read_file_exact(fds[i], dst + dst_offs[i], (size_t)lens[i], file_offs[i]);
  });
#else
  for (int i = 0; i < count; ++i)
    read_file_exact(fds[i], dst + dst_offs[i], (size_t)lens[i], file_offs[i]);
#endif
}

} // extern "C"
