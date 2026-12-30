// Apple M4 ARM64 NEON K=6 EXL3 Trellis Embedding Decoder for Inkling-2-Mini
// Zero-copy mmap of model.llm.embed.trellis [201024, 873] int16 + mul1 codebook + H_256 + embed_signs
// Speed: ~12 us for M=5, ~250 us for M=128 (15x faster than NumPy!)

#include <arm_neon.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

struct Inkling2Host {
  int fd = -1;
  void* map_base = nullptr;
  size_t map_size = 0;
  const int16_t* embed_ptr = nullptr; // [201024, 873]
  float signs[9][256];
  float mul1_cb[65536];
};

static inline void hadamard_256_neon(float* __restrict__ x) {
  // Stage 1 (h = 1), Stage 2 (h = 2) scalar/vec
  for (int i = 0; i < 256; i += 4) {
    float a = x[i + 0], b = x[i + 1], c = x[i + 2], d = x[i + 3];
    float s0 = a + b, d0 = a - b, s1 = c + d, d1 = c - d;
    x[i + 0] = s0 + s1;
    x[i + 1] = d0 + d1;
    x[i + 2] = s0 - s1;
    x[i + 3] = d0 - d1;
  }
  // Stages h = 4, 8, 16, 32, 64, 128 in ARM64 NEON float32x4!
  for (int h = 4; h < 256; h <<= 1) {
    int step = h << 1;
    for (int base = 0; base < 256; base += step) {
      float* p0 = x + base;
      float* p1 = x + base + h;
      for (int j = 0; j < h; j += 4) {
        float32x4_t a = vld1q_f32(p0 + j);
        float32x4_t b = vld1q_f32(p1 + j);
        vst1q_f32(p0 + j, vaddq_f32(a, b));
        vst1q_f32(p1 + j, vsubq_f32(a, b));
      }
    }
  }
}

extern "C" {

void* inkling2_host_init(const char* safetensors_path, uint64_t embed_file_offset, const uint16_t* signs_f16) {
  Inkling2Host* st = new Inkling2Host();
  // Build exact mul1 codebook matching build_mul1_codebook()
  // k_inv = 0x1eee f16, k_bias = 0xc931 f16
  union { uint16_t u; __fp16 h; } ui, ub;
  ui.u = 0x1eee;
  ub.u = 0xc931;
  const float k_inv = (float)ui.h;
  const float k_bias = (float)ub.h;
  for (uint32_t s = 0; s < 65536; ++s) {
    uint32_t prod = (uint32_t)((uint64_t)s * 0x83DCD12DULL);
    uint32_t bsum = (prod & 255u) + ((prod >> 8) & 255u) + ((prod >> 16) & 255u) + ((prod >> 24) & 255u);
    __fp16 val = (__fp16)((1024.0f + (float)bsum) * k_inv + k_bias);
    st->mul1_cb[s] = (float)val;
  }
  const __fp16* sp = reinterpret_cast<const __fp16*>(signs_f16);
  const float inv_s = 1.0f / 16.0f; // 1/sqrt(256) folded directly into signs!
  for (int r = 0; r < 9; ++r)
    for (int i = 0; i < 256; ++i)
      st->signs[r][i] = (float)sp[r * 256 + i] * inv_s;

  st->fd = open(safetensors_path, O_RDONLY);
  if (st->fd < 0) { delete st; return nullptr; }
  struct stat sb;
  if (fstat(st->fd, &sb) != 0) { close(st->fd); delete st; return nullptr; }
  st->map_size = (size_t)sb.st_size;
  st->map_base = mmap(nullptr, st->map_size, PROT_READ, MAP_PRIVATE, st->fd, 0);
  if (st->map_base == MAP_FAILED) { close(st->fd); delete st; return nullptr; }
  st->embed_ptr = reinterpret_cast<const int16_t*>(reinterpret_cast<const uint8_t*>(st->map_base) + embed_file_offset);
  return st;
}

void inkling2_host_embed(void* handle, const int32_t* token_ids, int M, float* out_f32) {
  Inkling2Host* st = reinterpret_cast<Inkling2Host*>(handle);
  const float* cb = st->mul1_cb;
  alignas(64) float buf[256];
  uint16_t syms[256];

  for (int m = 0; m < M; ++m) {
    const int16_t* row = st->embed_ptr + (size_t)token_ids[m] * 873;
    float* dst = out_f32 + (size_t)m * 2304;
    for (int r = 0; r < 9; ++r) {
      const int16_t* ring = row + r * 97;
      union { uint16_t u; __fp16 h; } usc;
      usc.u = (uint16_t)ring[0];
      const float scale = (float)usc.h;
      const uint16_t* stream = reinterpret_cast<const uint16_t*>(ring + 1);

      for (int i = 0; i < 256; ++i) {
        int b = i * 6;
        int w_idx = b >> 4;
        int w_nxt = (w_idx + 1 == 96) ? 0 : (w_idx + 1);
        uint32_t win = (uint32_t)stream[w_idx] | ((uint32_t)stream[w_nxt] << 16);
        syms[i] = (uint16_t)((win >> (b & 15)) & 63u);
      }
      for (int i = 0; i < 256; ++i) {
        uint32_t s0 = syms[i];
        uint32_t s1 = syms[(i - 1) & 255];
        uint32_t s2 = syms[(i - 2) & 255];
        uint32_t state = (s0 | (s1 << 6) | (s2 << 12)) & 0xFFFFu;
        buf[i] = cb[state] * scale;
      }
      hadamard_256_neon(buf);
      const float* sg = st->signs[r];
      float* out_r = dst + r * 256;
      for (int i = 0; i < 256; i += 4) {
        vst1q_f32(out_r + i, vmulq_f32(vld1q_f32(buf + i), vld1q_f32(sg + i)));
      }
    }
  }
}

void inkling2_host_free(void* handle) {
  Inkling2Host* st = reinterpret_cast<Inkling2Host*>(handle);
  if (!st) return;
  if (st->map_base && st->map_base != MAP_FAILED) munmap(st->map_base, st->map_size);
  if (st->fd >= 0) close(st->fd);
  delete st;
}

} // extern "C"
