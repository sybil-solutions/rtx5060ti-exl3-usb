#!/usr/bin/env python3
"""
run_qwen4.py - 100%-Resident Qwen4-35B-A3B (EXL3 3.17bpw) + DFlash-2 (BLK=8) +
Mac mini M4 NEON Engram + 200K Q4/K3V2 Sparse QSA on single RTX 5060 Ti 16GB USB4.
"""
import argparse, ctypes, fcntl, json, math, os, struct, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import tokenizers
import tinygrad
import tinygrad.runtime.ops_nv as onv
import tgcu

MODEL_DIR = Path.home() / "models/qwen4-35b-a3b-exl3-3.17bpw"
DFLASH_DIR = Path.home() / "models/qwen4-35b-a3b-dflash2"
_HERE = Path(__file__).resolve().parent
CUBIN_DIR = (_HERE / "cubins") if (_HERE / "cubins/qwen4_ops_sm120.cubin").exists() else (Path.home() / "b5060")
HOST_DYLIB = (_HERE / "host/libqwen4_host.dylib") if (_HERE / "host/libqwen4_host.dylib").exists() else (Path.home() / "b5060/libqwen4_host.dylib")

def align256(n: int) -> int:
  return (n + 255) & ~255

def blk4_bytes(bits: int) -> int:
  return 4 * 8 * bits * 4 + 4 * 8 * 2  # 576B (4b), 448B (3b), 320B (2b)

def exl3_smem_bytes(tn: int, bits: int, half_k: bool = False) -> int:
  stages = 3 if (tn == 128 or bits <= 4) else 2
  tile_u16 = 16 * bits + (8 if half_k else 0)
  sh_a = 2 * 16 * 128 * 2
  sh_b = stages * 4 * (tn // 16) * (tile_u16 // 8) * 16
  epi = 16 * tn * 4
  return max(sh_a + sh_b, epi)

class SafetensorStore:
  def __init__(self, model_dir: Path, single_file: Path | None = None):
    self.files, self.headers, self.data_off = {}, {}, {}
    F_NOCACHE = 48  # macOS: keep 14.4 GiB shards out of 16 GiB UBC page cache!
    if single_file is not None:
      f = open(single_file, "rb", buffering=0)
      try: fcntl.fcntl(f.fileno(), F_NOCACHE, 1)
      except Exception: pass
      n = struct.unpack("<Q", f.read(8))[0]
      hdr = json.loads(f.read(n))
      self.files[single_file.name] = f
      self.headers[single_file.name] = hdr
      self.data_off[single_file.name] = 8 + n
      self.weight_map = {k: single_file.name for k in hdr if k != "__metadata__"}
    else:
      idx = json.loads((model_dir / "model.safetensors.index.json").read_text())
      self.weight_map = idx["weight_map"]
      for fn in sorted(set(self.weight_map.values())):
        p = model_dir / fn
        if not p.exists(): continue
        f = open(p, "rb", buffering=0)
        try: fcntl.fcntl(f.fileno(), F_NOCACHE, 1)
        except Exception: pass
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        self.files[fn], self.headers[fn], self.data_off[fn] = f, hdr, 8 + n

  def has(self, key: str) -> bool:
    return key in self.weight_map and self.weight_map[key] in self.files

  def info(self, key: str):
    fn = self.weight_map[key]
    return fn, self.headers[fn][key]

  def read_bytes(self, key: str):
    fn, meta = self.info(key)
    f = self.files[fn]
    s, e = meta["data_offsets"]
    return os.pread(f.fileno(), e - s, self.data_off[fn] + s), meta["dtype"], meta["shape"]

  def read_into(self, key: str, dst: memoryview):
    fn, meta = self.info(key)
    f = self.files[fn]
    s, e = meta["data_offsets"]
    raw = os.pread(f.fileno(), e - s, self.data_off[fn] + s)
    dst[:] = raw

  def close(self):
    for f in self.files.values():
      try: f.close()
      except Exception: pass
    self.files.clear()

class HostBridge:
  def __init__(self, model_dir: Path, dflash_dir: Path | None, ngram_cache_mb: int = 2048):
    lib = ctypes.CDLL(str(HOST_DYLIB))
    lib.qw4h_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    lib.qw4h_create.restype  = ctypes.c_void_p
    lib.qw4h_destroy.argtypes = [ctypes.c_void_p]
    lib.qw4h_reset_slot.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.qw4h_set_hist.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_int64]
    lib.qw4h_get_hist.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64)]
    lib.qw4h_decode_embed.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_void_p]
    lib.qw4h_lookup_ple.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    lib.qw4h_prepare_step.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.qw4h_commit_slot.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.c_int]
    lib.qw4h_df2_select_walk.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.qw4h_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_double)]
    lib.qw4h_quantize_w8_rows.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.qw4h_pread_gather.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    self.lib = lib
    df_p = str(dflash_dir).encode() if (dflash_dir is not None and dflash_dir.exists()) else b""
    self.h = lib.qw4h_create(str(model_dir).encode(), df_p, int(ngram_cache_mb))
    assert self.h, "qw4h_create failed!"

  def reset_slot(self, slot: int = 0):
    self.lib.qw4h_reset_slot(self.h, slot)

  def get_hist(self, slot: int = 0) -> tuple[int, int]:
    h0, h1 = ctypes.c_int64(), ctypes.c_int64()
    self.lib.qw4h_get_hist(self.h, slot, ctypes.byref(h0), ctypes.byref(h1))
    return int(h0.value), int(h1.value)

  def set_hist(self, slot: int, h0: int, h1: int):
    self.lib.qw4h_set_hist(self.h, slot, h0, h1)

  def decode_embed(self, toks: np.ndarray, out_f16: np.ndarray):
    self.lib.qw4h_decode_embed(self.h, toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(toks), out_f16.ctypes.data)

  def prepare_step(self, slot: int, toks: np.ndarray, commit_len: int, out_emb: np.ndarray, out_ple: np.ndarray):
    self.lib.qw4h_prepare_step(self.h, slot, toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                               len(toks), commit_len, out_emb.ctypes.data, out_ple.ctypes.data)

  def commit_slot(self, slot: int, toks: np.ndarray, commit_len: int):
    self.lib.qw4h_commit_slot(self.h, slot, toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), commit_len)

  def df2_select(self, top_v: np.ndarray, top_i: np.ndarray, gate_f16: np.ndarray, anchor: int, k: int, out_d: np.ndarray):
    self.lib.qw4h_df2_select_walk(self.h, top_v.ctypes.data, top_i.ctypes.data, gate_f16.ctypes.data, anchor, k, out_d.ctypes.data)

  def quantize_w8(self, raw_bytes: bytes, rows: int, cols: int, is_bf16: bool) -> tuple[bytes, bytes]:
    src = np.frombuffer(raw_bytes, dtype=np.uint16)
    w_i8 = np.empty((rows, cols), dtype=np.int8)
    w_sc = np.empty((rows,), dtype=np.uint16)
    self.lib.qw4h_quantize_w8_rows(src.ctypes.data, w_i8.ctypes.data, w_sc.ctypes.data, rows, cols, 1 if is_bf16 else 0)
    return w_i8.tobytes(), w_sc.tobytes()

  def pread_gather(self, fds: np.ndarray, dst_buf: np.ndarray, file_offs: np.ndarray, lens: np.ndarray, dst_offs: np.ndarray):
    self.lib.qw4h_pread_gather(fds.ctypes.data, dst_buf.ctypes.data, file_offs.ctypes.data,
                               lens.ctypes.data, dst_offs.ctypes.data, len(fds))

  def stats(self):
    rh, nm, ms = ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_double()
    self.lib.qw4h_get_stats(self.h, ctypes.byref(rh), ctypes.byref(nm), ctypes.byref(ms))
    return int(rh.value), int(nm.value), float(ms.value)

  def close(self):
    if getattr(self, "h", None):
      self.lib.qw4h_destroy(self.h)
      self.h = None


def f16_bytes_to_bf16_bytes(raw: bytes) -> bytes:
  f32 = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
  return (f32.view(np.uint32) >> 16).astype(np.uint16).tobytes()

def bf16_bytes_to_f16_bytes(raw: bytes) -> bytes:
  u16 = np.frombuffer(raw, dtype=np.uint16)
  f32 = (u16.astype(np.uint32) << 16).view(np.float32)
  return f32.astype(np.float16).tobytes()


class Qwen4Runner:
  H = 2048
  FF = 512
  HC_M = 4
  HC_DIM = 8192
  HC_R = 256
  NL = 40
  NE = 256
  TOPK = 8
  GDN_VH = 32
  GDN_QKV = 8192
  GDN_V = 4096
  QSA_QH = 16
  QSA_KVH = 2
  QSA_HD = 256
  QSA_QG = 8192
  QSA_KV = 512
  IDX_QH = 4
  IDX_HD = 128
  IDX_QK = 640
  VOCAB = 248320
  STOP_IDS = {248044, 248046}  # <|endoftext|>, <|im_end|>

  DF2_NL = 5
  DF2_I = 6144
  DF2_QH = 16
  DF2_KVH = 2
  DF2_HD = 128
  DF2_SWA = 2048
  DF2_BLK = 8
  DF2_MASK_ID = 248077
  DF2_TAPS = {20: 0, 24: 1, 28: 2, 32: 3, 36: 4}  # capture x_mixed BEFORE these layers = AFTER [19,23,27,31,35]!
  DF2_SEL_RANK = 256
  DF2_SEL_K = 16

  def __init__(self, model_dir: Path = MODEL_DIR, dflash_dir: Path | None = DFLASH_DIR,
               kv_mode: str = "q4", max_ctx: int = 204800, ngram_cache_mb: int = 2048,
               prefill_chunk: int = 64):
    t0 = time.perf_counter()
    assert kv_mode in ("q4", "k3v2"), f"Unsupported kv_mode={kv_mode}"
    self.model_dir = Path(model_dir)
    self.dflash_dir = Path(dflash_dir) if dflash_dir is not None else None
    self.kv_mode = kv_mode
    self.max_ctx = ((max_ctx + 31) // 32) * 32
    self.max_blocks = self.max_ctx // 4
    self.prefill_chunk = prefill_chunk
    self.n_sinks = 4
    self.n_recent = 128
    self.comp_a = 0.40 if kv_mode == "q4" else 0.55

    self.tok = tokenizers.Tokenizer.from_file(str(self.model_dir / "tokenizer.json")).compile()
    self.host = HostBridge(self.model_dir, self.dflash_dir, ngram_cache_mb=ngram_cache_mb)
    self.st = SafetensorStore(self.model_dir)
    self.has_df2 = (self.dflash_dir is not None and (self.dflash_dir / "model.safetensors").exists())
    self.st_df2 = SafetensorStore(self.dflash_dir, single_file=self.dflash_dir / "model.safetensors") if self.has_df2 else None

    self.ctx = tgcu.Context()
    self.mod_ops = tgcu.Module(self.ctx, open(CUBIN_DIR / "qwen4_ops_sm120.cubin", "rb").read())
    self.mod_moe = tgcu.Module(self.ctx, open(CUBIN_DIR / "qwen4_moe_grouped_sm120.cubin", "rb").read())
    self.mod_exl3 = tgcu.Module(self.ctx, open(CUBIN_DIR / "exl3_splitk_sm120.cubin", "rb").read())
    self.mod_gemv = tgcu.Module(self.ctx, open(CUBIN_DIR / "exl3_gemv_fp32_sm120.cubin", "rb").read())

    # Resolve kernels
    op = self.mod_ops.kernels
    self.k_init_streams = op["qw4_init_streams_f16"]
    self.k_gr_norm      = op["qw4_gr_apply_rmsnorm_i8"]
    self.k_q_f32_i8     = op["qw4_quant_f32_to_i8"]
    self.k_q_f16_i8     = op["qw4_quant_f16_to_i8"]
    self.k_w8a8         = op["qw4_w8a8_gemm_tc_sm120"]
    self.k_w8a8_n16     = op["qw4_w8a8_gemm_n16_sm120"]
    self.k_w8a8_m32n32  = op["qw4_w8a8_gemm_m32n32_sm120"]
    self.k_gr_up_mix    = op["qw4_gr_up_mix_w8_tc_sm120"]
    self.k_f16_gemm     = op["qw4_f16_gemm_act"]
    self.k_rt_shg       = op["qw4_router_and_shgate_f16"]
    self.k_gdn_ab       = op["qw4_gdn_ab_f16"]
    self.k_ple_gn       = op["qw4_ple_gate_norm"]
    self.k_ple_conv     = op["qw4_ple_dilated_conv_add"]
    self.k_ple_commit   = op["qw4_ple_conv_commit_ind"]
    self.k_gdn_conv     = op["qw4_gdn_conv_silu"]
    self.k_gdn_ccommit  = op["qw4_gdn_conv_commit_ind"]
    self.k_gdn_delta    = op["qw4_gdn_delta_bf16"]
    self.k_gdn_dcommit  = op["qw4_gdn_delta_commit_bf16_ind"]
    self.k_gdn_norm     = op["qw4_gdn_rmsnorm_gate"]
    self.k_qsa_store    = op["qw4_qsa_store_q4_ind"] if kv_mode == "q4" else op["qw4_qsa_store_k3v2_ind"]
    self.k_qsa_attn     = op["qw4_qsa_attn_q4_split_ind"] if kv_mode == "q4" else op["qw4_qsa_attn_k3v2_split_ind"]
    self.k_qsa_red      = op["qw4_qsa_attn_reduce_gate"]
    self.k_idx_qk       = op["qw4_qsa_idx_qk_update_ind"]
    self.k_idx_pool     = op["qw4_qsa_idx_pool_blocks_ind"]
    self.k_idx_score    = op["qw4_qsa_idx_score_blocks_ind"]
    self.k_idx_sel      = op["qw4_qsa_idx_select_top512_ind"]
    self.k_router       = op["qw4_router_topk8_f32"]
    self.k_swiglu       = op["qw4_swiglu_f16"]
    self.k_moe_comb     = op["qw4_moe_combine_shared_f32"]
    self.k_argmax       = op["qw4_argmax_f32"]
    self.k_topk32       = op["qw4_topk32_f32"]
    self.k_zero_u32     = op["qw4_zero_u32"]
    # DFlash-2 ops
    self.k_df2_tap      = op["qw4_df2_capture_tap_f16"]
    self.k_df2_f16_f32  = op["qw4_df2_f16_to_f32"]
    self.k_df2_norm     = op["qw4_df2_rmsnorm_i8"]
    self.k_df2_cprep    = op["qw4_df2_dynconv_prep_i8"]
    self.k_df2_cfin     = op["qw4_df2_dynconv_fin_add_f32"]
    self.k_df2_qknr     = op["qw4_df2_qk_norm_rope_kv_ind"]
    self.k_df2_swa      = op["qw4_df2_swa_attn_causal_split_ind"]
    self.k_df2_swared   = op["qw4_df2_swa_reduce_i8"]
    self.k_df2_swiglu   = op["qw4_df2_swiglu_i8"]
    self.k_df2_topk16   = op["qw4_df2_topk16_f32"]
    self.k_df2_packbar1 = op["qw4_df2_pack_bar1"]

    # Resolve EXL3 MoE & Multi-M-tile Dense kernels
    self.k_moe_group = self.mod_moe.kernels["qwen4_moe_group_slots_256"]
    for nm, k in self.mod_moe.kernels.items():
      if "exl3_moe_splitk_kernel" in nm and "Li3ELb0ELb0ELi2ELi128E" in nm: self.k_moe_m1_f16 = k
      if "exl3_moe_splitk_kernel" in nm and "Li3ELb0ELb0ELi2ELi256E" in nm: self.k_moe_m1_f16_256 = k
      if "exl3_moe_splitk_kernel" in nm and "Li3ELb0ELb1ELi2ELi128E" in nm: self.k_moe_m1_f32 = k
      if "exl3_moe_splitk_kernel" in nm and "Li3ELb0ELb1ELi2ELi256E" in nm: self.k_moe_m1_f32_256 = k
      if "qwen4_moe_grouped_splitk_kernel" in nm and "Li3ELb0ELb0ELi2ELi128E" in nm: self.k_moe_grp_f16 = k
      if "qwen4_moe_grouped_splitk_kernel" in nm and "Li3ELb0ELb0ELi2ELi256E" in nm: self.k_moe_grp_f16_256 = k
      if "qwen4_moe_grouped_splitk_kernel" in nm and "Li3ELb0ELb1ELi2ELi128E" in nm: self.k_moe_grp_f32 = k
      if "qwen4_moe_grouped_splitk_kernel" in nm and "Li3ELb0ELb1ELi2ELi256E" in nm: self.k_moe_grp_f32_256 = k
      if "qwen4_dense_mtile_splitk_kernel" in nm and "Li7ELb0ELb0ELi2ELi128E" in nm: self.k_dense7_f16 = k
      if "qwen4_dense_mtile_splitk_kernel" in nm and "Li7ELb0ELb1ELi2ELi128E" in nm: self.k_dense7_f32 = k
      if "qwen4_dense_mtile_splitk_kernel" in nm and "Li7ELb0ELb1ELi2ELi256E" in nm: self.k_dense7_f32_256 = k
      if "qwen4_dense_mtile_splitk_kernel" in nm and "Li4ELb0ELb1ELi2ELi128E" in nm: self.k_dense4_f32_128 = k
      if "qwen4_dense_mtile_splitk_kernel" in nm and "Li4ELb0ELb1ELi2ELi256E" in nm: self.k_dense4_f32_256 = k
      if "qwen4_dense_m64_kernel" in nm and "Li7ELb0ELb0ELi2E" in nm: self.k_dense7_m64_f16 = k
      if "qwen4_dense_m64_kernel" in nm and "Li7ELb0ELb1ELi2E" in nm: self.k_dense7_m64_f32 = k
    # Verify all EXL3 kernels resolved cleanly BEFORE streaming 13.5 GiB weights!
    for kn in ("k_moe_m1_f16", "k_moe_m1_f16_256", "k_moe_m1_f32", "k_moe_m1_f32_256",
               "k_moe_grp_f16", "k_moe_grp_f16_256", "k_moe_grp_f32", "k_moe_grp_f32_256",
               "k_dense7_f16", "k_dense7_f32", "k_dense7_f32_256", "k_dense4_f32_128", "k_dense4_f32_256",
               "k_dense7_m64_f16", "k_dense7_m64_f32"):
      assert hasattr(self, kn), f"Missing EXL3 kernel: {kn}"

    # Load weights, KV, scratch, states
    self._load_base_weights()
    self._load_df2_weights()
    self._alloc_kv_and_state()
    self._alloc_scratch()

    # Reusable host buffers (contiguous emb+ple pair -> 1 single zero-copy ace.h2d per step!)
    M_buf = max(prefill_chunk, 128)
    self._h_ep = np.empty((2 * M_buf, self.H), dtype=np.float16)
    self._h_df2_emb = np.empty((self.DF2_BLK, self.H), dtype=np.float16)
    self._h_df2_toks = np.full(self.DF2_BLK, self.DF2_MASK_ID, dtype=np.int32)
    self._h_df2_tok1 = np.empty(1, dtype=np.int32)
    self._h_draft_out = np.empty(self.DF2_BLK - 1, dtype=np.int32)
    # Pre-upload constant MASK_ID embeddings into df2_emb[1..7] ONCE at startup!
    if self.has_df2:
      self.host.decode_embed(self._h_df2_toks, self._h_df2_emb)
      self.ctx.ace.h2d(self.s["df2_emb"], memoryview(self._h_df2_emb).cast("B"))
      self.ctx.synchronize()

    # Pre-built CUDA graphs
    self.graphs = {}
    self.pos = 0
    self.df2_ctx_len = 0
    self.reset_state()

    tot_vram = self.base_w_bytes + self.df2_w_bytes + self.kv_state_bytes + self.scratch_bytes
    print(f"[Qwen4-35B] Ready in {time.perf_counter()-t0:.1f}s | base_w={self.base_w_bytes/1073741824:.3f} GiB | "
          f"df2={self.df2_w_bytes/1048576:.1f} MiB | kv+state({kv_mode},{self.max_ctx//1024}K)={self.kv_state_bytes/1073741824:.3f} GiB | "
          f"scratch={self.scratch_bytes/1048576:.1f} MiB | TOTAL={tot_vram/1073741824:.3f} GiB", flush=True)

  # --------------------------------------------------------------------------
  # Weight Loading (32 MiB staged write_vram, C++ NEON W8A8 quantization for HC/PLE/DF2)
  # --------------------------------------------------------------------------
  def _load_base_weights(self):
    t0 = time.perf_counter()
    # Two contiguous slabs:
    #   Slab A: 40 layers of routed experts (11.397 GiB) -> single allocation!
    #   Slab B: dense 7b + lm_head 4b + W8A8 HC + PLE + router/norms/conv (~1.8 GiB)
    # First compute Slab B layout
    total_b, lay_b = 0, {}
    def res_b(tag, nb):
      nonlocal total_b
      off = total_b; total_b += align256(nb); lay_b[tag] = (off, nb); return off

    def res_exl3(tag, prefix):
      for suf in (".trellis", ".suh", ".svh"):
        _, m = self.st.info(prefix + suf)
        res_b(tag + suf, m["data_offsets"][1] - m["data_offsets"][0])

    def res_hc(tag, has_inject):
      res_b(tag + ".norm", self.HC_DIM * 2)
      res_b(tag + ".down.i8", self.HC_R * self.HC_DIM)
      res_b(tag + ".down.sc", self.HC_R * 2)
      res_b(tag + ".up.i8", self.HC_DIM * self.HC_R)
      res_b(tag + ".up.sc", self.HC_DIM * 2)
      if has_inject:
        res_b(tag + ".inject", self.HC_M * self.HC_DIM * 2)

    # PLE (Layer 1)
    res_b("ple.key.i8", self.HC_DIM * self.H); res_b("ple.key.sc", self.HC_DIM * 2)
    res_b("ple.val.i8", self.H * self.H);      res_b("ple.val.sc", self.H * 2)
    res_b("ple.norm_key", self.HC_DIM * 2)
    res_b("ple.norm_query", self.HC_DIM * 2)
    res_b("ple.norm_conv", self.HC_DIM * 2)
    res_b("ple.conv1d", self.HC_DIM * 4 * 2)

    self.layer_types = []
    for l in range(self.NL):
      lp = f"model.language_model.layers.{l}"
      is_qsa = self.st.has(f"{lp}.self_attn.q_proj.trellis")
      self.layer_types.append(is_qsa)
      res_hc(f"L{l}.ahc", True)
      res_hc(f"L{l}.mhc", True)
      if not is_qsa:
        res_exl3(f"L{l}.gdn.qkv", f"{lp}.linear_attn.in_proj_qkv")
        res_exl3(f"L{l}.gdn.z",   f"{lp}.linear_attn.in_proj_z")
        res_exl3(f"L{l}.gdn.out", f"{lp}.linear_attn.out_proj")
        res_b(f"L{l}.gdn.a", self.GDN_VH * self.H * 2)
        res_b(f"L{l}.gdn.b", self.GDN_VH * self.H * 2)
        res_b(f"L{l}.gdn.conv", self.GDN_QKV * 4 * 2)
        res_b(f"L{l}.gdn.dt", self.GDN_VH * 2)
        res_b(f"L{l}.gdn.alog", self.GDN_VH * 2)
        res_b(f"L{l}.gdn.norm", 128 * 2)
      else:
        res_exl3(f"L{l}.qsa.q",   f"{lp}.self_attn.q_proj")
        res_exl3(f"L{l}.qsa.k",   f"{lp}.self_attn.k_proj")
        res_exl3(f"L{l}.qsa.v",   f"{lp}.self_attn.v_proj")
        res_exl3(f"L{l}.qsa.o",   f"{lp}.self_attn.o_proj")
        res_exl3(f"L{l}.qsa.iqk", f"{lp}.self_attn.indexer.index_qk_proj")
        res_b(f"L{l}.qsa.qnorm", self.QSA_HD * 2)
        res_b(f"L{l}.qsa.knorm", self.QSA_HD * 2)
        res_b(f"L{l}.qsa.iqln",  self.IDX_HD * 2)
        res_b(f"L{l}.qsa.ikln",  self.IDX_HD * 2)
      res_b(f"L{l}.router", self.NE * self.H * 2)
      res_b(f"L{l}.sh_gate_w", self.H * 2)
      res_exl3(f"L{l}.sh.gate", f"{lp}.mlp.shared_expert.gate_proj")
      res_exl3(f"L{l}.sh.up",   f"{lp}.mlp.shared_expert.up_proj")
      res_exl3(f"L{l}.sh.down", f"{lp}.mlp.shared_expert.down_proj")

    res_hc("final_hc", False)
    res_exl3("lm_head", "lm_head")

    # Allocate Slab B and stream weights cleanly
    self.d_dense_w = self.ctx.malloc(total_b)
    STAGE_MAX = 32 * 1024 * 1024
    stage, stage_base = bytearray(), 0
    def flush_b():
      nonlocal stage, stage_base
      if stage:
        self.ctx.write_vram(self.d_dense_w + stage_base, bytes(stage))
        stage_base += len(stage); stage = bytearray()
    def emit_b(tag, raw: bytes):
      nonlocal stage, stage_base
      off, nb = lay_b[tag]
      assert len(raw) == nb and off == stage_base + len(stage), f"{tag}: got {len(raw)} vs {nb}, off {off} vs {stage_base+len(stage)}"
      pad = align256(nb) - nb
      if len(stage) + nb + pad > STAGE_MAX and stage: flush_b()
      if nb + pad > STAGE_MAX:
        flush_b()
        for p in range(0, nb, STAGE_MAX): self.ctx.write_vram(self.d_dense_w + off + p, raw[p:p+STAGE_MAX])
        if pad: self.ctx.write_vram(self.d_dense_w + off + nb, bytes(pad))
        stage_base = off + nb + pad
      else:
        stage.extend(raw)
        if pad: stage.extend(bytes(pad))

    def emit_exl3(tag, prefix, K, N, bits):
      for suf in (".trellis", ".suh", ".svh"):
        raw, _, _ = self.st.read_bytes(prefix + suf)
        emit_b(tag + suf, raw)
      return (self.d_dense_w + lay_b[tag + ".trellis"][0],
              self.d_dense_w + lay_b[tag + ".suh"][0],
              self.d_dense_w + lay_b[tag + ".svh"][0], K, N, bits)

    def emit_hc(tag, prefix, has_inject):
      nw, _, _ = self.st.read_bytes(f"{prefix}.hc_norm.weight")
      emit_b(tag + ".norm", nw)
      dw, dt, _ = self.st.read_bytes(f"{prefix}.input_mix_weight_down.weight")
      di8, dsc = self.host.quantize_w8(dw, self.HC_R, self.HC_DIM, dt == "BF16")
      emit_b(tag + ".down.i8", di8); emit_b(tag + ".down.sc", dsc)
      uw, ut, _ = self.st.read_bytes(f"{prefix}.input_mix_weight_up.weight")
      ui8, usc = self.host.quantize_w8(uw, self.HC_DIM, self.HC_R, ut == "BF16")
      emit_b(tag + ".up.i8", ui8); emit_b(tag + ".up.sc", usc)
      inj_va = 0
      if has_inject:
        iw, _, _ = self.st.read_bytes(f"{prefix}.block_inject_weight.weight")
        emit_b(tag + ".inject", iw)
        inj_va = self.d_dense_w + lay_b[tag + ".inject"][0]
      return {
        "norm": self.d_dense_w + lay_b[tag + ".norm"][0],
        "down_i8": self.d_dense_w + lay_b[tag + ".down.i8"][0],
        "down_sc": self.d_dense_w + lay_b[tag + ".down.sc"][0],
        "up_i8": self.d_dense_w + lay_b[tag + ".up.i8"][0],
        "up_sc": self.d_dense_w + lay_b[tag + ".up.sc"][0],
        "inject": inj_va,
      }

    # Emit PLE (Layer 1)
    ple_p = "model.language_model.layers.1.ple"
    pk, pkt, _ = self.st.read_bytes(f"{ple_p}.key_proj.weight")
    pki8, pksc = self.host.quantize_w8(pk, self.HC_DIM, self.H, pkt == "BF16")
    emit_b("ple.key.i8", pki8); emit_b("ple.key.sc", pksc)
    pv, pvt, _ = self.st.read_bytes(f"{ple_p}.value_proj.weight")
    pvi8, pvsc = self.host.quantize_w8(pv, self.H, self.H, pvt == "BF16")
    emit_b("ple.val.i8", pvi8); emit_b("ple.val.sc", pvsc)
    for nm, k in [("ple.norm_key", "norm_key"), ("ple.norm_query", "norm_query"), ("ple.norm_conv", "norm_conv")]:
      rb, dt, _ = self.st.read_bytes(f"{ple_p}.{k}.weight")
      emit_b(nm, f16_bytes_to_bf16_bytes(rb) if dt == "F16" else rb)  # kernel expects BF16!
    cw, cwt, _ = self.st.read_bytes(f"{ple_p}.conv1d.weight")
    emit_b("ple.conv1d", bf16_bytes_to_f16_bytes(cw) if cwt == "BF16" else cw)
    self.ple = {
      "key_i8": self.d_dense_w + lay_b["ple.key.i8"][0], "key_sc": self.d_dense_w + lay_b["ple.key.sc"][0],
      "val_i8": self.d_dense_w + lay_b["ple.val.i8"][0], "val_sc": self.d_dense_w + lay_b["ple.val.sc"][0],
      "norm_key": self.d_dense_w + lay_b["ple.norm_key"][0],
      "norm_query": self.d_dense_w + lay_b["ple.norm_query"][0],
      "norm_conv": self.d_dense_w + lay_b["ple.norm_conv"][0],
      "conv1d": self.d_dense_w + lay_b["ple.conv1d"][0],
    }

    self.layers = []
    qsa_idx = 0
    gdn_idx = 0
    for l in range(self.NL):
      lp = f"model.language_model.layers.{l}"
      is_qsa = self.layer_types[l]
      ld = {
        "is_qsa": is_qsa,
        "ahc": emit_hc(f"L{l}.ahc", f"{lp}.attn_hyper_connection", True),
        "mhc": emit_hc(f"L{l}.mhc", f"{lp}.mlp_hyper_connection", True),
      }
      if not is_qsa:
        ld["gdn_idx"] = gdn_idx; gdn_idx += 1
        ld["gdn_qkv"] = emit_exl3(f"L{l}.gdn.qkv", f"{lp}.linear_attn.in_proj_qkv", self.H, self.GDN_QKV, 7)
        ld["gdn_z"]   = emit_exl3(f"L{l}.gdn.z",   f"{lp}.linear_attn.in_proj_z",   self.H, self.GDN_V,   7)
        ld["gdn_out"] = emit_exl3(f"L{l}.gdn.out", f"{lp}.linear_attn.out_proj",    self.GDN_V, self.H,   7)
        for tag, suf in [("a", "in_proj_a.weight"), ("b", "in_proj_b.weight"), ("conv", "conv1d.weight"),
                         ("dt", "dt_bias"), ("alog", "A_log"), ("norm", "norm.weight")]:
          rb, dt, _ = self.st.read_bytes(f"{lp}.linear_attn.{suf}")
          if tag in ("a", "b") and dt == "BF16": rb = bf16_bytes_to_f16_bytes(rb)
          emit_b(f"L{l}.gdn.{tag}", rb)
          ld[f"gdn_{tag}"] = self.d_dense_w + lay_b[f"L{l}.gdn.{tag}"][0]
      else:
        ld["qsa_idx"] = qsa_idx; qsa_idx += 1
        ld["qsa_q"]   = emit_exl3(f"L{l}.qsa.q",   f"{lp}.self_attn.q_proj", self.H, self.QSA_QG, 7)
        ld["qsa_k"]   = emit_exl3(f"L{l}.qsa.k",   f"{lp}.self_attn.k_proj", self.H, self.QSA_KV, 7)
        ld["qsa_v"]   = emit_exl3(f"L{l}.qsa.v",   f"{lp}.self_attn.v_proj", self.H, self.QSA_KV, 7)
        ld["qsa_o"]   = emit_exl3(f"L{l}.qsa.o",   f"{lp}.self_attn.o_proj", self.QSA_QH * self.QSA_HD, self.H, 7)
        ld["qsa_iqk"] = emit_exl3(f"L{l}.qsa.iqk", f"{lp}.self_attn.indexer.index_qk_proj", self.H, self.IDX_QK, 7)
        for tag, suf in [("qnorm", "q_norm.weight"), ("knorm", "k_norm.weight"),
                         ("iqln", "indexer.q_layernorm.weight"), ("ikln", "indexer.k_layernorm.weight")]:
          rb, _, _ = self.st.read_bytes(f"{lp}.self_attn.{suf}")
          emit_b(f"L{l}.qsa.{tag}", rb)  # BF16 directly!
          ld[f"qsa_{tag}"] = self.d_dense_w + lay_b[f"L{l}.qsa.{tag}"][0]

      rt_b, rt_t, _ = self.st.read_bytes(f"{lp}.mlp.gate.weight")
      emit_b(f"L{l}.router", bf16_bytes_to_f16_bytes(rt_b) if rt_t == "BF16" else rt_b)
      ld["router"] = self.d_dense_w + lay_b[f"L{l}.router"][0]

      sg_b, sg_t, _ = self.st.read_bytes(f"{lp}.mlp.shared_expert_gate.weight")
      emit_b(f"L{l}.sh_gate_w", bf16_bytes_to_f16_bytes(sg_b) if sg_t == "BF16" else sg_b)
      ld["sh_gate_w"] = self.d_dense_w + lay_b[f"L{l}.sh_gate_w"][0]

      ld["sh_gate"] = emit_exl3(f"L{l}.sh.gate", f"{lp}.mlp.shared_expert.gate_proj", self.H, self.FF, 7)
      ld["sh_up"]   = emit_exl3(f"L{l}.sh.up",   f"{lp}.mlp.shared_expert.up_proj",   self.H, self.FF, 7)
      ld["sh_down"] = emit_exl3(f"L{l}.sh.down", f"{lp}.mlp.shared_expert.down_proj", self.FF, self.H, 7)
      self.layers.append(ld)

    self.final_hc = emit_hc("final_hc", "model.language_model.hyper_connection_mixer", False)
    self.lm_head  = emit_exl3("lm_head", "lm_head", self.H, self.VOCAB, 4)
    flush_b()

    # Slab A: 40 layers x 256 routed experts (gate/up/down contiguous pools per layer!)
    # Each 3-bit expert:
    #   gate/up: trellis [128, 32, 48] i16 = 393,216 B, suh [2048] f16 = 4,096 B, svh [512] f16 = 1,024 B
    #   down:    trellis [32, 128, 48] i16 = 393,216 B, suh [512]  f16 = 1,024 B, svh [2048] f16 = 4,096 B
    tr_b = 128 * 32 * 48 * 2  # 393,216 B (196,608 u16)
    stride_u16 = tr_b // 2
    per_proj_bytes = align256(self.NE * tr_b) + align256(self.NE * 2048 * 2) + align256(self.NE * 512 * 2)
    per_layer_moe = 3 * per_proj_bytes
    total_moe = self.NL * per_layer_moe
    self.d_moe_w = self.ctx.malloc(total_moe)
    self.base_w_bytes = total_b + total_moe
    print(f"[Qwen4-35B] Loaded dense+HC+PLE ({total_b/1073741824:.3f} GiB) in {time.perf_counter()-t0:.1f}s; streaming 10,240 3-bit experts ({total_moe/1073741824:.3f} GiB)...", flush=True)

    t1 = time.perf_counter()
    # Build flat schedule of all 120 projection slabs (40 layers x 3 projs), double-buffered NVMe GCD gather <-> USB4 H2D!
    jobs = []
    for l in range(self.NL):
      lp = f"model.language_model.layers.{l}.mlp.experts"
      base_l = self.d_moe_w + l * per_layer_moe
      for pi, (pname, K, N) in enumerate([("gate_proj", self.H, self.FF), ("up_proj", self.H, self.FF), ("down_proj", self.FF, self.H)]):
        p_base = base_l + pi * per_proj_bytes
        tr_va = p_base
        su_va = tr_va + align256(self.NE * tr_b)
        sv_va = su_va + align256(self.NE * K * 2)
        self.layers[l][f"moe_{pname}"] = (tr_va, su_va, sv_va, K, N, stride_u16)
        # Split each 100 MiB projection into 4 x 25 MiB trellis slabs + 1 su/sv slab for peak overlap
        su_len, sv_len = K * 2, N * 2
        fds_s, foffs_s, lens_s, doffs_s = [], [], [], []
        for e in range(self.NE):
          ep = f"{lp}.{e}.{pname}"
          for suf, d_off in [(".suh", e * su_len), (".svh", align256(self.NE * su_len) + e * sv_len)]:
            fn, meta = self.st.info(ep + suf)
            s, ee = meta["data_offsets"]
            fds_s.append(self.st.files[fn].fileno()); foffs_s.append(self.st.data_off[fn] + s)
            lens_s.append(ee - s); doffs_s.append(d_off)
        jobs.append((su_va, align256(self.NE * su_len) + align256(self.NE * sv_len),
                     np.asarray(fds_s, dtype=np.int32), np.asarray(foffs_s, dtype=np.uint64),
                     np.asarray(lens_s, dtype=np.uint64), np.asarray(doffs_s, dtype=np.uint64)))
        for e0 in range(0, self.NE, 64):
          fds_t, foffs_t, lens_t, doffs_t = [], [], [], []
          for de in range(64):
            fn, meta = self.st.info(f"{lp}.{e0 + de}.{pname}.trellis")
            s, ee = meta["data_offsets"]
            fds_t.append(self.st.files[fn].fileno()); foffs_t.append(self.st.data_off[fn] + s)
            lens_t.append(ee - s); doffs_t.append(de * tr_b)
          jobs.append((tr_va + e0 * tr_b, 64 * tr_b,
                       np.asarray(fds_t, dtype=np.int32), np.asarray(foffs_t, dtype=np.uint64),
                       np.asarray(lens_t, dtype=np.uint64), np.asarray(doffs_t, dtype=np.uint64)))

    bufs = [np.empty(64 * tr_b, dtype=np.uint8), np.empty(64 * tr_b, dtype=np.uint8)]
    def _fill(bi, job):
      va, sz, fds, foffs, lens, doffs = job
      self.host.pread_gather(fds, bufs[bi], foffs, lens, doffs)
      return va, memoryview(bufs[bi])[:sz]

    with ThreadPoolExecutor(max_workers=1) as pool:
      fut = pool.submit(_fill, 0, jobs[0])
      for ji in range(len(jobs)):
        va, mv = fut.result()
        if ji + 1 < len(jobs):
          fut = pool.submit(_fill, (ji + 1) & 1, jobs[ji + 1])
        self.ctx.ace.h2d(va, mv)
    self.ctx.synchronize()
    self.st.close()
    print(f"[Qwen4-35B] Streamed 10,240 experts in {time.perf_counter()-t1:.1f}s!", flush=True)

  def _load_df2_weights(self):
    if not self.has_df2:
      self.df2_w_bytes = 0
      return
    t0 = time.perf_counter()
    total, lay = 0, {}
    def res(tag, nb):
      nonlocal total
      off = total; total += align256(nb); lay[tag] = (off, nb); return off

    res("fc.i8", self.H * (5 * self.H)); res("fc.sc", self.H * 2)
    res("hidden_norm", self.H * 2)
    res("norm", self.H * 2)
    res("sel_hproj", self.DF2_SEL_RANK * self.H * 2)

    df_projs = [
      ("ac_proj", "attention_conv.kernel_projection.weight", 512, self.H),
      ("mc_proj", "mlp_conv.kernel_projection.weight",       512, self.H),
      ("q_proj",  "self_attn.q_proj.weight",                 self.H, self.H),
      ("k_proj",  "self_attn.k_proj.weight",                 256, self.H),
      ("v_proj",  "self_attn.v_proj.weight",                 256, self.H),
      ("o_proj",  "self_attn.o_proj.weight",                 self.H, self.H),
      ("gate",    "mlp.gate_proj.weight",                    self.DF2_I, self.H),
      ("up",      "mlp.up_proj.weight",                      self.DF2_I, self.H),
      ("down",    "mlp.down_proj.weight",                    self.H, self.DF2_I),
    ]
    for l in range(self.DF2_NL):
      res(f"L{l}.in_ln", self.H * 2)
      res(f"L{l}.pa_ln", self.H * 2)
      res(f"L{l}.q_norm", self.DF2_HD * 2)
      res(f"L{l}.k_norm", self.DF2_HD * 2)
      res(f"L{l}.ac_base", 4 * self.H * 2)
      res(f"L{l}.mc_base", 4 * self.H * 2)
      for ptag, _, N, K in df_projs:
        res(f"L{l}.{ptag}.i8", N * K)
        res(f"L{l}.{ptag}.sc", N * 2)

    # Plus 5 layers x SWA-2048 FP16 K+V rings (5.0 MiB total!)
    swa_kv_b = align256(self.DF2_SWA * self.DF2_KVH * self.DF2_HD * 2)
    for l in range(self.DF2_NL):
      res(f"L{l}.k_ring", swa_kv_b)
      res(f"L{l}.v_ring", swa_kv_b)

    self.df2_w_bytes = total
    self.d_df2_w = self.ctx.malloc(total)
    stage, stage_base = bytearray(), 0
    STAGE_MAX = 32 * 1024 * 1024
    def flush():
      nonlocal stage, stage_base
      if stage:
        self.ctx.write_vram(self.d_df2_w + stage_base, bytes(stage))
        stage_base += len(stage); stage = bytearray()
    def emit(tag, raw: bytes):
      nonlocal stage, stage_base
      off, nb = lay[tag]
      assert len(raw) == nb and off == stage_base + len(stage)
      pad = align256(nb) - nb
      if len(stage) + nb + pad > STAGE_MAX and stage: flush()
      if nb + pad > STAGE_MAX:
        flush()
        for p in range(0, nb, STAGE_MAX): self.ctx.write_vram(self.d_df2_w + off + p, raw[p:p+STAGE_MAX])
        if pad: self.ctx.write_vram(self.d_df2_w + off + nb, bytes(pad))
        stage_base = off + nb + pad
      else:
        stage.extend(raw)
        if pad: stage.extend(bytes(pad))

    def read_f16(key):
      rb, dt, _ = self.st_df2.read_bytes(key)
      return bf16_bytes_to_f16_bytes(rb) if dt == "BF16" else rb

    fc_b, fc_t, _ = self.st_df2.read_bytes("fc.weight")
    fi8, fsc = self.host.quantize_w8(fc_b, self.H, 5 * self.H, fc_t == "BF16")
    emit("fc.i8", fi8); emit("fc.sc", fsc)
    emit("hidden_norm", read_f16("hidden_norm.weight"))
    emit("norm", read_f16("norm.weight"))
    emit("sel_hproj", read_f16("candidate_selector.hidden_projection.weight"))

    self.df2 = {
      "fc": (self.d_df2_w + lay["fc.i8"][0], self.d_df2_w + lay["fc.sc"][0]),
      "hidden_norm": self.d_df2_w + lay["hidden_norm"][0],
      "norm": self.d_df2_w + lay["norm"][0],
      "sel_hproj": self.d_df2_w + lay["sel_hproj"][0],
      "layers": [],
    }
    for l in range(self.DF2_NL):
      lp = f"layers.{l}"
      emit(f"L{l}.in_ln",   read_f16(f"{lp}.input_layernorm.weight"))
      emit(f"L{l}.pa_ln",   read_f16(f"{lp}.post_attention_layernorm.weight"))
      emit(f"L{l}.q_norm",  read_f16(f"{lp}.self_attn.q_norm.weight"))
      emit(f"L{l}.k_norm",  read_f16(f"{lp}.self_attn.k_norm.weight"))
      emit(f"L{l}.ac_base", read_f16(f"{lp}.attention_conv.base_kernel"))
      emit(f"L{l}.mc_base", read_f16(f"{lp}.mlp_conv.base_kernel"))
      dl = {
        "in_ln":   self.d_df2_w + lay[f"L{l}.in_ln"][0],
        "pa_ln":   self.d_df2_w + lay[f"L{l}.pa_ln"][0],
        "q_norm":  self.d_df2_w + lay[f"L{l}.q_norm"][0],
        "k_norm":  self.d_df2_w + lay[f"L{l}.k_norm"][0],
        "ac_base": self.d_df2_w + lay[f"L{l}.ac_base"][0],
        "mc_base": self.d_df2_w + lay[f"L{l}.mc_base"][0],
        "k_ring":  self.d_df2_w + lay[f"L{l}.k_ring"][0],
        "v_ring":  self.d_df2_w + lay[f"L{l}.v_ring"][0],
      }
      for ptag, ksuf, N, K in df_projs:
        rb, dt, _ = self.st_df2.read_bytes(f"{lp}.{ksuf}")
        wi8, wsc = self.host.quantize_w8(rb, N, K, dt == "BF16")
        emit(f"L{l}.{ptag}.i8", wi8); emit(f"L{l}.{ptag}.sc", wsc)
        dl[ptag] = (self.d_df2_w + lay[f"L{l}.{ptag}.i8"][0], self.d_df2_w + lay[f"L{l}.{ptag}.sc"][0])
      self.df2["layers"].append(dl)
    flush()
    self.ctx.synchronize()
    print(f"[Qwen4-35B] Loaded DFlash-2 W8A8 + SWA-2048 ({total/1048576:.1f} MiB) in {time.perf_counter()-t0:.1f}s", flush=True)

  def _alloc_kv_and_state(self):
    kb, vb = (4, 4) if self.kv_mode == "q4" else (3, 2)
    n_qsa = sum(1 for x in self.layer_types if x)
    n_gdn = self.NL - n_qsa
    assert n_qsa == 10 and n_gdn == 30

    # Contiguous KV + Indexer + GDN/PLE state slab
    tot, off = 0, {}
    def res(tag, nb):
      nonlocal tot
      o = tot; tot += align256(nb); off[tag] = o; return o

    # Resettable recurrent state region [0 .. state_zero_bytes)
    res("ple_cs", 9 * self.HC_DIM * 4)
    for g in range(n_gdn):
      res(f"gdn_cs_{g}", 3 * self.GDN_QKV * 4)
      res(f"gdn_S_{g}",  self.GDN_VH * 128 * 128 * 4)  # FP32 = 2.0 MiB/layer -> 60 MiB total (exact mamba_ssm_dtype=float32!)
    self.state_zero_bytes = tot

    # QSA KV + Sinks + Recent (256-slot ring for 128-tok bit-exact window across M=1..128!) + Sparse Indexer (10 layers)
    kb_sz = align256(self.max_blocks * self.QSA_KVH * blk4_bytes(kb))
    vb_sz = align256(self.max_blocks * self.QSA_KVH * blk4_bytes(vb))
    sk_sz = align256(self.n_sinks * self.QSA_KVH * self.QSA_HD * 2)
    rc_sz = align256(256 * self.QSA_KVH * self.QSA_HD * 2)  # 256-slot ring (bitmask &255) holds n_recent=128 cleanly for M<=128!
    ir_sz = align256(1024 * self.IDX_HD * 2)
    ip_sz = align256(self.max_blocks * self.IDX_HD * 2)
    self.qsa_rc_bytes = rc_sz
    self.qsa_ir_bytes = ir_sz
    for q in range(n_qsa):
      res(f"qsa_kb_{q}", kb_sz); res(f"qsa_vb_{q}", vb_sz)
      res(f"qsa_ks_{q}", sk_sz); res(f"qsa_vs_{q}", sk_sz)
      res(f"qsa_kr_{q}", rc_sz); res(f"qsa_vr_{q}", rc_sz)
      res(f"qsa_ir_{q}", ir_sz); res(f"qsa_ip_{q}", ip_sz)

    self.kv_state_bytes = tot
    self.d_kv_state = self.ctx.malloc(tot)
    self.d_ple_cs = self.d_kv_state + off["ple_cs"]
    self.gdn_cs = [self.d_kv_state + off[f"gdn_cs_{g}"] for g in range(n_gdn)]
    self.gdn_S  = [self.d_kv_state + off[f"gdn_S_{g}"]  for g in range(n_gdn)]
    self.qsa_kv = [{
      "kb": self.d_kv_state + off[f"qsa_kb_{q}"], "vb": self.d_kv_state + off[f"qsa_vb_{q}"],
      "ks": self.d_kv_state + off[f"qsa_ks_{q}"], "vs": self.d_kv_state + off[f"qsa_vs_{q}"],
      "kr": self.d_kv_state + off[f"qsa_kr_{q}"], "vr": self.d_kv_state + off[f"qsa_vr_{q}"],
      "ir": self.d_kv_state + off[f"qsa_ir_{q}"], "ip": self.d_kv_state + off[f"qsa_ip_{q}"],
    } for q in range(n_qsa)]

  def _alloc_scratch(self):
    M = max(self.prefill_chunk, 128)
    tot, off = 0, {}
    def res(tag, nb):
      nonlocal tot
      o = tot; tot += align256(nb); off[tag] = o; return o

    res("emb_ple",   2 * M * self.H * 2)
    res("ple_i8",    M * self.H)
    res("ple_xsc",   M * 4)
    res("ple_key",   M * self.HC_DIM * 4)
    res("ple_val",   M * self.H * 4)
    res("ple_gated", M * self.HC_DIM * 4)
    res("ple_nc",    M * self.HC_DIM * 4)
    res("ple_rep_nc",8 * self.HC_DIM * 4)

    res("streams",    M * self.HC_DIM * 4)
    res("normed_f16", M * self.HC_DIM * 2)
    res("normed_i8",  M * self.HC_DIM)
    res("normed_xsc", M * 4)
    res("hc_t256",    4 * M * self.HC_R * 4)  # supports up to k_slices=4 Split-K on hc.down!
    res("hc_t256_i8", M * self.HC_R)
    res("hc_t256_sc", M * 4)
    res("hc_post4",   M * self.HC_M * 4)
    res("x_mixed",    M * self.H * 2)
    res("y_sub",      M * self.H * 4)

    res("gdn_qkv_raw", M * self.GDN_QKV * 4)
    res("gdn_qkv",     M * self.GDN_QKV * 4)
    res("gdn_z",       M * self.GDN_V * 4)
    res("gdn_a",       M * self.GDN_VH * 4)
    res("gdn_b",       M * self.GDN_VH * 4)
    res("gdn_out_raw", M * self.GDN_V * 4)
    res("gdn_out_f16", M * self.GDN_V * 2)
    # Per-layer replay buffers for zero-copy M=8 DFlash-2 verify -> commit (30 layers * ~520 KiB = 15.6 MiB)
    for g in range(30):
      res(f"rep_qkv_raw_{g}", 8 * self.GDN_QKV * 4)
      res(f"rep_qkv_sil_{g}", 8 * self.GDN_QKV * 4)
      res(f"rep_a_{g}",       8 * self.GDN_VH * 4)
      res(f"rep_b_{g}",       8 * self.GDN_VH * 4)

    res("qsa_qg",      M * self.QSA_QG * 4)
    res("qsa_k",       M * self.QSA_KV * 4)
    res("qsa_v",       M * self.QSA_KV * 4)
    res("qsa_iqk",     M * self.IDX_QK * 4)
    res("qsa_qh32",    M * self.QSA_QH * self.QSA_HD * 2)
    res("qsa_gate",    M * self.QSA_QH * self.QSA_HD * 2)
    res("qsa_iq",      M * self.IDX_QH * self.IDX_HD * 2)
    res("qsa_scores",  M * self.max_blocks * 2)
    res("qsa_sel",     M * 512 * 4)
    res("qsa_part_o",  max(M, 16) * self.QSA_QH * 4 * self.QSA_HD * 4)  # enough for (M=1,16), (M=8,4), (M=64,1)!
    res("qsa_part_ml", max(M, 16) * self.QSA_QH * 4 * 2 * 4)
    res("qsa_o_f16",   M * self.QSA_QH * self.QSA_HD * 2)

    res("rt_logits", M * self.NE * 4)
    res("topk_ids",  M * self.TOPK * 4)
    res("topk_ws",   M * self.TOPK * 4)
    res("grp_meta",  (1 + 3 * 384 + 2048) * 4)
    res("sh_gate_s", M * 4)
    res("sh_g",      M * self.FF * 2)
    res("sh_u",      M * self.FF * 2)
    res("sh_act",    M * self.FF * 2)
    res("sh_y",      M * self.H * 4)
    res("moe_g",     M * self.TOPK * self.FF * 2)
    res("moe_u",     M * self.TOPK * self.FF * 2)
    res("moe_act",   M * self.TOPK * self.FF * 2)
    res("moe_y",     M * self.TOPK * self.H * 4)

    res("logits",    8 * self.VOCAB * 4)  # up to M=8 verify! (7.6 MiB)
    res("locks",     32 * 1024 * 1024)    # Split-K locks + partials (32 MiB)

    # DFlash-2 scratch
    res("df2_taps",    M * 5 * self.H * 2)
    res("df2_taps_i8", M * 5 * self.H)
    res("df2_taps_sc", M * 4)
    res("df2_ctx_f32", M * self.H * 4)
    res("df2_ctx_f16", M * self.H * 2)
    res("df2_ctx_i8",  M * self.H)
    res("df2_ctx_sc",  M * 4)
    res("df2_emb",     8 * self.H * 2)
    res("df2_res",     8 * self.H * 4)
    res("df2_h16",     8 * self.H * 2)
    res("df2_hi8",     8 * self.H)
    res("df2_hsc",     8 * 4)
    res("df2_h16_b",   8 * self.H * 2)
    res("df2_coef",    8 * 512 * 4)
    res("df2_q",       8 * self.H * 4)
    res("df2_k",       M * 256 * 4)
    res("df2_v",       M * 256 * 4)
    res("df2_bk",      8 * 256 * 2)
    res("df2_bv",      8 * 256 * 2)
    res("df2_swa_po",  8 * 16 * 8 * 128 * 4)
    res("df2_swa_ml",  8 * 16 * 8 * 2 * 4)
    res("df2_g",       8 * self.DF2_I * 4)
    res("df2_u",       8 * self.DF2_I * 4)
    res("df2_mlp_i8",  8 * self.DF2_I)
    res("df2_mlp_sc",  8 * 4)
    res("df2_topv",    7 * 16 * 4)
    res("df2_topi",    7 * 16 * 4)
    res("df2_gate",    7 * self.DF2_SEL_RANK * 2)
    res("df2_pack",    8192)  # regular VRAM -> 1 fast USB bulk ace.d2h (0.25 ms vs 7.5 ms BAR1 MMIO!)
    res("d_state_v",   256)   # regular VRAM -> fused into h2d_pre with emb_ple / df2_emb0 (0 BAR1 writes!)

    self.scratch_bytes = tot
    self.d_scratch = self.ctx.malloc(tot)
    self.s = {k: self.d_scratch + o for k, o in off.items()}
    self.ctx.write_vram(self.s["locks"], bytes(65536))  # zero lock counters!

    # Zero-copy BAR1 mapped I/O arena (16 KiB):
    #   +64:   d_out_ids[8] (i32) — 32B read in 0.18 ms via BAR1 (faster than d2h_arm on verify8!)
    #   +8192: d_topk32_vals[32] (f32) + d_topk32_ids[32] (i32)
    self.d_io_va, self.d_io_off = self.ctx.mapped_alloc(16384)
    self.d_state = self.s["d_state_v"]
    self.d_out_ids = self.d_io_va + 64
    self.d_df2_bar1 = self.d_io_va + 128
    self.d_topk32_vals = self.d_io_va + 8192
    self.d_topk32_ids  = self.d_io_va + 8192 + 128

  def reset_state(self):
    n_u32 = self.state_zero_bytes // 4
    self.ctx.launch(self.k_zero_u32, ((n_u32 + 255) // 256, 1, 1), (256, 1, 1), 0,
                    struct.pack("<QQ", self.d_kv_state, n_u32))
    self.ctx.synchronize()
    self.host.reset_slot(0)
    self.pos = 0
    self.df2_ctx_len = 0

  def _set_state(self, pos: int, df2_ctx_pos: int = 0, n_acc: int = 0):
    self.ctx.ace.h2d(self.d_state, struct.pack("<iiii", pos, df2_ctx_pos, n_acc, 0))

  def _read_out_ids(self, count: int) -> tuple[int, ...]:
    return struct.unpack(f"<{count}i", bytes(self.ctx.mapped_mv[self.d_io_off + 64 : self.d_io_off + 64 + count * 4]))

  def _launch_chained_sync(self, dsts: list, payloads: list, g_va: int):
    """Zero-wait h2d_pre/h2d_go -> GPU hardware SEM_ACQUIRE -> compute graph -> sync (BAR1 out_ids read)."""
    nvg, nvm = onv.nv_gpu, onv.nvm
    self.ctx.ace.h2d_pre(dsts)
    self.ctx.ace.h2d_go(payloads)
    ace_sem = self.ctx.ace.va + self.ctx.ace.sem_off
    acq = nvm(0, nvg.NVC56F_SEM_ADDR_LO,
              ace_sem & 0xffffffff, ace_sem >> 32,
              self.ctx.ace.sem_value & 0xffffffff, 0,
              onv.nv_flags("NVC56F_SEM_EXECUTE", operation="acq_strict_geq", payload_size="32bit"))
    self.ctx._submit(acq + self.ctx._pushbuf(g_va))
    self.ctx.synchronize()

  def _launch_chained_d2h(self, dsts: list, payloads: list, g_va: int, d2h_va: int, d2h_n: int) -> bytes:
    """Fused 1-submit h2d_pre(nxt) -> h2d_go -> GPU hardware SEM_ACQUIRE -> graph -> d2h_release -> d2h_collect!"""
    nvg, nvm = onv.nv_gpu, onv.nvm
    want = self.ctx.sem_value + 1
    self.ctx.ace.h2d_pre(dsts, nxt=(d2h_va, d2h_n, self.ctx.sem_va, want))
    self.ctx.ace.h2d_go(payloads)
    ace_sem = self.ctx.ace.va + self.ctx.ace.sem_off
    acq = nvm(0, nvg.NVC56F_SEM_ADDR_LO,
              ace_sem & 0xffffffff, ace_sem >> 32,
              (self.ctx.ace.sem_value - 1) & 0xffffffff, 0,
              onv.nv_flags("NVC56F_SEM_EXECUTE", operation="acq_strict_geq", payload_size="32bit"))
    self.ctx._submit(acq + self.ctx._pushbuf(g_va))
    self.ctx.ace.d2h_release()
    return bytes(self.ctx.ace.d2h_collect(timeout=20000))

  # --------------------------------------------------------------------------
  # Kernel launch helpers (used inside both eager and CUDA graph capture)
  # --------------------------------------------------------------------------
  def _exl3_dense(self, proj, d_A, d_C, M, fp32_out: bool, ksplit: int = 0):
    va_tr, va_su, va_sv, K, N, bits = proj
    if bits == 7 and M >= 32 and (N % 128 == 0):
      # M_TILE=64 256-thread kernel: 4x weight & 7-bit trellis dequant reuse for prefill!
      k = self.k_dense7_m64_f32 if fp32_out else self.k_dense7_m64_f16
      smem = 64 * 128 * 2 + 2 * 4 * 8 * (16 * 7 // 8) * 16  # 30,720 B
      self.ctx.launch(k, ((N // 128) * ((M + 63) // 64), 1, 1), (256, 1, 1), smem,
                      struct.pack("<QQQiii4xQQ", d_A, va_tr, d_C, M, K, N, va_su, va_sv))
      return
    if bits == 4 and N >= 16384:
      tn, k = 256, self.k_dense4_f32_256
    elif bits == 4:
      tn, k = 128, self.k_dense4_f32_128
    elif bits == 7 and fp32_out and N >= 4096 and (N % 256 == 0):
      # TN=256 on gdn_qkv/gdn_z/qsa_q halves A-Hadamard compute (-0.37 ms/round on M=8; SAME for M=1 & M=8!)
      tn, k = 256, self.k_dense7_f32_256
    else:
      tn, k = 128, (self.k_dense7_f32 if fp32_out else self.k_dense7_f16)
    smem = exl3_smem_bytes(tn, bits, False)
    if ksplit > 0:
      ks = ksplit if M <= 16 else 1
    elif M <= 16:
      # Auto-optimal Split-K for 36-SM RTX 5060 Ti (SAME for M=1 and M=8 -> 100% bit-exact lossless!)
      if bits == 4 and N >= 16384: ks = 1
      elif N <= 640 and K >= 2048: ks = 8   # 4-5 tiles -> 32-40 CTAs!
      elif N == 2048 and K >= 4096: ks = 4  # 16 tiles -> 64 CTAs!
      elif N == 2048 and K == 512: ks = 2   # 16 tiles -> 32 CTAs!
      elif tn == 256 and N == 4096: ks = 2  # 16 tiles -> 32 CTAs!
      else: ks = 1                          # N=8192 TN=256 already has 32 CTAs!
    else:
      ks = 1
    self.ctx.launch(k, ((N // tn) * ((M + 15) // 16), 1, ks), (128, 1, 1), smem,
                    struct.pack("<QQQiii4xQQQ", d_A, va_tr, d_C, M, K, N, self.s["locks"], va_su, va_sv))

  def _w8a8(self, w_pair, d_xi8, d_xsc, d_C, M, K, N, scale: float = 1.0, act: int = 0, out_f16: int = 0, k_slices: int = 1):
    w_i8, w_sc = w_pair
    if M >= 17 and (N % 32 == 0) and (K % 64 == 0):
      self.ctx.launch(self.k_w8a8_m32n32, (N // 32, (M + 31) // 32, k_slices), (128, 1, 1), 0,
                      struct.pack("<QQQQQiiifii", d_xi8, d_xsc, w_i8, w_sc, d_C, M, K, N, scale, act, out_f16))
    elif M <= 16 and (N % 16 == 0) and ((N // 16) * k_slices >= 32):
      self.ctx.launch(self.k_w8a8_n16, (N // 16, (M + 15) // 16, k_slices), (128, 1, 1), 0,
                      struct.pack("<QQQQQiiifii", d_xi8, d_xsc, w_i8, w_sc, d_C, M, K, N, scale, act, out_f16))
    else:
      self.ctx.launch(self.k_w8a8, (N // 8, (M + 15) // 16, k_slices), (128, 1, 1), 0,
                      struct.pack("<QQQQQiiifii", d_xi8, d_xsc, w_i8, w_sc, d_C, M, K, N, scale, act, out_f16))

  def _f16_gemm(self, d_W, d_X, d_Y, M, K, N, scale: float = 1.0, act: int = 0, out_f16: int = 0):
    self.ctx.launch(self.k_f16_gemm, (N, (M + 7) // 8, 1), (128, 1, 1), 0,
                    struct.pack("<QQQiiifii", d_W, d_X, d_Y, M, K, N, scale, act, out_f16))

  def _emit_hc(self, hc, M, apply_y_va: int = 0, streams_va: int = 0, post4_va: int = 0):
    s = self.s
    st_va = streams_va if streams_va else s["streams"]
    p4_in = post4_va if post4_va else (s["hc_post4"] if apply_y_va else 0)
    p4_out = s["hc_post4"] if hc["inject"] else 0
    # FUSED: residual apply + RMSNorm(1+w) + normed_i8 + hc.inject -> post4_out (eliminates 80 launches!)
    self.ctx.launch(self.k_gr_norm, (1, M, 1), (256, 1, 1), 0,
                    struct.pack("<QQQQQQQQQi", st_va, apply_y_va, p4_in,
                                hc["norm"], hc["inject"], p4_out,
                                s["normed_f16"], s["normed_i8"], s["normed_xsc"], M))
    # Split-K=4 on hc.down for M<=16 (64 CTAs w/ N_TILE=16!); Split-K=2 on M>=64 (64 CTAs w/ M32xN32!)
    ks_hc = 4 if M <= 16 else (2 if M >= 64 else 1)
    self._w8a8((hc["down_i8"], hc["down_sc"]), s["normed_i8"], s["normed_xsc"], s["hc_t256"],
               M, self.HC_DIM, self.HC_R, scale=0.25, act=1, out_f16=0, k_slices=ks_hc)
    # FUSED: t256 Split-K reduce + SiLU(0.25*x) + INT8 quant + D_TILE=32 W8A8 TC up-proj + sigmoid + 4-stream mix!
    self.ctx.launch(self.k_gr_up_mix, (self.H // 32, (M + 15) // 16, 1), (128, 1, 1), 0,
                    struct.pack("<QQQQQii", hc["up_i8"], hc["up_sc"], s["hc_t256"],
                                s["normed_f16"], s["x_mixed"], M, ks_hc))

  def _emit_ple(self, M: int, write_cs: int, ple_emb_va: int):
    s = self.s
    self.ctx.launch(self.k_q_f16_i8, (1, M, 1), (256, 1, 1), 0,
                    struct.pack("<QQQii", ple_emb_va, s["ple_i8"], s["ple_xsc"], M, self.H))
    self._w8a8((self.ple["key_i8"], self.ple["key_sc"]), s["ple_i8"], s["ple_xsc"], s["ple_key"], M, self.H, self.HC_DIM)
    self._w8a8((self.ple["val_i8"], self.ple["val_sc"]), s["ple_i8"], s["ple_xsc"], s["ple_val"], M, self.H, self.H)
    nc_dst = s["ple_nc"] if write_cs else s["ple_rep_nc"]
    self.ctx.launch(self.k_ple_gn, (self.HC_M, M, 1), (32, 1, 1), 0,
                    struct.pack("<QQQQQQQQi", s["streams"], s["ple_key"], s["ple_val"],
                                self.ple["norm_key"], self.ple["norm_query"], self.ple["norm_conv"],
                                s["ple_gated"], nc_dst, M))
    self.ctx.launch(self.k_ple_conv, (self.HC_DIM // 128, 1, 1), (128, 1, 1), 0,
                    struct.pack("<QQQQQii", s["ple_gated"], nc_dst, self.d_ple_cs, self.ple["conv1d"],
                                s["streams"], M, write_cs))

  def _emit_forward(self, M: int, compute_logits: bool, write_recurrent: bool, capture_taps: bool, ev_log=None):
    s = self.s
    # Keep IDENTICAL auto-ksplit and qsa_splits for M=1 and M=8 so verify8 is 100% BIT-EXACT lossless vs base M=1!
    qsa_splits = 8 if M <= 8 else 2
    idx_score_gx = 72 if M <= 8 else 36
    def mark(tag):
      if ev_log is not None:
        ev_log.append((tag, self.ctx.event_record()))

    emb_va = s["emb_ple"]
    ple_va = s["emb_ple"] + M * self.H * 2
    self.ctx.launch(self.k_init_streams, (self.H // 128, M, 1), (128, 1, 1), 0,
                    struct.pack("<QQi", emb_va, s["streams"], M))
    mark("init")

    for l in range(self.NL):
      if l == 1:
        self._emit_ple(M, write_cs=1 if write_recurrent else 0, ple_emb_va=ple_va)
        mark("ple")
      ld = self.layers[l]
      # Layer 0 has no prior residual; Layer 1's prior MoE output was already added into streams BEFORE PLE!
      self._emit_hc(ld["ahc"], M, apply_y_va=0 if l <= 1 else s["y_sub"])
      mark("hc")

      if capture_taps and l in self.DF2_TAPS:
        self.ctx.launch(self.k_df2_tap, (self.H // 128, M, 1), (128, 1, 1), 0,
                        struct.pack("<QQii", s["x_mixed"], s["df2_taps"], M, self.DF2_TAPS[l]))

      if not ld["is_qsa"]:
        gi = ld["gdn_idx"]
        qkv_out_buf = s["gdn_qkv"] if write_recurrent else s[f"rep_qkv_sil_{gi}"]
        a_buf       = s["gdn_a"]   if write_recurrent else s[f"rep_a_{gi}"]
        b_buf       = s["gdn_b"]   if write_recurrent else s[f"rep_b_{gi}"]
        rep_raw     = 0            if write_recurrent else s[f"rep_qkv_raw_{gi}"]

        self._exl3_dense(ld["gdn_qkv"], s["x_mixed"], s["gdn_qkv_raw"], M, fp32_out=True)
        self._exl3_dense(ld["gdn_z"],   s["x_mixed"], s["gdn_z"],       M, fp32_out=True)
        mark("gdn_in_exl3")
        self.ctx.launch(self.k_gdn_ab, (64, (M + 7) // 8, 1), (128, 1, 1), 0,
                        struct.pack("<QQQQQi", ld["gdn_a"], ld["gdn_b"], s["x_mixed"], a_buf, b_buf, M))
        mark("gdn_ab")
        self.ctx.launch(self.k_gdn_conv, (self.GDN_QKV // 128, 1, 1), (128, 1, 1), 0,
                        struct.pack("<QQQQQii", s["gdn_qkv_raw"], self.gdn_cs[gi], ld["gdn_conv"],
                                    qkv_out_buf, rep_raw, M, 1 if write_recurrent else 0))
        mark("gdn_conv")
        self.ctx.launch(self.k_gdn_delta, (self.GDN_VH, 4, 1), (128, 1, 1), 0,
                        struct.pack("<QQQQQQQii", qkv_out_buf, b_buf, a_buf, ld["gdn_dt"], ld["gdn_alog"],
                                    self.gdn_S[gi], s["gdn_out_raw"], M, 1 if write_recurrent else 0))
        mark("gdn_delta")
        self.ctx.launch(self.k_gdn_norm, (self.GDN_VH, M, 1), (32, 1, 1), 0,
                        struct.pack("<QQQQi", s["gdn_out_raw"], s["gdn_z"], ld["gdn_norm"], s["gdn_out_f16"], M))
        mark("gdn_norm")
        self._exl3_dense(ld["gdn_out"], s["gdn_out_f16"], s["y_sub"], M, fp32_out=True)
        mark("gdn_out_exl3")
      else:
        qi = ld["qsa_idx"]
        kv = self.qsa_kv[qi]
        self._exl3_dense(ld["qsa_q"],   s["x_mixed"], s["qsa_qg"],  M, fp32_out=True)
        self._exl3_dense(ld["qsa_k"],   s["x_mixed"], s["qsa_k"],   M, fp32_out=True)
        self._exl3_dense(ld["qsa_v"],   s["x_mixed"], s["qsa_v"],   M, fp32_out=True)
        self._exl3_dense(ld["qsa_iqk"], s["x_mixed"], s["qsa_iqk"], M, fp32_out=True)
        mark("qsa_qkv_exl3")

        self.ctx.launch(self.k_qsa_store, (self.QSA_QH + self.QSA_KVH, M, 1), (32, 1, 1), 0,
                        struct.pack("<QQQQQQQQQQQQQQiiif",
                                    s["qsa_qg"], s["qsa_k"], s["qsa_v"], ld["qsa_qnorm"], ld["qsa_knorm"],
                                    s["qsa_qh32"], s["qsa_gate"], kv["kb"], kv["vb"],
                                    kv["ks"], kv["vs"], kv["kr"], kv["vr"],
                                    self.d_state, M, self.n_sinks, self.n_recent, self.comp_a))
        self.ctx.launch(self.k_idx_qk, (self.IDX_QH + 1, M, 1), (32, 1, 1), 0,
                        struct.pack("<QQQQQi", s["qsa_iqk"], ld["qsa_iqln"], s["qsa_iq"], kv["ir"], self.d_state, M))
        self.ctx.launch(self.k_idx_pool, ((M + 3) // 4 + 1, 1, 1), (32, 1, 1), 0,
                        struct.pack("<QQQQi", kv["ir"], ld["qsa_ikln"], kv["ip"], self.d_state, M))
        mark("qsa_store_pool")
        self.ctx.launch(self.k_idx_score, (idx_score_gx, (M + 7) // 8, 1), (128, 1, 1), 0,
                        struct.pack("<QQQQii", s["qsa_iq"], kv["ip"], s["qsa_scores"], self.d_state, M, self.max_blocks))
        mark("qsa_idx_score")
        self.ctx.launch(self.k_idx_sel, (M, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQii", s["qsa_scores"], s["qsa_sel"], self.d_state, M, self.max_blocks))
        mark("qsa_idx_sel")
        self.ctx.launch(self.k_qsa_attn, (self.QSA_KVH, M, qsa_splits), (128, 1, 1), 0,
                        struct.pack("<QQQQQQQQQQQiiiifi",
                                    s["qsa_qh32"], kv["kb"], kv["vb"], kv["ks"], kv["vs"], kv["kr"], kv["vr"],
                                    s["qsa_sel"], s["qsa_part_o"], s["qsa_part_ml"], self.d_state,
                                    M, qsa_splits, self.n_sinks, self.n_recent, self.comp_a, 1))
        self.ctx.launch(self.k_qsa_red, (self.QSA_QH, M, 1), (32, 1, 1), 0,
                        struct.pack("<QQQQii", s["qsa_part_o"], s["qsa_part_ml"], s["qsa_gate"], s["qsa_o_f16"], M, qsa_splits))
        mark("qsa_attn_red")
        self._exl3_dense(ld["qsa_o"], s["qsa_o_f16"], s["y_sub"], M, fp32_out=True)
        mark("qsa_o_exl3")

      # --- MLP HC + MoE (256 experts top-8 + shared expert) ---
      self._emit_hc(ld["mhc"], M, apply_y_va=s["y_sub"])
      mark("hc")
      self.ctx.launch(self.k_rt_shg, (257, (M + 7) // 8, 1), (128, 1, 1), 0,
                      struct.pack("<QQQQQi", ld["router"], ld["sh_gate_w"], s["x_mixed"], s["rt_logits"], s["sh_gate_s"], M))
      self.ctx.launch(self.k_router, (M, 1, 1), (32, 1, 1), 0,
                      struct.pack("<QQQi", s["rt_logits"], s["topk_ids"], s["topk_ws"], M))
      mark("router")

      # Shared expert (7b EXL3)
      self._exl3_dense(ld["sh_gate"], s["x_mixed"], s["sh_g"], M, fp32_out=False)
      self._exl3_dense(ld["sh_up"],   s["x_mixed"], s["sh_u"], M, fp32_out=False)
      n_sh = M * self.FF
      self.ctx.launch(self.k_swiglu, ((n_sh + 255) // 256, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQi", s["sh_g"], s["sh_u"], s["sh_act"], n_sh))
      self._exl3_dense(ld["sh_down"], s["sh_act"], s["sh_y"], M, fp32_out=True)
      mark("shared_moe")

      # Routed experts (3b EXL3; M=1 uses TN=128 on gate/up for 32 CTAs; M>1 uses TN=256 to halve A-Hadamard!)
      smem_moe_128 = exl3_smem_bytes(128, 3, False)
      smem_moe_256 = exl3_smem_bytes(256, 3, False)
      if M == 1:
        for proj_key, k_m, a_va, c_va, a_ps, ks in [
          ("moe_gate_proj", self.k_moe_m1_f16, s["x_mixed"], s["moe_g"],   0, 1),
          ("moe_up_proj",   self.k_moe_m1_f16, s["x_mixed"], s["moe_u"],   0, 1),
        ]:
          tr, su, sv, K, N, su16 = ld[proj_key]
          self.ctx.launch(k_m, ((N // 128) * self.TOPK, 1, ks), (128, 1, 1), smem_moe_128,
                          struct.pack("<QQQQiiiiQQQQ", a_va, tr, c_va, s["topk_ids"], self.TOPK, a_ps, K, N, su16, s["locks"], su, sv))
        n_re = self.TOPK * self.FF
        self.ctx.launch(self.k_swiglu, ((n_re + 255) // 256, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQi", s["moe_g"], s["moe_u"], s["moe_act"], n_re))
        tr, su, sv, K, N, su16 = ld["moe_down_proj"]
        self.ctx.launch(self.k_moe_m1_f32_256, ((N // 256) * self.TOPK, 1, 1), (128, 1, 1), smem_moe_256,
                        struct.pack("<QQQQiiiiQQQQ", s["moe_act"], tr, s["moe_y"], s["topk_ids"], self.TOPK, 1, K, N, su16, s["locks"], su, sv))
      else:
        max_grps = min(384, M * self.TOPK)
        self.ctx.launch(self.k_moe_group, (1, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQi", s["topk_ids"], s["grp_meta"], M * self.TOPK))
        for proj_key, c_va in [("moe_gate_proj", s["moe_g"]), ("moe_up_proj", s["moe_u"])]:
          tr, su, sv, K, N, su16 = ld[proj_key]
          self.ctx.launch(self.k_moe_grp_f16_256, ((N // 256) * max_grps, 1, 1), (128, 1, 1), smem_moe_256,
                          struct.pack("<QQQQiiiiQQQQ", s["x_mixed"], tr, c_va, s["grp_meta"], self.TOPK, 0, K, N, su16, s["locks"], su, sv))
        n_re = M * self.TOPK * self.FF
        self.ctx.launch(self.k_swiglu, ((n_re + 255) // 256, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQi", s["moe_g"], s["moe_u"], s["moe_act"], n_re))
        tr, su, sv, K, N, su16 = ld["moe_down_proj"]
        self.ctx.launch(self.k_moe_grp_f32_256, ((N // 256) * max_grps, 1, 1), (128, 1, 1), smem_moe_256,
                        struct.pack("<QQQQiiiiQQQQ", s["moe_act"], tr, s["moe_y"], s["grp_meta"], self.TOPK, 1, K, N, su16, s["locks"], su, sv))
      mark("routed_moe")

      # Combine routed + shared -> y_sub (Layer 0 adds directly to streams so Layer 1 PLE sees full L0 state!)
      if l == 0:
        self.ctx.launch(self.k_moe_comb, (self.H // 128, M, 1), (128, 1, 1), 0,
                        struct.pack("<QQQQQQQi", s["moe_y"], s["topk_ws"], s["sh_y"], s["sh_gate_s"],
                                    0, s["streams"], s["hc_post4"], M))
      else:
        self.ctx.launch(self.k_moe_comb, (self.H // 128, M, 1), (128, 1, 1), 0,
                        struct.pack("<QQQQQQQi", s["moe_y"], s["topk_ws"], s["sh_y"], s["sh_gate_s"],
                                    s["y_sub"], 0, 0, M))
      mark("moe_comb")

    if compute_logits:
      if M > 8:
        # Prefill final chunk: only collapse & compute LM head for the LAST token (row M-1 -> d_out_ids[0])!
        self._emit_hc(self.final_hc, 1,
                      apply_y_va=s["y_sub"] + (M - 1) * self.H * 4,
                      streams_va=s["streams"] + (M - 1) * self.HC_DIM * 4,
                      post4_va=s["hc_post4"] + (M - 1) * self.HC_M * 4)
        mark("hc")
        self._exl3_dense(self.lm_head, s["x_mixed"], s["logits"], 1, fp32_out=True, ksplit=1)
        self.ctx.launch(self.k_argmax, (1, 1, 1), (512, 1, 1), 0,
                        struct.pack("<QQii", s["logits"], self.d_out_ids, 1, self.VOCAB))
        mark("lm_head")
      else:
        self._emit_hc(self.final_hc, M, apply_y_va=s["y_sub"])
        mark("hc")
        self._exl3_dense(self.lm_head, s["x_mixed"], s["logits"], M, fp32_out=True, ksplit=1)
        self.ctx.launch(self.k_argmax, (M, 1, 1), (512, 1, 1), 0,
                        struct.pack("<QQii", s["logits"], self.d_out_ids, M, self.VOCAB))
        mark("lm_head")

  # --------------------------------------------------------------------------
  # DFlash-2 Context Append + Speculative Commit + 5-Layer Parallel Draft
  # --------------------------------------------------------------------------
  def _emit_df2_ctx_append(self, M: int, ind_m: bool = False):
    s = self.s
    self.ctx.launch(self.k_q_f16_i8, (1, M, 1), (256, 1, 1), 0,
                    struct.pack("<QQQii", s["df2_taps"], s["df2_taps_i8"], s["df2_taps_sc"], M, 5 * self.H))
    self._w8a8(self.df2["fc"], s["df2_taps_i8"], s["df2_taps_sc"], s["df2_ctx_f32"], M, 5 * self.H, self.H)
    self.ctx.launch(self.k_df2_norm, (1, M, 1), (256, 1, 1), 0,
                    struct.pack("<QQQQQii", s["df2_ctx_f32"], self.df2["hidden_norm"], s["df2_ctx_f16"],
                                s["df2_ctx_i8"], s["df2_ctx_sc"], M, 1))
    m_arg = 0 if ind_m else M
    for l in range(self.DF2_NL):
      dl = self.df2["layers"][l]
      self._w8a8(dl["k_proj"], s["df2_ctx_i8"], s["df2_ctx_sc"], s["df2_k"], M, self.H, 256)
      self._w8a8(dl["v_proj"], s["df2_ctx_i8"], s["df2_ctx_sc"], s["df2_v"], M, self.H, 256)
      self.ctx.launch(self.k_df2_qknr, (2, M, 1), (32, 1, 1), 0,
                      struct.pack("<QQQQQQQQQii", 0, s["df2_k"], s["df2_v"], 0, dl["k_norm"], 0,
                                  dl["k_ring"], dl["v_ring"], self.d_state, m_arg, 0))

  def _emit_commit_and_df2_draft(self, ev_log=None):
    s = self.s
    M = self.DF2_BLK  # 8
    def mark(tag):
      if ev_log is not None:
        ev_log.append((tag, self.ctx.event_record()))
    # 1. Commit accepted n_acc = d_state[2] tokens into PLE conv + 30 GDN convs + 30 GDN FP32 S!
    self.ctx.launch(self.k_ple_commit, (self.HC_DIM // 128, 1, 1), (128, 1, 1), 0,
                    struct.pack("<QQQ", s["ple_rep_nc"], self.d_ple_cs, self.d_state))
    for l in range(self.NL):
      ld = self.layers[l]
      if not ld["is_qsa"]:
        gi = ld["gdn_idx"]
        self.ctx.launch(self.k_gdn_ccommit, (self.GDN_QKV // 128, 1, 1), (128, 1, 1), 0,
                        struct.pack("<QQQ", s[f"rep_qkv_raw_{gi}"], self.gdn_cs[gi], self.d_state))
        self.ctx.launch(self.k_gdn_dcommit, (self.GDN_VH, 4, 1), (128, 1, 1), 0,
                        struct.pack("<QQQQQQQ", s[f"rep_qkv_sil_{gi}"], s[f"rep_b_{gi}"], s[f"rep_a_{gi}"],
                                    ld["gdn_dt"], ld["gdn_alog"], self.gdn_S[gi], self.d_state))
    mark("commit_gdn_ple")

    # 2. Append accepted n_acc = d_state[2] tokens into DFlash-2 SWA-2048 rings (from d_df2_taps[0..n_acc-1])!
    self._emit_df2_ctx_append(8, ind_m=True)
    mark("df2_ctx_append")

    # 3. Run 5-layer DFlash-2 W8A8 parallel block draft on M=8 ([anchor, MASK*7])!
    self.ctx.launch(self.k_df2_f16_f32, (self.H // 128, M, 1), (128, 1, 1), 0,
                    struct.pack("<QQi", s["df2_emb"], s["df2_res"], M))
    swa_splits = 8
    for l in range(self.DF2_NL):
      dl = self.df2["layers"][l]
      # Attention sublayer
      self.ctx.launch(self.k_df2_norm, (1, M, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQQii", s["df2_res"], dl["in_ln"], s["df2_h16"], s["df2_hi8"], s["df2_hsc"], M, 1))
      self._w8a8(dl["ac_proj"], s["df2_hi8"], s["df2_hsc"], s["df2_coef"], M, self.H, 512)
      self.ctx.launch(self.k_df2_cprep, (1, M, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQQQi", s["df2_h16"], s["df2_coef"], dl["ac_base"], s["df2_h16_b"], s["df2_hi8"], s["df2_hsc"], M))
      self._w8a8(dl["q_proj"], s["df2_hi8"], s["df2_hsc"], s["df2_q"], M, self.H, self.H)
      self._w8a8(dl["k_proj"], s["df2_hi8"], s["df2_hsc"], s["df2_k"], M, self.H, 256)
      self._w8a8(dl["v_proj"], s["df2_hi8"], s["df2_hsc"], s["df2_v"], M, self.H, 256)
      self.ctx.launch(self.k_df2_qknr, (18, M, 1), (32, 1, 1), 0,
                      struct.pack("<QQQQQQQQQii", s["df2_q"], s["df2_k"], s["df2_v"], dl["q_norm"], dl["k_norm"],
                                  s["df2_q"], s["df2_bk"], s["df2_bv"], self.d_state, M, 1))
      self.ctx.launch(self.k_df2_swa, (2, M, swa_splits), (128, 1, 1), 0,
                      struct.pack("<QQQQQQQQii", s["df2_q"], dl["k_ring"], dl["v_ring"], s["df2_bk"], s["df2_bv"],
                                  s["df2_swa_po"], s["df2_swa_ml"], self.d_state, M, swa_splits))
      self.ctx.launch(self.k_df2_swared, (1, M, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQQii", s["df2_swa_po"], s["df2_swa_ml"], s["df2_h16_b"], s["df2_hi8"], s["df2_hsc"], M, swa_splits))
      self._w8a8(dl["o_proj"], s["df2_hi8"], s["df2_hsc"], s["df2_q"], M, self.H, self.H)
      self.ctx.launch(self.k_df2_cfin, (self.H // 128, M, 1), (128, 1, 1), 0,
                      struct.pack("<QQQQi", s["df2_q"], s["df2_coef"], dl["ac_base"], s["df2_res"], M))
      mark("df2_attn")

      # MLP sublayer
      self.ctx.launch(self.k_df2_norm, (1, M, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQQii", s["df2_res"], dl["pa_ln"], s["df2_h16"], s["df2_hi8"], s["df2_hsc"], M, 1))
      self._w8a8(dl["mc_proj"], s["df2_hi8"], s["df2_hsc"], s["df2_coef"], M, self.H, 512)
      self.ctx.launch(self.k_df2_cprep, (1, M, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQQQi", s["df2_h16"], s["df2_coef"], dl["mc_base"], s["df2_h16_b"], s["df2_hi8"], s["df2_hsc"], M))
      self._w8a8(dl["gate"], s["df2_hi8"], s["df2_hsc"], s["df2_g"], M, self.H, self.DF2_I)
      self._w8a8(dl["up"],   s["df2_hi8"], s["df2_hsc"], s["df2_u"], M, self.H, self.DF2_I)
      self.ctx.launch(self.k_df2_swiglu, (1, M, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQii", s["df2_g"], s["df2_u"], s["df2_mlp_i8"], s["df2_mlp_sc"], M, self.DF2_I))
      self._w8a8(dl["down"], s["df2_mlp_i8"], s["df2_mlp_sc"], s["df2_q"], M, self.DF2_I, self.H)
      self.ctx.launch(self.k_df2_cfin, (self.H // 128, M, 1), (128, 1, 1), 0,
                      struct.pack("<QQQQi", s["df2_q"], s["df2_coef"], dl["mc_base"], s["df2_res"], M))
      mark("df2_mlp")

    # Final norm + LM head + Top16 + candidate_selector.hidden_projection on rows 1..7!
    self.ctx.launch(self.k_df2_norm, (1, M, 1), (256, 1, 1), 0,
                    struct.pack("<QQQQQii", s["df2_res"], self.df2["norm"], s["df2_h16"], 0, s["df2_hsc"], M, 1))
    d_h_draft = s["df2_h16"] + self.H * 2  # rows 1..7 (7 rows!)
    self._exl3_dense(self.lm_head, d_h_draft, s["logits"], 7, fp32_out=True, ksplit=1)
    mark("df2_lm_head")
    self.ctx.launch(self.k_df2_topk16, (7, 1, 1), (512, 1, 1), 0,
                    struct.pack("<QQQi", s["logits"], s["df2_topv"], s["df2_topi"], self.VOCAB))
    self._f16_gemm(self.df2["sel_hproj"], d_h_draft, s["df2_gate"], 7, self.H, self.DF2_SEL_RANK, out_f16=1)
    self.ctx.launch(self.k_df2_packbar1, (1, 1, 1), (256, 1, 1), 0,
                    struct.pack("<QQQQii", s["df2_topv"], s["df2_topi"], s["df2_gate"], s["df2_pack"], 7, self.DF2_SEL_RANK))
    mark("df2_topk_pack")

  def _get_graph(self, key):
    if key in self.graphs:
      return self.graphs[key]
    assert not self.ctx.pending
    if key == "m1":
      self._emit_forward(1, compute_logits=True, write_recurrent=True, capture_taps=self.has_df2)
      if self.has_df2:
        self._emit_df2_ctx_append(1, ind_m=False)
    elif key == "verify8":
      self._emit_forward(8, compute_logits=True, write_recurrent=False, capture_taps=True)
    elif key == "commit_draft":
      self._emit_commit_and_df2_draft()
    elif key[0] == "pf":
      _, M, do_df2, do_logits = key
      self._emit_forward(M, compute_logits=do_logits, write_recurrent=True, capture_taps=do_df2)
      if do_df2:
        self._emit_df2_ctx_append(M, ind_m=False)
    else:
      raise ValueError(key)
    recs = self.ctx.pending
    self.ctx.pending = []
    va = self.ctx.graph_instantiate(recs)
    self.graphs[key] = va
    return va

  # --------------------------------------------------------------------------
  # High-level Execution APIs (Prefill, Step M=1, Generate Base, Generate DFlash-2)
  # --------------------------------------------------------------------------
  def _upload_emb_ple(self, sub: np.ndarray, commit_len: int):
    m = len(sub)
    self.host.prepare_step(0, sub, commit_len, self._h_ep[:m], self._h_ep[m:2*m])
    self.ctx.ace.h2d(self.s["emb_ple"], memoryview(self._h_ep[:2*m]).cast("B"))

  def prefill(self, token_ids: list[int]) -> int:
    self.reset_state()
    n = len(token_ids)
    assert n > 0
    arr = np.asarray(token_ids, dtype=np.int32)
    C = self.prefill_chunk
    df2_start = max(0, n - self.DF2_SWA)

    pos = 0
    while pos < n:
      rem = n - pos
      if rem >= C:
        m = C
      elif rem >= 64 and C > 64:
        m = 64
      elif rem >= 16:
        m = 16
      else:
        m = 1
      is_last = (pos + m == n)
      do_df2 = self.has_df2 and (pos + m > df2_start)
      sub = arr[pos:pos + m]
      self._upload_emb_ple(sub, m)
      self._set_state(pos, df2_ctx_pos=pos, n_acc=m)

      if m == 1 and is_last:
        g = self._get_graph("m1")
      else:
        g = self._get_graph(("pf", m, do_df2, is_last))
      self.ctx.graph_launch(g)
      self.ctx.synchronize()
      pos += m
      if do_df2:
        self.df2_ctx_len = pos

    self.pos = n
    return int(self._read_out_ids(1)[0])

  def step_m1(self, tok_id: int) -> int:
    t_arr = np.array([tok_id], dtype=np.int32)
    self.host.prepare_step(0, t_arr, 1, self._h_ep[:1], self._h_ep[1:2])
    g = self._get_graph("m1")
    self._launch_chained_sync(
      [(self.s["emb_ple"], 2 * self.H * 2), (self.d_state, 16)],
      [memoryview(self._h_ep[:2]).cast("B"), struct.pack("<iiii", self.pos, self.pos, 1, 0)],
      g,
    )
    self.pos += 1
    if self.has_df2:
      self.df2_ctx_len = self.pos
    return int(self._read_out_ids(1)[0])

  def generate_base(self, prompt_ids: list[int], max_new: int = 128, stop_on_eos: bool = True):
    t0 = time.perf_counter()
    nxt = self.prefill(prompt_ids)
    t_pf = time.perf_counter() - t0
    out = [nxt]
    t1 = time.perf_counter()
    for _ in range(max_new - 1):
      if stop_on_eos and nxt in self.STOP_IDS: break
      nxt = self.step_m1(nxt)
      out.append(nxt)
    t_dec = time.perf_counter() - t1
    return out, t_pf, t_dec

  def _df2_draft_only(self, anchor_tok: int, commit_n_acc: int, commit_pos: int) -> np.ndarray:
    # Only decode & upload row 0 (4 KB) + 16B d_state; fused 1-submit h2d_pre(nxt) + d2h_collect!
    self._h_df2_tok1[0] = anchor_tok
    self.host.decode_embed(self._h_df2_tok1, self._h_df2_emb[:1])
    g = self._get_graph("commit_draft")
    raw = self._launch_chained_d2h(
      [(self.s["df2_emb"], self.H * 2), (self.d_state, 16)],
      [memoryview(self._h_df2_emb[:1]).cast("B"), struct.pack("<iiii", self.pos, commit_pos, commit_n_acc, 0)],
      g, self.s["df2_pack"], 7 * 16 * 8 + 7 * 256 * 2,
    )
    top_v = np.frombuffer(raw, dtype=np.float32, count=7 * 16, offset=0)
    top_i = np.frombuffer(raw, dtype=np.int32,   count=7 * 16, offset=7 * 16 * 4)
    gate  = np.frombuffer(raw, dtype=np.uint16,  count=7 * 256, offset=7 * 16 * 8)
    self.host.df2_select(top_v, top_i, gate, anchor_tok, 7, self._h_draft_out)
    return self._h_draft_out.copy()

  def generate_dflash2(self, prompt_ids: list[int], max_new: int = 128, stop_on_eos: bool = True):
    assert self.has_df2
    t0 = time.perf_counter()
    anchor = self.prefill(prompt_ids)
    t_pf = time.perf_counter() - t0
    out = [anchor]
    if stop_on_eos and anchor in self.STOP_IDS:
      return out, t_pf, 0.0, 0, 0.0

    t1 = time.perf_counter()
    drafts = self._df2_draft_only(anchor, commit_n_acc=0, commit_pos=self.pos)
    rounds = 0
    acc_total = 0

    g_ver = self._get_graph("verify8")
    blk_toks = np.empty(8, dtype=np.int32)

    while len(out) < max_new:
      blk_toks[0] = anchor
      blk_toks[1:] = drafts
      # Compute emb + PLE WITHOUT committing host ngram history yet; zero-wait chained h2d_pre -> verify8!
      self.host.prepare_step(0, blk_toks, 0, self._h_ep[:8], self._h_ep[8:16])
      old_pos = self.pos
      self._launch_chained_sync(
        [(self.s["emb_ple"], 16 * self.H * 2), (self.d_state, 16)],
        [memoryview(self._h_ep[:16]).cast("B"), struct.pack("<iiii", old_pos, old_pos, 0, 0)],
        g_ver,
      )

      ver_ids = self._read_out_ids(8)
      # Greedy verification (100% lossless!)
      n_acc = 1
      hit_eos = False
      for k in range(7):
        if ver_ids[k] == int(drafts[k]):
          n_acc += 1
          if stop_on_eos and ver_ids[k] in self.STOP_IDS:
            hit_eos = True
            break
        else:
          break

      # Accepted tokens are blk_toks[0..n_acc-1]; bonus token is ver_ids[n_acc - 1]!
      bonus = int(ver_ids[n_acc - 1])
      self.host.commit_slot(0, blk_toks, n_acc)
      self.pos += n_acc
      self.df2_ctx_len = self.pos
      rounds += 1
      acc_total += n_acc

      # Append newly emitted tokens (drafts[0..n_acc-2] + bonus)
      for k in range(n_acc - 1):
        out.append(int(drafts[k]))
      if not hit_eos and len(out) < max_new:
        out.append(bonus)
        if stop_on_eos and bonus in self.STOP_IDS:
          hit_eos = True

      if hit_eos or len(out) >= max_new:
        # Commit final accepted tokens cleanly (no further draft needed)
        self._set_state(self.pos, df2_ctx_pos=old_pos, n_acc=n_acc)
        self.ctx.graph_launch(self._get_graph("commit_draft"))
        self.ctx.synchronize()
        break

      anchor = bonus
      # Fused commit(n_acc @ old_pos) + DFlash-2 ctx append + DFlash-2 draft(anchor @ self.pos)!
      drafts = self._df2_draft_only(anchor, commit_n_acc=n_acc, commit_pos=old_pos)

    t_dec = time.perf_counter() - t1
    mean_acc = acc_total / max(1, rounds)
    return out[:max_new], t_pf, t_dec, rounds, mean_acc


  def profile_in_graph(self, M: int = 8, pos_sim: int = 2048):
    """EXACT in-graph GPU hardware nanosecond profiler via QMD release timestamps (ZERO USB distortion!)."""
    self.reset_state()
    toks = np.arange(100, 100 + M, dtype=np.int32)
    self._upload_emb_ple(toks, 0)
    self._set_state(pos_sim, df2_ctx_pos=pos_sim, n_acc=min(M, 5))
    self.ctx.synchronize()

    # Reset event ring so timestamps never wrap inside a single profiled graph
    if hasattr(self.ctx, "ev_next"):
      self.ctx.ev_next = 0
      self.ctx.ev_last = None
    assert not self.ctx.pending
    ev_log = []
    self._emit_forward(M, compute_logits=(M <= 8), write_recurrent=(M != 8), capture_taps=(M <= 8 and self.has_df2), ev_log=ev_log)
    recs, self.ctx.pending = self.ctx.pending, []
    va = self.ctx.graph_instantiate(recs)
    self.ctx.graph_launch(va); self.ctx.synchronize()  # warmup
    t0 = time.perf_counter()
    self.ctx.graph_launch(va); self.ctx.synchronize()
    wall_ms = (time.perf_counter() - t0) * 1000.0

    # Aggregate GPU hardware ns deltas per stage tag
    from collections import defaultdict
    acc_ns = defaultdict(int)
    cnts = defaultdict(int)
    t_prev = self.ctx.event_time(ev_log[0][1])
    t_start = t_prev
    for tag, slot in ev_log[1:]:
      t_cur = self.ctx.event_time(slot)
      acc_ns[tag] += max(0, t_cur - t_prev)
      cnts[tag] += 1
      t_prev = t_cur
    tot_gpu_ms = (t_prev - t_start) * 1e-6
    self.ctx.free(va)

    print(f"\n=== IN-GRAPH GPU CLOCK PROFILE M={M} (pos={pos_sim}) | GPU={tot_gpu_ms:.2f} ms | Wall={wall_ms:.2f} ms (USB={wall_ms-tot_gpu_ms:.2f} ms) ===")
    for tag, ns in sorted(acc_ns.items(), key=lambda kv: -kv[1]):
      ms = ns * 1e-6
      print(f"  {tag:16s} ({cnts[tag]:2d}x): {ms:6.2f} ms  ({100.0*ms/max(tot_gpu_ms,1e-6):5.1f}%)")

    if M == 8 and self.has_df2:
      if hasattr(self.ctx, "ev_next"):
        self.ctx.ev_next = 0; self.ctx.ev_last = None
      ev_cd = []
      self.ctx.launch(self.k_zero_u32, (1, 1, 1), (32, 1, 1), 0, struct.pack("<QQ", self.s["locks"], 1))
      ev_cd.append(("start", self.ctx.event_record()))
      self._emit_commit_and_df2_draft(ev_log=ev_cd)
      recs, self.ctx.pending = self.ctx.pending, []
      va_cd = self.ctx.graph_instantiate(recs)
      self.ctx.graph_launch(va_cd); self.ctx.synchronize()
      t0 = time.perf_counter()
      self.ctx.graph_launch(va_cd); self.ctx.synchronize()
      cd_wall = (time.perf_counter() - t0) * 1000.0
      cd_ns = defaultdict(int); cd_cnt = defaultdict(int)
      tp = self.ctx.event_time(ev_cd[0][1]); ts0 = tp
      for tag, slot in ev_cd[1:]:
        tc = self.ctx.event_time(slot)
        cd_ns[tag] += max(0, tc - tp); cd_cnt[tag] += 1; tp = tc
      cd_gpu = (tp - ts0) * 1e-6
      self.ctx.free(va_cd)
      print(f"\n=== IN-GRAPH COMMIT + DFLASH-2 DRAFT | GPU={cd_gpu:.2f} ms | Wall={cd_wall:.2f} ms ===")
      for tag, ns in sorted(cd_ns.items(), key=lambda kv: -kv[1]):
        ms = ns * 1e-6
        print(f"  {tag:16s} ({cd_cnt[tag]:2d}x): {ms:6.2f} ms  ({100.0*ms/max(cd_gpu,1e-6):5.1f}%)", flush=True)

  def profile_waterfall(self, M: int = 8, pos_sim: int = 2048):
    """Measure exact per-stage GPU wall time (ms) across all 40 layers + DFlash-2!"""
    self.reset_state()
    toks = np.arange(100, 100 + M, dtype=np.int32)
    self.host.prepare_step(0, toks, 0, self._h_emb[:M], self._h_ple[:M])
    self.ctx.ace.h2d(self.s["emb"],     self._h_emb[:M].tobytes())
    self.ctx.ace.h2d(self.s["ple_emb"], self._h_ple[:M].tobytes())
    self._set_state(pos_sim, df2_ctx_pos=pos_sim, n_acc=min(M, 5))
    self.ctx.synchronize()

    # Measure full graph times first
    g_key = "m1" if M == 1 else "verify8"
    g = self._get_graph(g_key)
    self.ctx.graph_launch(g); self.ctx.synchronize()  # warmup
    t0 = time.perf_counter()
    for _ in range(10):
      self.ctx.graph_launch(g); self.ctx.synchronize()
    full_ms = (time.perf_counter() - t0) * 100.0

    cd_ms = 0.0
    if self.has_df2:
      gcd = self._get_graph("commit_draft")
      self.ctx.graph_launch(gcd); self.ctx.synchronize()
      t0 = time.perf_counter()
      for _ in range(10):
        self.ctx.graph_launch(gcd); self.ctx.synchronize()
      cd_ms = (time.perf_counter() - t0) * 100.0

    # Per-component eager timing on representative layers (GDN L0, QSA L3, MoE L0, Final+LM, DF2)
    s = self.s
    ks_dense = 2 if M == 1 else 1
    qsa_splits = 16 if M == 1 else (4 if M <= 8 else 1)
    def time_op(fn, iters=10):
      fn(); self.ctx.synchronize()
      ts = time.perf_counter()
      for _ in range(iters): fn()
      self.ctx.synchronize()
      return (time.perf_counter() - ts) * 1000.0 / iters

    l_gdn, l_qsa = self.layers[0], self.layers[3]
    t_hc_norm = time_op(lambda: self.ctx.launch(self.k_gr_norm, (1, M, 1), (256, 1, 1), 0,
                        struct.pack("<QQQQQQQi", s["streams"], s["y_sub"], s["hc_post4"], l_gdn["ahc"]["norm"],
                                    s["normed_f16"], s["normed_i8"], s["normed_xsc"], M)))
    t_hc_down = time_op(lambda: self._w8a8((l_gdn["ahc"]["down_i8"], l_gdn["ahc"]["down_sc"]),
                        s["normed_i8"], s["normed_xsc"], s["hc_t256"], M, self.HC_DIM, self.HC_R, 0.25, 1, 0))
    t_hc_inj  = time_op(lambda: self._f16_gemm(l_gdn["ahc"]["inject"], s["normed_f16"], s["hc_post4"], M, self.HC_DIM, self.HC_M, 0.25, 3, 0))
    t_hc_q256 = time_op(lambda: self.ctx.launch(self.k_q_f32_i8, (1, M, 1), (256, 1, 1), 0,
                        struct.pack("<QQQii", s["hc_t256"], s["hc_t256_i8"], s["hc_t256_sc"], M, self.HC_R)))
    t_hc_up   = time_op(lambda: self.ctx.launch(self.k_gr_up_mix, (self.H // 8, (M + 15) // 16, 1), (128, 1, 1), 0,
                        struct.pack("<QQQQQQi", l_gdn["ahc"]["up_i8"], l_gdn["ahc"]["up_sc"], s["hc_t256_i8"],
                                    s["hc_t256_sc"], s["normed_f16"], s["x_mixed"], M)))

    t_gdn_dense = time_op(lambda: (
      self._exl3_dense(l_gdn["gdn_qkv"], s["x_mixed"], s["gdn_qkv_raw"], M, True, ks_dense),
      self._exl3_dense(l_gdn["gdn_z"],   s["x_mixed"], s["gdn_z"],       M, True, ks_dense),
      self._f16_gemm(l_gdn["gdn_a"], s["x_mixed"], s["gdn_a"], M, self.H, self.GDN_VH),
      self._f16_gemm(l_gdn["gdn_b"], s["x_mixed"], s["gdn_b"], M, self.H, self.GDN_VH),
      self._exl3_dense(l_gdn["gdn_out"], s["gdn_out_f16"], s["y_sub"], M, True, ks_dense),
    ))
    t_gdn_rec = time_op(lambda: (
      self.ctx.launch(self.k_gdn_conv, (self.GDN_QKV // 128, 1, 1), (128, 1, 1), 0,
                      struct.pack("<QQQQQii", s["gdn_qkv_raw"], self.gdn_cs[0], l_gdn["gdn_conv"], s["gdn_qkv"], 0, M, 0)),
      self.ctx.launch(self.k_gdn_delta, (self.GDN_VH, 4, 1), (128, 1, 1), 0,
                      struct.pack("<QQQQQQQii", s["gdn_qkv"], s["gdn_b"], s["gdn_a"], l_gdn["gdn_dt"], l_gdn["gdn_alog"], self.gdn_S[0], s["gdn_out_raw"], M, 0)),
      self.ctx.launch(self.k_gdn_norm, (self.GDN_VH, M, 1), (32, 1, 1), 0,
                      struct.pack("<QQQQi", s["gdn_out_raw"], s["gdn_z"], l_gdn["gdn_norm"], s["gdn_out_f16"], M)),
    ))

    kv0 = self.qsa_kv[0]
    t_qsa_dense = time_op(lambda: (
      self._exl3_dense(l_qsa["qsa_q"],   s["x_mixed"], s["qsa_qg"],  M, True, ks_dense),
      self._exl3_dense(l_qsa["qsa_k"],   s["x_mixed"], s["qsa_k"],   M, True, 1),
      self._exl3_dense(l_qsa["qsa_v"],   s["x_mixed"], s["qsa_v"],   M, True, 1),
      self._exl3_dense(l_qsa["qsa_iqk"], s["x_mixed"], s["qsa_iqk"], M, True, 1),
      self._exl3_dense(l_qsa["qsa_o"],   s["qsa_o_f16"], s["y_sub"], M, True, ks_dense),
    ))
    t_qsa_attn = time_op(lambda: (
      self.ctx.launch(self.k_qsa_store, (self.QSA_QH + self.QSA_KVH, M, 1), (32, 1, 1), 0,
                      struct.pack("<QQQQQQQQQQQQQQiiif", s["qsa_qg"], s["qsa_k"], s["qsa_v"], l_qsa["qsa_qnorm"], l_qsa["qsa_knorm"],
                                  s["qsa_qh32"], s["qsa_gate"], kv0["kb"], kv0["vb"], kv0["ks"], kv0["vs"], kv0["kr"], kv0["vr"],
                                  self.d_state, M, self.n_sinks, self.n_recent, self.comp_a)),
      self.ctx.launch(self.k_idx_score, (64, M, 1), (128, 1, 1), 0,
                      struct.pack("<QQQQii", s["qsa_iq"], kv0["ip"], s["qsa_scores"], self.d_state, M, self.max_blocks)),
      self.ctx.launch(self.k_idx_sel, (M, 1, 1), (32, 1, 1), 0,
                      struct.pack("<QQQii", s["qsa_scores"], s["qsa_sel"], self.d_state, M, self.max_blocks)),
      self.ctx.launch(self.k_qsa_attn, (self.QSA_KVH, M, qsa_splits), (256, 1, 1), 0,
                      struct.pack("<QQQQQQQQQQQiiiifi", s["qsa_qh32"], kv0["kb"], kv0["vb"], kv0["ks"], kv0["vs"], kv0["kr"], kv0["vr"],
                                  s["qsa_sel"], s["qsa_part_o"], s["qsa_part_ml"], self.d_state, M, qsa_splits, self.n_sinks, self.n_recent, self.comp_a, 1)),
      self.ctx.launch(self.k_qsa_red, (self.QSA_QH, M, 1), (32, 1, 1), 0,
                      struct.pack("<QQQQii", s["qsa_part_o"], s["qsa_part_ml"], s["qsa_gate"], s["qsa_o_f16"], M, qsa_splits)),
    ))

    t_rt_sh = time_op(lambda: (
      self._f16_gemm(l_gdn["router"], s["x_mixed"], s["rt_logits"], M, self.H, self.NE),
      self._f16_gemm(l_gdn["sh_gate_w"], s["x_mixed"], s["sh_gate_s"], M, self.H, 1, act=2),
      self.ctx.launch(self.k_router, (M, 1, 1), (32, 1, 1), 0, struct.pack("<QQQi", s["rt_logits"], s["topk_ids"], s["topk_ws"], M)),
      self._exl3_dense(l_gdn["sh_gate"], s["x_mixed"], s["sh_g"], M, False, 1),
      self._exl3_dense(l_gdn["sh_up"],   s["x_mixed"], s["sh_u"], M, False, 1),
      self.ctx.launch(self.k_swiglu, ((M * self.FF + 255) // 256, 1, 1), (256, 1, 1), 0, struct.pack("<QQQi", s["sh_g"], s["sh_u"], s["sh_act"], M * self.FF)),
      self._exl3_dense(l_gdn["sh_down"], s["sh_act"], s["sh_y"], M, True, 1),
    ))

    # Populate realistic topk_ids for MoE timing
    rng_ids = np.random.default_rng(42).integers(0, self.NE, size=(M, 8), dtype=np.int32)
    self.ctx.ace.h2d(s["topk_ids"], rng_ids.tobytes())
    self.ctx.synchronize()
    smem_moe = exl3_smem_bytes(128, 3, False)
    def run_moe():
      if M == 1:
        for pk, cv in [("moe_gate_proj", s["moe_g"]), ("moe_up_proj", s["moe_u"])]:
          tr, su, sv, K, N, su16 = l_gdn[pk]
          self.ctx.launch(self.k_moe_m1_f16, ((N // 128) * 8, 1, 1), (128, 1, 1), smem_moe,
                          struct.pack("<QQQQiiiiQQQQ", s["x_mixed"], tr, cv, s["topk_ids"], 8, 0, K, N, su16, s["locks"], su, sv))
        self.ctx.launch(self.k_swiglu, ((8 * self.FF + 255) // 256, 1, 1), (256, 1, 1), 0, struct.pack("<QQQi", s["moe_g"], s["moe_u"], s["moe_act"], 8 * self.FF))
        tr, su, sv, K, N, su16 = l_gdn["moe_down_proj"]
        self.ctx.launch(self.k_moe_m1_f32, ((N // 128) * 8, 1, 1), (128, 1, 1), smem_moe,
                        struct.pack("<QQQQiiiiQQQQ", s["moe_act"], tr, s["moe_y"], s["topk_ids"], 8, 1, K, N, su16, s["locks"], su, sv))
      else:
        mg = min(384, M * 8)
        self.ctx.launch(self.k_moe_group, (1, 1, 1), (256, 1, 1), 0, struct.pack("<QQi", s["topk_ids"], s["grp_meta"], M * 8))
        for pk, cv in [("moe_gate_proj", s["moe_g"]), ("moe_up_proj", s["moe_u"])]:
          tr, su, sv, K, N, su16 = l_gdn[pk]
          self.ctx.launch(self.k_moe_grp_f16, ((N // 128) * mg, 1, 1), (128, 1, 1), smem_moe,
                          struct.pack("<QQQQiiiiQQQQ", s["x_mixed"], tr, cv, s["grp_meta"], 8, 0, K, N, su16, s["locks"], su, sv))
        self.ctx.launch(self.k_swiglu, ((M * 8 * self.FF + 255) // 256, 1, 1), (256, 1, 1), 0, struct.pack("<QQQi", s["moe_g"], s["moe_u"], s["moe_act"], M * 8 * self.FF))
        tr, su, sv, K, N, su16 = l_gdn["moe_down_proj"]
        self.ctx.launch(self.k_moe_grp_f32, ((N // 128) * mg, 1, 1), (128, 1, 1), smem_moe,
                        struct.pack("<QQQQiiiiQQQQ", s["moe_act"], tr, s["moe_y"], s["grp_meta"], 8, 1, K, N, su16, s["locks"], su, sv))
    t_moe = time_op(run_moe)
    t_lm = time_op(lambda: (
      self._exl3_dense(self.lm_head, s["x_mixed"], s["logits"], M, True, 1),
      self.ctx.launch(self.k_argmax, (M, 1, 1), (512, 1, 1), 0, struct.pack("<QQii", s["logits"], self.d_out_ids, M, self.VOCAB)),
    ))

    print(f"\n=== GPU WATERFALL M={M} (pos_sim={pos_sim}) ===")
    print(f"  Full graph '{g_key}':     {full_ms:6.2f} ms" + (f" | commit+df2_draft: {cd_ms:5.2f} ms | sum={full_ms+cd_ms:6.2f} ms" if self.has_df2 else ""))
    print(f"  81x HC total:             {81*(t_hc_norm+t_hc_down+t_hc_inj+t_hc_q256+t_hc_up):6.2f} ms  "
          f"(norm={81*t_hc_norm:.2f} down={81*t_hc_down:.2f} inj={80*t_hc_inj:.2f} q256={81*t_hc_q256:.2f} up={81*t_hc_up:.2f})")
    print(f"  30x GDN dense (7b+a/b):   {30*t_gdn_dense:6.2f} ms")
    print(f"  30x GDN conv+delta+norm:  {30*t_gdn_rec:6.2f} ms")
    print(f"  10x QSA dense (7b):       {10*t_qsa_dense:6.2f} ms")
    print(f"  10x QSA kv+idx+attn:      {10*t_qsa_attn:6.2f} ms")
    print(f"  40x Router + Shared MoE:  {40*t_rt_sh:6.2f} ms")
    print(f"  40x Routed 3b MoE:        {40*t_moe:6.2f} ms")
    print(f"  1x  LM Head (4b+argmax):  {t_lm:6.2f} ms", flush=True)


def format_chat(tok, user_msg: str, enable_thinking: bool = False) -> list[int]:
  if enable_thinking:
    prompt = f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n<think>\n"
  else:
    prompt = f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
  return tok.encode(prompt).ids


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--kv-mode", default="q4", choices=["q4", "k3v2"])
  ap.add_argument("--max-ctx", type=int, default=204800)
  ap.add_argument("--ngram-mb", type=int, default=2048)
  ap.add_argument("--prefill-chunk", type=int, default=128)
  ap.add_argument("--test-lossless", action="store_true")
  ap.add_argument("--profile", action="store_true")
  ap.add_argument("--bench", action="store_true")
  ap.add_argument("--niah-200k", action="store_true")
  ap.add_argument("--prompt", default="Write a Python function to compute the 20th Fibonacci number and explain its time complexity in 3 sentences.")
  ap.add_argument("--max-new", type=int, default=128)
  args = ap.parse_args()

  r = Qwen4Runner(kv_mode=args.kv_mode, max_ctx=args.max_ctx,
                  ngram_cache_mb=args.ngram_mb, prefill_chunk=args.prefill_chunk)

  # Warmup graphs once
  pids = format_chat(r.tok, args.prompt, enable_thinking=False)
  out_base, t_pf, t_dec = r.generate_base(pids, max_new=args.max_new)
  text_base = r.tok.decode(out_base)
  print(f"\n=== BASE M=1 ({len(pids)} prompt -> {len(out_base)} gen) ===")
  print(f"Prefill: {len(pids)/t_pf:.1f} tok/s ({t_pf*1000:.1f} ms) | Decode: {(len(out_base)-1)/max(t_dec,1e-6):.1f} tok/s ({t_dec*1000:.1f} ms)")
  print(f"Output:\n{text_base}\n", flush=True)

  if args.test_lossless and r.has_df2:
    out_df, t_pf2, t_dec2, rnds, macc = r.generate_dflash2(pids, max_new=args.max_new)
    match = sum(1 for a, b in zip(out_base, out_df) if a == b)
    print(f"=== DFLASH-2 LOSSLESS CHECK ({match}/{len(out_base)} EXACT MATCH) ===")
    print(f"Decode: {(len(out_df)-1)/max(t_dec2,1e-6):.1f} tok/s | rounds={rnds} | mean_acc={macc:.2f} tok/rnd")
    if match != len(out_base):
      for i, (a, b) in enumerate(zip(out_base, out_df)):
        if a != b:
          print(f"  FIRST DIFF at idx {i}: base={a} ({r.tok.decode([a])!r}) vs df2={b} ({r.tok.decode([b])!r})")
          break
    # Second timed run (warm graphs + warm Engram!)
    out_df2, _, t_dec3, rnds3, macc3 = r.generate_dflash2(pids, max_new=args.max_new)
    print(f"=== DFLASH-2 WARM RUN: {(len(out_df2)-1)/max(t_dec3,1e-6):.1f} tok/s | mean_acc={macc3:.2f} | match={out_df2==out_base} ===", flush=True)

  if args.profile:
    r.profile_in_graph(M=1, pos_sim=2048)
    r.profile_in_graph(M=8, pos_sim=2048)
    r.profile_in_graph(M=8, pos_sim=200000)
    r.profile_in_graph(M=64, pos_sim=2048)
    r.profile_in_graph(M=128, pos_sim=2048)
    r.profile_in_graph(M=128, pos_sim=200000)

  if args.bench:
    workloads = [
      ("Prose", "Explain in detail how modern GPUs hide memory latency using warps, tensor cores, and shared memory tiling.", False),
      ("Code",  "Write a complete, well-commented C++17 lock-free single-producer single-consumer ring buffer class with push, pop, and memory orderings.", False),
      ("Math",  "Solve step by step: Find all positive integers n such that n^2 + 3n + 5 is divisible by 121, and prove your answer.", True),
    ]
    print("\n=== DECODE BENCHMARKS (DFlash-2 BLK=8, Warm) ===")
    for name, pr, th in workloads:
      w_ids = format_chat(r.tok, pr, enable_thinking=th)
      # Warm once
      r.generate_dflash2(w_ids, max_new=256)
      o, tpf, tdc, rn, ma = r.generate_dflash2(w_ids, max_new=256)
      tps = (len(o) - 1) / max(tdc, 1e-6)
      print(f"  {name:6s}: {tps:6.1f} tok/s | mean_acc={ma:.2f} | {len(o)} toks in {tdc*1000:.0f} ms ({rn} rnds)", flush=True)

    print("\n=== PREFILL BENCHMARKS ===")
    base_txt = ("The quick brown fox jumps over the lazy dog near the quiet river bank while engineers optimize Blackwell CUDA kernels for sparse attention. " * 200)
    base_ids = r.tok.encode(base_txt).ids
    for plen in (1024, 4096, 16384):
      p_ids = (base_ids * ((plen // len(base_ids)) + 2))[:plen]
      t0 = time.perf_counter()
      r.prefill(p_ids)
      dt = time.perf_counter() - t0
      print(f"  Prefill {plen:6d} toks: {plen/dt:7.1f} tok/s ({dt:.2f}s)", flush=True)

  if args.niah_200k:
    print("\n=== 200K NEEDLE-IN-A-HAYSTACK (200,000 tokens!) ===")
    filler = r.tok.encode("In distributed systems engineering, careful profiling of memory hierarchies and bandwidth bounds enables high throughput across heterogeneous interconnects. ").ids
    needle = r.tok.encode("\n\nIMPORTANT SECRET FACT: The secret vault override passcode for Project Aurora is EMERALD-FALCON-9472.\n\n").ids
    q_tail = r.tok.encode("\n\nBased on the text above, what is the exact secret vault override passcode for Project Aurora?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n").ids
    q_head = r.tok.encode("<|im_start|>user\nRead the following long document carefully and remember every detail.\n\n").ids
    target_len = 200000
    body_len = target_len - len(q_head) - len(needle) - len(q_tail)
    half = body_len // 2
    hay = (filler * ((body_len // len(filler)) + 2))
    prompt_200k = q_head + hay[:half] + needle + hay[half:body_len] + q_tail
    print(f"  Prefilling {len(prompt_200k):,} tokens (needle at ~{half:,})...", flush=True)
    t0 = time.perf_counter()
    o, t_pf, t_dc, rn, ma = r.generate_dflash2(prompt_200k, max_new=32)
    ans = r.tok.decode(o)
    passed = "EMERALD-FALCON-9472" in ans
    print(f"  200K Prefill: {len(prompt_200k)/t_pf:.1f} tok/s ({t_pf:.1f}s) | Decode@200K: {(len(o)-1)/max(t_dc,1e-6):.1f} tok/s (mean_acc={ma:.2f})")
    print(f"  Answer: {ans!r} -> {'PASS!' if passed else 'FAIL'}", flush=True)

  r.host.close()
  r.st.close()
  if r.st_df2: r.st_df2.close()

if __name__ == "__main__":
  main()
