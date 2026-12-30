#!/usr/bin/env python3
"""
run_cascade3.py - 100%-Resident NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (EXL3 SC-3.0bpw-H5)
+ Causal DFlash-2 (EXL3 8.0bpw, BLK=8, adaptive dyn:7:tau) + Mac mini M4 NEON Host Embeddings/Selector
+ Full 1,048,576 (1M) Native Context Q4/Q8 Paged Hadamard-32 NoPE Attention
on a single RTX 5060 Ti 16GB USB4 + Mac mini M4.
"""
import argparse, ctypes, fcntl, json, math, os, struct, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import tokenizers
import tinygrad
import tinygrad.runtime.ops_nv as onv
import tgcu

MODEL_DIR = Path.home() / "models/nemotron-cascade-3-30b-a3b-exl3-sc3.0bpw"
DFLASH_DIR = Path.home() / "models/nemotron-cascade-3-30b-a3b-dflash2-exl3-8bpw"
_HERE = Path(__file__).resolve().parent
CUBIN_DIR = (_HERE / "cubins") if (_HERE / "cubins/cascade3_ops_sm120.cubin").exists() else (Path.home() / "b5060")
HOST_DYLIB = (_HERE / "host/libcascade3_host.dylib") if (_HERE / "host/libcascade3_host.dylib").exists() else (Path.home() / "b5060/libcascade3_host.dylib")

def align256(n: int) -> int:
  return (n + 255) & ~255

def page_bytes(bits: int) -> int:
  if bits == 16:
    return 32 * 128 * 2
  return 32 * 4 * bits * 4 + 32 * 4 * 2  # 2304 B for Q4, 4352 B for Q8

def exl3_smem_bytes(tn: int, bits: int, half_k: bool = False) -> int:
  stages = 3 if (tn == 128 or bits <= 4) else 2
  tile_u16 = 16 * bits + (8 if half_k else 0)
  sh_a = 2 * 16 * 128 * 2
  sh_b = stages * 4 * (tn // 16) * (tile_u16 // 8) * 16
  epi = 16 * tn * 4
  return max(sh_a + sh_b, epi)

def bf16_bytes_to_f32_bytes(raw: bytes) -> bytes:
  u16 = np.frombuffer(raw, dtype=np.uint16)
  return (u16.astype(np.uint32) << 16).view(np.float32).tobytes()

def bf16_bytes_to_f16_bytes(raw: bytes) -> bytes:
  u16 = np.frombuffer(raw, dtype=np.uint16)
  return (u16.astype(np.uint32) << 16).view(np.float32).astype(np.float16).tobytes()

def f16_bytes_to_f32_bytes(raw: bytes) -> bytes:
  return np.frombuffer(raw, dtype=np.float16).astype(np.float32).tobytes()


class SafetensorStore:
  def __init__(self, model_dir: Path, single_file: Path | None = None):
    self.files, self.headers, self.data_off = {}, {}, {}
    F_NOCACHE = 48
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

  def read_f32_bytes(self, key: str) -> bytes:
    raw, dt, _ = self.read_bytes(key)
    if dt == "F32": return raw
    if dt == "BF16": return bf16_bytes_to_f32_bytes(raw)
    if dt == "F16": return f16_bytes_to_f32_bytes(raw)
    raise ValueError(f"Unsupported dtype {dt} for {key}")

  def read_f16_bytes(self, key: str) -> bytes:
    raw, dt, _ = self.read_bytes(key)
    if dt == "F16": return raw
    if dt == "BF16": return bf16_bytes_to_f16_bytes(raw)
    if dt == "F32": return np.frombuffer(raw, dtype=np.float32).astype(np.float16).tobytes()
    raise ValueError(f"Unsupported dtype {dt} for {key}")

  def close(self):
    for f in self.files.values():
      try: f.close()
      except Exception: pass
    self.files.clear()


class Cascade3HostBridge:
  def __init__(self, embed_shard: Path, dflash_dir: Path | None):
    lib = ctypes.CDLL(str(HOST_DYLIB))
    lib.cas_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.cas_create.restype = ctypes.c_void_p
    lib.cas_destroy.argtypes = [ctypes.c_void_p]
    lib.cas_embed_to_f32.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_void_p]
    lib.cas_embed_to_f16.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_void_p]
    lib.cas_df2_select_walk.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                        ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.cas_pread_gather.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                     ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    self.lib = lib
    df_p = str(dflash_dir).encode() if (dflash_dir is not None and dflash_dir.exists()) else b""
    self.h = lib.cas_create(str(embed_shard).encode(), df_p)
    assert self.h, "cas_create failed!"

  def embed_f32(self, toks: np.ndarray, out_f32: np.ndarray):
    self.lib.cas_embed_to_f32(self.h, toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(toks), out_f32.ctypes.data)

  def embed_f16(self, toks: np.ndarray, out_f16: np.ndarray):
    self.lib.cas_embed_to_f16(self.h, toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(toks), out_f16.ctypes.data)

  def df2_select(self, top_v: np.ndarray, top_i: np.ndarray, gate_f16: np.ndarray, anchor: int,
                 k: int, out_d: np.ndarray, out_p: np.ndarray):
    self.lib.cas_df2_select_walk(self.h, top_v.ctypes.data, top_i.ctypes.data, gate_f16.ctypes.data,
                                 anchor, k, out_d.ctypes.data, out_p.ctypes.data)

  def pread_gather(self, fds: np.ndarray, dst_buf: np.ndarray, file_offs: np.ndarray,
                   lens: np.ndarray, dst_offs: np.ndarray):
    self.lib.cas_pread_gather(fds.ctypes.data, dst_buf.ctypes.data, file_offs.ctypes.data,
                              lens.ctypes.data, dst_offs.ctypes.data, len(fds))

  def close(self):
    if getattr(self, "h", None):
      self.lib.cas_destroy(self.h)
      self.h = None


class Cascade3Runner:
  PATTERN = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
  NL = 52
  H = 2688
  VOCAB = 131072
  RMS_EPS = 1e-5
  EOS_ID = 11
  STOP_IDS = {11, 2}

  # Mamba-2
  M_HEADS = 64
  M_HDIM = 64
  M_VDIM = 4096
  M_NGROUPS = 8
  M_STATE = 128
  M_CONVDIM = 6144
  M_PROJ_PAD = 10368

  # MoE
  NE = 128
  TOPK = 6
  MOE_INTER = 1856
  MOE_INTER_PAD = 1920
  SHARED_INTER = 3712
  ROUTED_SCALE = 2.5

  # Attention (NoPE GQA)
  NQ = 32
  NKV = 2
  HD = 128
  SM_SCALE = 1.0 / math.sqrt(128.0)

  # DFlash-2 (Causal, EXL3 8.0bpw)
  DF2_NL = 5
  DF2_I = 7168
  DF2_NQ = 32
  DF2_NKV = 2
  DF2_HD = 128
  DF2_SWA = 2048
  DF2_BLK = 8
  DF2_MASK_ID = 18
  DF2_TAPS = {20: 0, 27: 1, 34: 2, 43: 3, 49: 4}
  DF2_SEL_RANK = 256
  DF2_SEL_K = 16
  DF2_DYN_STRIDE = 768
  DF2_CONV_GROUP = 16
  DF2_ROPE_THETA = 10000000.0
  DF2_EPS = 1e-5

  def __init__(self, model_dir: Path = MODEL_DIR, dflash_dir: Path | None = DFLASH_DIR,
               kv_mode: str = "q4", max_ctx: int = 1048576, prefill_chunk: int = 128,
               use_dflash: bool = True, dyn_tau: float = 0.35, use_gemv: bool = True):
    t0 = time.perf_counter()
    assert kv_mode in ("q4", "q8", "k3v2", "fp16"), f"Unsupported kv_mode={kv_mode}"
    self.model_dir = Path(model_dir)
    self.dflash_dir = Path(dflash_dir) if (use_dflash and dflash_dir is not None) else None
    self.kv_mode = kv_mode
    self.kb, self.vb = {"q4": (4, 4), "q8": (8, 8), "k3v2": (3, 2), "fp16": (16, 16)}[kv_mode]
    self.comp_a = {"q4": 0.40, "q8": 0.0, "k3v2": 0.55, "fp16": 0.0}[kv_mode]
    self.max_ctx = ((max_ctx + 31) // 32) * 32
    self.max_pages = self.max_ctx // 32
    self.prefill_chunk = prefill_chunk
    self.dyn_tau = float(dyn_tau)
    self.use_gemv = bool(use_gemv)
    self.n_sinks = 32
    self.n_recent = 0

    self.tok = tokenizers.Tokenizer.from_file(str(self.model_dir / "tokenizer.json")).compile()
    self.st = SafetensorStore(self.model_dir)
    embed_fn, _ = self.st.info("backbone.embeddings.weight")
    self.has_df2 = (self.dflash_dir is not None and (self.dflash_dir / "model.safetensors").exists())
    self.host = Cascade3HostBridge(self.model_dir / embed_fn, self.dflash_dir if self.has_df2 else None)
    self.st_df2 = SafetensorStore(self.dflash_dir, single_file=self.dflash_dir / "model.safetensors") if self.has_df2 else None

    self.ctx = tgcu.Context()
    self.mod_ops  = tgcu.Module(self.ctx, open(CUBIN_DIR / "cascade3_ops_sm120.cubin", "rb").read())
    self.mod_moe  = tgcu.Module(self.ctx, open(CUBIN_DIR / "cascade3_moe_sm120.cubin", "rb").read())
    self.mod_mg   = tgcu.Module(self.ctx, open(CUBIN_DIR / "cascade3_moe_gemv_sm120.cubin", "rb").read())
    self.mod_exl3 = tgcu.Module(self.ctx, open(CUBIN_DIR / "exl3_splitk_sm120.cubin", "rb").read())
    self.mod_gemv = tgcu.Module(self.ctx, open(CUBIN_DIR / "exl3_gemv_fp32_sm120.cubin", "rb").read())
    self.mod_kv   = tgcu.Module(self.ctx, open(CUBIN_DIR / "kv_paged_tc_sm120.cubin", "rb").read())

    # Resolve Cascade-3 ops kernels
    op = self.mod_ops.kernels
    self.k_rmsnorm       = op["cas_rmsnorm_f32_to_f16"]
    self.k_add_rmsnorm   = op["cas_add_rmsnorm_f32_to_f16"]
    self.k_rmsnorm_f16   = op["cas_rmsnorm_f16_to_f16"]
    self.k_add_f32       = op["cas_add_f32"]
    self.k_f16_to_f32    = op["cas_f16_to_f32"]
    self.k_f32_to_f16    = op["cas_f32_to_f16"]
    self.k_zero_u32      = op["cas_zero_u32"]
    self.k_embed         = op["cas_embed_bf16_to_f32"]
    self.k_m2_conv_dt    = op["cas_mamba2_conv_dt_f32"]
    self.k_m2_conv_com   = op["cas_mamba2_conv_commit_ind"]
    self.k_m2_conv_com23 = op["cas_mamba2_conv_commit_all23"]
    self.k_m2_ssm_scan   = op["cas_mamba2_ssm_scan_f32"]
    self.k_m2_ssm_com    = op["cas_mamba2_ssm_commit_ind"]
    self.k_m2_ssm_com23  = op["cas_mamba2_ssm_commit_all23"]
    self.k_m2_gnorm      = op["cas_mamba2_gated_group_rmsnorm"]
    self.k_moe_rt_dot    = op["cas_moe_router_dot_f16"]
    self.k_moe_rt_sel    = op["cas_moe_router_top6_select"]
    self.k_moe_router    = op["cas_moe_router_top6_f16"]
    self.k_relu2_f32     = op["cas_relu2_pad_f32_to_f16"]
    self.k_relu2_f16     = op["cas_relu2_pad_f16_to_f16"]
    self.k_relu2_ind     = op["cas_relu2_indexed_f16"]
    self.k_moe_reduce    = op["cas_moe_reduce_add_resid"]
    self.k_argmax        = op["cas_argmax_f32"]
    self.k_df2_tap       = op["cas_df2_capture_tap_f32_to_f16"]
    self.k_df2_fill_mask = op["cas_df2_fill_mask_rows_f32"]
    self.k_df2_cprep     = op["cas_df2_dynconv_prep_f16"]
    self.k_df2_cfin      = op["cas_df2_dynconv_fin_add_f32"]
    self.k_df2_rope      = op["cas_df2_head_rmsnorm_rope_f16"]
    self.k_df2_rope_ind  = op["cas_df2_head_rmsnorm_rope_ind_f16"]
    self.k_df2_kv_wr     = op["cas_df2_kv_ring_write_f16"]
    self.k_df2_kv_wr_ind = op["cas_df2_kv_ring_write_ind_f16"]
    self.k_df2_attn_sp   = op["cas_df2_attn_causal_tc_split_ind_f16"]
    self.k_df2_attn_rd   = op["cas_df2_attn_reduce_f16"]
    self.k_df2_swiglu    = op["cas_df2_swiglu_f16"]
    self.k_df2_lin16     = op["cas_df2_linear_f16"]
    self.k_df2_topk16    = op["cas_df2_topk16_f32"]
    self.k_df2_packbar1  = op["cas_df2_pack_bar1"]
    self.k_verify_prep   = op["cas_verify_and_prep_df2"]
    self.k_df2_packfull  = op["cas_df2_pack_bar1_full"]

    # Resolve Paged TC KV kernels
    self.k_kv_qrot = self.mod_kv.kernels["paged_h32_rot_q_f16"]
    self.k_kv_red  = self.mod_kv.kernels["paged_attn_reduce_h32_gate_f16"]
    kv_pat = f"ILi{self.kb}ELi{self.vb}EE"
    for nm, k in self.mod_kv.kernels.items():
      if "paged_kv_store_h32_ind" in nm and kv_pat in nm: self.k_kv_store = k
      if "paged_attn_tc_h32_ind" in nm and kv_pat in nm:  self.k_kv_attn_m1 = k
      if "paged_attn_tc_h32_warp8_ind" in nm and kv_pat in nm: self.k_kv_attn_w8 = k
    assert all(hasattr(self, n) for n in ("k_kv_store", "k_kv_attn_m1", "k_kv_attn_w8")), "Missing KV kernels"

    # Resolve EXL3 Dense + MoE GEMV + MoE MMA kernels
    self.k_moe_group = self.mod_moe.kernels["cas_moe_group_slots_128"]
    self.k_moe_split = self.mod_mg.kernels["cas_moe_group_slots_128_split"]
    self.exl3_sk = {}      # (bits, half_k, fp32, tn, threads) -> kernel
    self.exl3_gemv = {}    # (bits, M, fp32) -> kernel (M in 1, 2, 4)
    self.exl3_m16 = {}     # (bits, fp32, tn) -> kernel
    self.exl3_m64 = {}     # (bits, fp32) -> kernel
    self.moe_m1 = {}       # (bits, half_k, fp32, tn) -> kernel
    self.moe_grp = {}      # (bits, half_k, fp32, tn) -> kernel
    self.mg_m1 = {}        # (bits, half_k, fp32) -> kernel (Wave 2 MoE GEMV M=1!)
    self.mg_single = {}    # (bits, half_k, fp32) -> kernel (Wave 2 MoE GEMV cnt==1!)

    for nm, k in self.mod_mg.kernels.items():
      for b in (2, 3):
        for hk in (False, True):
          for f32 in (False, True):
            pat = f"ILi{b}ELb{1 if hk else 0}ELb{1 if f32 else 0}E"
            if "cas_moe_gemv_m1_kernel" in nm and pat in nm:     self.mg_m1[(b, hk, f32)] = k
            if "cas_moe_gemv_single_kernel" in nm and pat in nm: self.mg_single[(b, hk, f32)] = k
    assert len(self.mg_m1) == 8 and len(self.mg_single) == 8, f"Missing MoE GEMV kernels: {len(self.mg_m1)} {len(self.mg_single)}"

    for nm, k in self.mod_gemv.kernels.items():
      for b in (2, 3, 4, 5, 6, 7, 8):
        for f32 in (False, True):
          t1 = f"21exl3_gemv_fp32_kernelILi{b}ELb{1 if f32 else 0}E"
          if t1 in nm: self.exl3_gemv[(b, 1, f32)] = k
          for mm in (2, 4):
            tm = f"23exl3_gemv_fp32_kernel_mILi{b}ELi{mm}ELb{1 if f32 else 0}E"
            if tm in nm: self.exl3_gemv[(b, mm, f32)] = k

    for nm, k in self.mod_exl3.kernels.items():
      if "exl3_gemm_splitk_kernel" not in nm: continue
      for b in (2, 3, 4, 5, 6, 7, 8):
        for hk in (False, True):
          for f32 in (False, True):
            for tn in (128, 256):
              for th in (128, 256):
                pat = f"ILi{b}ELb{1 if hk else 0}ELb{1 if f32 else 0}ELi2ELi{tn}ELi4E"
                if pat in nm and f"ELi{th}E" in nm:
                  self.exl3_sk[(b, hk, f32, tn, th)] = k

    for nm, k in self.mod_moe.kernels.items():
      for b in (2, 3):
        for hk in (False, True):
          for f32 in (False, True):
            for tn in (128, 256):
              pat = f"ILi{b}ELb{1 if hk else 0}ELb{1 if f32 else 0}ELi2ELi{tn}E"
              if "exl3_moe_splitk_kernel" in nm and pat in nm:
                self.moe_m1[(b, hk, f32, tn)] = k
              if "qwen4_moe_grouped_splitk_kernel" in nm and pat in nm:
                self.moe_grp[(b, hk, f32, tn)] = k
      for b in (3, 4, 5, 6, 7, 8):
        for f32 in (False, True):
          for tn in (128, 256):
            pat = f"ILi{b}ELb0ELb{1 if f32 else 0}ELi2ELi{tn}E"
            if "qwen4_dense_mtile_splitk_kernel" in nm and pat in nm:
              self.exl3_m16[(b, f32, tn)] = k
          pat64 = f"ILi{b}ELb0ELb{1 if f32 else 0}ELi2E"
          if "qwen4_dense_m64_kernel" in nm and pat64 in nm:
            self.exl3_m64[(b, f32)] = k

    assert len(self.moe_grp) >= 12 and len(self.exl3_m64) >= 12, f"Missing MoE/M64 kernels: {len(self.moe_grp)} {len(self.exl3_m64)}"

    self._load_weights()
    self._load_df2_weights()
    self._alloc_kv_and_state()
    self._alloc_scratch()

    # Pre-allocated host bounce buffers (zero GC churn per step)
    self._h_emb_f32 = np.empty((max(self.prefill_chunk, 128), self.H), dtype=np.float32)
    self._h_df2_emb = np.empty((1, self.H), dtype=np.float32)
    self._h_draft_ids = np.empty((7,), dtype=np.int32)
    self._h_draft_probs = np.empty((7,), dtype=np.float32)
    self._h_mask_f32 = np.empty((1, self.H), dtype=np.float32)
    self.host.embed_f32(np.array([self.DF2_MASK_ID], dtype=np.int32), self._h_mask_f32)
    self.ctx.write_vram(self.s["df2_mask_row"], self._h_mask_f32.tobytes())

    self.graphs = {}
    self.pos = 0
    self.df2_ctx_len = 0
    self.reset_state()

    tot_vram = (self.base_w_bytes + self.df2_w_bytes + self.kv_state_bytes + self.scratch_bytes) / 1073741824
    print(f"[Cascade3-30B-A3B] Ready in {time.perf_counter()-t0:.1f}s | "
          f"weights={self.base_w_bytes/1073741824:.3f} GiB + df2={self.df2_w_bytes/1048576:.1f} MiB + "
          f"kv({kv_mode} {self.max_ctx//1024}K)+state={self.kv_state_bytes/1073741824:.3f} GiB + "
          f"scratch={self.scratch_bytes/1048576:.1f} MiB = {tot_vram:.3f} GiB VRAM", flush=True)

  def _exl3_meta(self, st: SafetensorStore, prefix: str):
    _, m_tr = st.info(f"{prefix}.trellis")
    _, m_su = st.info(f"{prefix}.suh")
    _, m_sv = st.info(f"{prefix}.svh")
    sh = m_tr["shape"]  # [K/16, N/16, 16*bits + 8*half_k]
    K = sh[0] * 16
    N = sh[1] * 16
    last = sh[2]
    bits = last // 16
    half_k = (last % 16) == 8
    assert last == bits * 16 + (8 if half_k else 0), f"Unexpected trellis shape {sh} for {prefix}"
    return K, N, bits, half_k, (m_tr["data_offsets"][1] - m_tr["data_offsets"][0],
                                m_su["data_offsets"][1] - m_su["data_offsets"][0],
                                m_sv["data_offsets"][1] - m_sv["data_offsets"][0])

  def _load_weights(self):
    t0 = time.perf_counter()
    # Plan slab 1: all dense weights (norms, Mamba-2 params & projs, Attention projs, Shared experts, Routers, lm_head)
    total_b, lay_b = 0, {}
    def res_b(tag, nb):
      nonlocal total_b
      o = total_b; total_b += align256(nb); lay_b[tag] = (o, nb); return o

    def res_exl3_b(tag, key):
      K, N, bits, hk, (nb_tr, nb_su, nb_sv) = self._exl3_meta(self.st, key)
      res_b(tag + ".tr", nb_tr); res_b(tag + ".su", nb_su); res_b(tag + ".sv", nb_sv)
      return K, N, bits, hk

    dense_specs = {}
    moe_layer_specs = []
    m_idx = e_idx = a_idx = 0
    for l in range(self.NL):
      lt = self.PATTERN[l]
      lp = f"backbone.layers.{l}"
      res_b(f"L{l}.norm", self.H * 4)
      if lt == "M":
        res_b(f"L{l}.m2.conv_w", self.M_CONVDIM * 4 * 4)
        res_b(f"L{l}.m2.conv_b", self.M_CONVDIM * 4)
        res_b(f"L{l}.m2.dt_bias", self.M_HEADS * 4)
        res_b(f"L{l}.m2.neg_A", self.M_HEADS * 4)
        res_b(f"L{l}.m2.D", self.M_HEADS * 4)
        res_b(f"L{l}.m2.norm", self.M_VDIM * 4)
        dense_specs[(l, "in_proj")]  = res_exl3_b(f"L{l}.m2.in",  f"{lp}.mixer.in_proj")
        dense_specs[(l, "out_proj")] = res_exl3_b(f"L{l}.m2.out", f"{lp}.mixer.out_proj")
        m_idx += 1
      elif lt == "*":
        for pn in ("q_proj", "k_proj", "v_proj", "o_proj"):
          dense_specs[(l, pn)] = res_exl3_b(f"L{l}.attn.{pn}", f"{lp}.mixer.{pn}")
        a_idx += 1
      elif lt == "E":
        res_b(f"L{l}.gate_w", self.NE * self.H * 2)      # FP16
        res_b(f"L{l}.gate_b", self.NE * 4)               # FP32
        dense_specs[(l, "sh_up")]   = res_exl3_b(f"L{l}.sh.up",   f"{lp}.mixer.shared_experts.up_proj")
        dense_specs[(l, "sh_down")] = res_exl3_b(f"L{l}.sh.down", f"{lp}.mixer.shared_experts.down_proj")
        # Inspect expert 0 bitwidth (uniform across all 128 experts in this layer!)
        Ku, Nu, bu, hku, (tr_bu, su_bu, sv_bu) = self._exl3_meta(self.st, f"{lp}.mixer.experts.0.up_proj")
        Kd, Nd, bd, hkd, (tr_bd, su_bd, sv_bd) = self._exl3_meta(self.st, f"{lp}.mixer.experts.0.down_proj")
        assert Ku == self.H and Nu == self.MOE_INTER_PAD and Kd == self.MOE_INTER_PAD and Nd == self.H
        assert bu == bd and hku == hkd and tr_bu == tr_bd
        moe_layer_specs.append((l, e_idx, bu, hku, tr_bu, su_bu, sv_bu, su_bd, sv_bd))
        e_idx += 1

    res_b("norm_f", self.H * 4)
    dense_specs["lm_head"] = res_exl3_b("lm_head", "lm_head")

    self.d_dense_w = self.ctx.malloc(total_b)
    stage, stage_base = bytearray(), 0
    STAGE_MAX = 32 * 1024 * 1024
    def flush_b():
      nonlocal stage, stage_base
      if stage:
        self.ctx.write_vram(self.d_dense_w + stage_base, bytes(stage))
        stage_base += len(stage); stage = bytearray()
    def emit_b(tag, raw: bytes):
      nonlocal stage, stage_base
      off, nb = lay_b[tag]
      assert len(raw) == nb and off == stage_base + len(stage), f"mismatch {tag}: {len(raw)} vs {nb}, off={off} vs {stage_base+len(stage)}"
      pad = align256(nb) - nb
      if len(stage) + nb + pad > STAGE_MAX and stage: flush_b()
      if nb + pad > STAGE_MAX:
        flush_b()
        for p in range(0, nb, STAGE_MAX):
          self.ctx.write_vram(self.d_dense_w + off + p, raw[p:p + STAGE_MAX])
        if pad: self.ctx.write_vram(self.d_dense_w + off + nb, bytes(pad))
        stage_base = off + nb + pad
      else:
        stage.extend(raw)
        if pad: stage.extend(bytes(pad))
    def emit_exl3(tag, key, spec):
      K, N, bits, hk = spec
      for suf, sname in [(".tr", ".trellis"), (".su", ".suh"), (".sv", ".svh")]:
        raw, _, _ = self.st.read_bytes(key + sname)
        emit_b(tag + suf, raw)
      return (self.d_dense_w + lay_b[tag + ".tr"][0],
              self.d_dense_w + lay_b[tag + ".su"][0],
              self.d_dense_w + lay_b[tag + ".sv"][0], K, N, bits, hk)

    self.layers = []
    m_idx = e_idx = a_idx = 0
    for l in range(self.NL):
      lt = self.PATTERN[l]
      lp = f"backbone.layers.{l}"
      ld = {"type": lt, "norm": self.d_dense_w + lay_b[f"L{l}.norm"][0]}
      emit_b(f"L{l}.norm", self.st.read_f32_bytes(f"{lp}.norm.weight"))
      if lt == "M":
        ld["m_idx"] = m_idx
        emit_b(f"L{l}.m2.conv_w", self.st.read_f32_bytes(f"{lp}.mixer.conv1d.weight"))
        emit_b(f"L{l}.m2.conv_b", self.st.read_f32_bytes(f"{lp}.mixer.conv1d.bias"))
        emit_b(f"L{l}.m2.dt_bias", self.st.read_f32_bytes(f"{lp}.mixer.dt_bias"))
        a_log = np.frombuffer(self.st.read_f32_bytes(f"{lp}.mixer.A_log"), dtype=np.float32)
        neg_A = (-np.exp(a_log)).astype(np.float32)
        emit_b(f"L{l}.m2.neg_A", neg_A.tobytes())
        emit_b(f"L{l}.m2.D", self.st.read_f32_bytes(f"{lp}.mixer.D"))
        emit_b(f"L{l}.m2.norm", self.st.read_f32_bytes(f"{lp}.mixer.norm.weight"))
        for kname in ("conv_w", "conv_b", "dt_bias", "neg_A", "D"):
          ld[kname] = self.d_dense_w + lay_b[f"L{l}.m2.{kname}"][0]
        ld["m2_norm"] = self.d_dense_w + lay_b[f"L{l}.m2.norm"][0]
        ld["in_proj"]  = emit_exl3(f"L{l}.m2.in",  f"{lp}.mixer.in_proj",  dense_specs[(l, "in_proj")])
        ld["out_proj"] = emit_exl3(f"L{l}.m2.out", f"{lp}.mixer.out_proj", dense_specs[(l, "out_proj")])
        m_idx += 1
      elif lt == "*":
        ld["a_idx"] = a_idx
        for pn in ("q_proj", "k_proj", "v_proj", "o_proj"):
          ld[pn] = emit_exl3(f"L{l}.attn.{pn}", f"{lp}.mixer.{pn}", dense_specs[(l, pn)])
        a_idx += 1
      elif lt == "E":
        ld["e_idx"] = e_idx
        emit_b(f"L{l}.gate_w", self.st.read_f16_bytes(f"{lp}.mixer.gate.weight"))
        emit_b(f"L{l}.gate_b", self.st.read_f32_bytes(f"{lp}.mixer.gate.e_score_correction_bias"))
        ld["gate_w"]  = self.d_dense_w + lay_b[f"L{l}.gate_w"][0]
        ld["gate_b"]  = self.d_dense_w + lay_b[f"L{l}.gate_b"][0]
        ld["sh_up"]   = emit_exl3(f"L{l}.sh.up",   f"{lp}.mixer.shared_experts.up_proj",   dense_specs[(l, "sh_up")])
        ld["sh_down"] = emit_exl3(f"L{l}.sh.down", f"{lp}.mixer.shared_experts.down_proj", dense_specs[(l, "sh_down")])
        e_idx += 1
      self.layers.append(ld)

    self.n_mamba, self.n_moe, self.n_attn = m_idx, e_idx, a_idx
    assert (self.n_mamba, self.n_moe, self.n_attn) == (23, 23, 6)

    emit_b("norm_f", self.st.read_f32_bytes("backbone.norm_f.weight"))
    self.d_norm_f = self.d_dense_w + lay_b["norm_f"][0]
    self.lm_head  = emit_exl3("lm_head", "lm_head", dense_specs["lm_head"])
    flush_b()

    # Plan slab 2: 23 MoE layers x 128 routed experts x (up_proj + down_proj) — variable per-layer bitwidth!
    total_moe = 0
    moe_offs = []
    max_slab_bytes = 0
    for (l, ei, bits, hk, tr_b, su_bu, sv_bu, su_bd, sv_bd) in moe_layer_specs:
      up_off = total_moe
      up_tr_sz = align256(self.NE * tr_b)
      up_su_sz = align256(self.NE * su_bu)
      up_sv_sz = align256(self.NE * sv_bu)
      total_moe += up_tr_sz + up_su_sz + up_sv_sz
      dn_off = total_moe
      dn_tr_sz = align256(self.NE * tr_b)
      dn_su_sz = align256(self.NE * su_bd)
      dn_sv_sz = align256(self.NE * sv_bd)
      total_moe += dn_tr_sz + dn_su_sz + dn_sv_sz
      max_slab_bytes = max(max_slab_bytes, 32 * tr_b, up_su_sz + up_sv_sz, dn_su_sz + dn_sv_sz)
      moe_offs.append((l, bits, hk, tr_b, up_off, up_tr_sz, up_su_sz, up_sv_sz, dn_off, dn_tr_sz, dn_su_sz, dn_sv_sz))

    self.d_moe_w = self.ctx.malloc(total_moe)
    # Also load backbone.embeddings.weight (672 MiB BF16) onto GPU VRAM for ZERO H2D embedding
    # transfer + 1-roundtrip fused verify+commit+draft CUDA graphs!
    emb_raw, _, _ = self.st.read_bytes("backbone.embeddings.weight")
    emb_sz = align256(len(emb_raw))
    self.d_embed_bf16 = self.ctx.malloc(emb_sz)
    for p in range(0, len(emb_raw), 32 * 1024 * 1024):
      self.ctx.ace.h2d(self.d_embed_bf16 + p, emb_raw[p:p + 32 * 1024 * 1024])
    del emb_raw
    self.base_w_bytes = total_b + total_moe + emb_sz
    print(f"[Cascade3] Loaded dense+Mamba2+Attn+Head+Embed ({(total_b+emb_sz)/1073741824:.3f} GiB) in {time.perf_counter()-t0:.1f}s; "
          f"streaming 5,888 MoE experts ({total_moe/1073741824:.3f} GiB)...", flush=True)

    t1 = time.perf_counter()
    jobs = []
    for (l, bits, hk, tr_b, up_off, up_tr_sz, up_su_sz, up_sv_sz, dn_off, dn_tr_sz, dn_su_sz, dn_sv_sz) in moe_offs:
      lp = f"backbone.layers.{l}.mixer.experts"
      stride_u16 = tr_b // 2
      for pname, p_off, tr_sz, su_sz, sv_sz, K, N in [
        ("up_proj",   up_off, up_tr_sz, up_su_sz, up_sv_sz, self.H, self.MOE_INTER_PAD),
        ("down_proj", dn_off, dn_tr_sz, dn_su_sz, dn_sv_sz, self.MOE_INTER_PAD, self.H),
      ]:
        tr_va = self.d_moe_w + p_off
        su_va = tr_va + tr_sz
        sv_va = su_va + su_sz
        self.layers[l][f"moe_{pname}"] = (tr_va, su_va, sv_va, K, N, bits, hk, stride_u16)
        su_len, sv_len = K * 2, N * 2
        fds_s, foffs_s, lens_s, doffs_s = [], [], [], []
        for e in range(self.NE):
          ep = f"{lp}.{e}.{pname}"
          for suf, d_off in [(".suh", e * su_len), (".svh", su_sz + e * sv_len)]:
            fn, meta = self.st.info(ep + suf)
            s, ee = meta["data_offsets"]
            fds_s.append(self.st.files[fn].fileno()); foffs_s.append(self.st.data_off[fn] + s)
            lens_s.append(ee - s); doffs_s.append(d_off)
        jobs.append((su_va, su_sz + sv_sz,
                     np.asarray(fds_s, dtype=np.int32), np.asarray(foffs_s, dtype=np.uint64),
                     np.asarray(lens_s, dtype=np.uint64), np.asarray(doffs_s, dtype=np.uint64)))
        for e0 in range(0, self.NE, 32):
          fds_t, foffs_t, lens_t, doffs_t = [], [], [], []
          for de in range(32):
            fn, meta = self.st.info(f"{lp}.{e0 + de}.{pname}.trellis")
            s, ee = meta["data_offsets"]
            fds_t.append(self.st.files[fn].fileno()); foffs_t.append(self.st.data_off[fn] + s)
            lens_t.append(ee - s); doffs_t.append(de * tr_b)
          jobs.append((tr_va + e0 * tr_b, 32 * tr_b,
                       np.asarray(fds_t, dtype=np.int32), np.asarray(foffs_t, dtype=np.uint64),
                       np.asarray(lens_t, dtype=np.uint64), np.asarray(doffs_t, dtype=np.uint64)))

    bufs = [np.empty(max_slab_bytes, dtype=np.uint8), np.empty(max_slab_bytes, dtype=np.uint8)]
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
    print(f"[Cascade3] Streamed 5,888 MoE experts in {time.perf_counter()-t1:.1f}s!", flush=True)

  def _load_df2_weights(self):
    if not self.has_df2:
      self.df2_w_bytes = 0
      return
    t0 = time.perf_counter()
    total, lay = 0, {}
    def res(tag, nb):
      nonlocal total
      o = total; total += align256(nb); lay[tag] = (o, nb); return o
    def res_exl3(tag, key):
      K, N, bits, hk, (nb_tr, nb_su, nb_sv) = self._exl3_meta(self.st_df2, key)
      res(tag + ".tr", nb_tr); res(tag + ".su", nb_su); res(tag + ".sv", nb_sv)
      return K, N, bits, hk

    specs = {}
    specs["fc"] = res_exl3("fc", "fc")
    res("hidden_norm", self.H * 4)
    res("norm", self.H * 4)
    res("sel_hproj", self.DF2_SEL_RANK * self.H * 2)

    df_projs = [
      ("ac_proj", "attention_conv.kernel_projection"),
      ("mc_proj", "mlp_conv.kernel_projection"),
      ("q_proj",  "self_attn.q_proj"),
      ("k_proj",  "self_attn.k_proj"),
      ("v_proj",  "self_attn.v_proj"),
      ("o_proj",  "self_attn.o_proj"),
      ("gate",    "mlp.gate_proj"),
      ("up",      "mlp.up_proj"),
      ("down",    "mlp.down_proj"),
    ]
    for l in range(self.DF2_NL):
      lp = f"layers.{l}"
      res(f"L{l}.in_ln",   self.H * 4)
      res(f"L{l}.pa_ln",   self.H * 4)
      res(f"L{l}.q_norm",  self.DF2_HD * 4)
      res(f"L{l}.k_norm",  self.DF2_HD * 4)
      res(f"L{l}.ac_base", 4 * self.H * 4)
      res(f"L{l}.mc_base", 4 * self.H * 4)
      for ptag, ksuf in df_projs:
        specs[(l, ptag)] = res_exl3(f"L{l}.{ptag}", f"{lp}.{ksuf}")

    swa_kv_b = align256(self.DF2_SWA * self.DF2_NKV * self.DF2_HD * 2)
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
        for p in range(0, nb, STAGE_MAX): self.ctx.write_vram(self.d_df2_w + off + p, raw[p:p + STAGE_MAX])
        if pad: self.ctx.write_vram(self.d_df2_w + off + nb, bytes(pad))
        stage_base = off + nb + pad
      else:
        stage.extend(raw)
        if pad: stage.extend(bytes(pad))
    def emit_exl3(tag, key, spec):
      K, N, bits, hk = spec
      for suf, sname in [(".tr", ".trellis"), (".su", ".suh"), (".sv", ".svh")]:
        raw, _, _ = self.st_df2.read_bytes(key + sname)
        emit(tag + suf, raw)
      return (self.d_df2_w + lay[tag + ".tr"][0],
              self.d_df2_w + lay[tag + ".su"][0],
              self.d_df2_w + lay[tag + ".sv"][0], K, N, bits, hk)

    self.df2 = {
      "fc":          emit_exl3("fc", "fc", specs["fc"]),
      "hidden_norm": self.d_df2_w + lay["hidden_norm"][0],
      "norm":        self.d_df2_w + lay["norm"][0],
      "sel_hproj":   self.d_df2_w + lay["sel_hproj"][0],
      "layers":      [],
    }
    emit("hidden_norm", self.st_df2.read_f32_bytes("hidden_norm.weight"))
    emit("norm",        self.st_df2.read_f32_bytes("norm.weight"))
    emit("sel_hproj",   self.st_df2.read_f16_bytes("candidate_selector.hidden_projection.weight"))

    for l in range(self.DF2_NL):
      lp = f"layers.{l}"
      emit(f"L{l}.in_ln",   self.st_df2.read_f32_bytes(f"{lp}.input_layernorm.weight"))
      emit(f"L{l}.pa_ln",   self.st_df2.read_f32_bytes(f"{lp}.post_attention_layernorm.weight"))
      emit(f"L{l}.q_norm",  self.st_df2.read_f32_bytes(f"{lp}.self_attn.q_norm.weight"))
      emit(f"L{l}.k_norm",  self.st_df2.read_f32_bytes(f"{lp}.self_attn.k_norm.weight"))
      emit(f"L{l}.ac_base", self.st_df2.read_f32_bytes(f"{lp}.attention_conv.base_kernel"))
      emit(f"L{l}.mc_base", self.st_df2.read_f32_bytes(f"{lp}.mlp_conv.base_kernel"))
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
      for ptag, ksuf in df_projs:
        dl[ptag] = emit_exl3(f"L{l}.{ptag}", f"{lp}.{ksuf}", specs[(l, ptag)])
      self.df2["layers"].append(dl)
    flush()
    self.ctx.synchronize()
    self.st_df2.close()
    print(f"[Cascade3] Loaded Causal DFlash-2 EXL3-8.0bpw + SWA-2048 ({total/1048576:.1f} MiB) in {time.perf_counter()-t0:.1f}s", flush=True)

  def _alloc_kv_and_state(self):
    tot, off = 0, {}
    def res(tag, nb):
      nonlocal tot
      o = tot; tot += align256(nb); off[tag] = o; return o

    # Resettable recurrent state [0 .. state_zero_bytes): 23 Mamba-2 conv + FP32 SSM states (~47.7 MiB!)
    for m in range(self.n_mamba):
      res(f"m2_cs_{m}",  self.M_CONVDIM * 3 * 4)
      res(f"m2_ssm_{m}", self.M_HEADS * self.M_HDIM * self.M_STATE * 4)
    self.state_zero_bytes = tot

    # 6 NoPE GQA Attention layers: 32-token coalesced paged Hadamard-32 KV + FP16 sinks!
    kp_sz = align256(self.max_pages * self.NKV * page_bytes(self.kb))
    vp_sz = align256(self.max_pages * self.NKV * page_bytes(self.vb))
    sk_sz = align256(self.n_sinks * self.NKV * self.HD * 2)
    for a in range(self.n_attn):
      res(f"kv_kp_{a}", kp_sz)
      res(f"kv_vp_{a}", vp_sz)
      res(f"kv_ks_{a}", sk_sz)
      res(f"kv_vs_{a}", sk_sz)

    self.kv_state_bytes = tot
    self.d_kv_state = self.ctx.malloc(tot)
    self.m2_cs  = [self.d_kv_state + off[f"m2_cs_{m}"]  for m in range(self.n_mamba)]
    self.m2_ssm = [self.d_kv_state + off[f"m2_ssm_{m}"] for m in range(self.n_mamba)]
    self.attn_kv = [{
      "kp": self.d_kv_state + off[f"kv_kp_{a}"],
      "vp": self.d_kv_state + off[f"kv_vp_{a}"],
      "ks": self.d_kv_state + off[f"kv_ks_{a}"],
      "vs": self.d_kv_state + off[f"kv_vs_{a}"],
    } for a in range(self.n_attn)]

  def _alloc_scratch(self):
    M = max(self.prefill_chunk, 128)
    tot, off = 0, {}
    def res(tag, nb):
      nonlocal tot
      o = tot; tot += align256(nb); off[tag] = o; return o

    res("resid",       M * self.H * 4)
    res("x_norm",      M * self.H * 2)
    res("y_sub",       M * self.H * 4)

    # Mamba-2 scratch + per-layer FP32 speculative verify staging (23 layers * ~390 KiB = 9.0 MiB, 100% bit-exact!)
    res("m2_proj",     M * self.M_PROJ_PAD * 4)
    res("m2_xbc_conv", M * self.M_CONVDIM * 4)
    res("m2_dt",       M * self.M_HEADS * 4)
    res("m2_da",       M * self.M_HEADS * 4)
    res("m2_y",        M * self.M_VDIM * 4)
    res("m2_out_f16",  M * self.M_VDIM * 2)
    for m in range(self.n_mamba):
      res(f"m2_stg_raw_{m}",  8 * self.M_CONVDIM * 4)
      res(f"m2_stg_conv_{m}", 8 * self.M_CONVDIM * 4)
      res(f"m2_stg_dt_{m}",   8 * self.M_HEADS * 4)
      res(f"m2_stg_da_{m}",   8 * self.M_HEADS * 4)

    # Attention scratch (supports up to 72 splits for M=1 and 16 splits for M=8 / 4 splits for M=128)
    res("attn_q",      M * self.NQ * self.HD * 2)
    res("attn_qrot",   M * self.NQ * self.HD * 2)
    res("attn_k",      M * self.NKV * self.HD * 2)
    res("attn_v",      M * self.NKV * self.HD * 2)
    res("attn_o",      M * self.NQ * self.HD * 2)
    res("attn_po",     max(M * 4, 8 * 16, 72) * self.NQ * self.HD * 4)
    res("attn_ml",     max(M * 4, 8 * 16, 72) * self.NQ * 2 * 4)

    # MoE scratch
    res("rt_logits",   M * self.NE * 4)
    res("topk_ids",    M * self.TOPK * 4)
    res("topk_w",      M * self.TOPK * 4)
    res("single_meta", 512 * 4)
    res("grp_meta",    (1 + 3 * 384 + 1024 + 16) * 4)
    res("sh_up",       M * self.SHARED_INTER * 2)
    res("sh_act",      M * self.SHARED_INTER * 2)
    res("sh_out",      M * self.H * 4)
    res("moe_up",      M * self.TOPK * self.MOE_INTER_PAD * 2)
    res("moe_act",     M * self.TOPK * self.MOE_INTER_PAD * 2)
    res("moe_out",     M * self.TOPK * self.H * 4)

    res("logits",      8 * self.VOCAB * 4)
    res("locks",       32 * 1024 * 1024)
    res("gemv_ws",     16 * 1024 * 1024)

    # DFlash-2 & Fused 1-roundtrip scratch
    res("df2_taps",    M * 5 * self.H * 2)
    res("df2_ctx_h",   M * self.H * 2)
    res("df2_mask_row",self.H * 4)
    res("df2_res",     8 * self.H * 4)
    res("df2_h16",     8 * self.H * 2)
    res("df2_h16_b",   8 * self.H * 2)
    res("df2_dyn",     8 * self.DF2_DYN_STRIDE * 2)
    res("df2_q",       8 * self.DF2_NQ * self.DF2_HD * 2)
    res("df2_k",       M * self.DF2_NKV * self.DF2_HD * 2)
    res("df2_v",       M * self.DF2_NKV * self.DF2_HD * 2)
    res("df2_o",       8 * self.DF2_NQ * self.DF2_HD * 2)
    res("df2_sub32",   8 * self.H * 4)
    res("df2_swa_po",  8 * self.DF2_NQ * 8 * self.DF2_HD * 4)
    res("df2_swa_ml",  8 * self.DF2_NQ * 8 * 2 * 4)
    res("df2_g",       8 * self.DF2_I * 2)
    res("df2_u",       8 * self.DF2_I * 2)
    res("df2_topv",    7 * 16 * 4)
    res("df2_topi",    7 * 16 * 4)
    res("df2_gate",    7 * self.DF2_SEL_RANK * 2)
    res("df2_pack",    8192)
    res("d_state_v",   256)
    res("t_out_v",     256)
    res("tok_ids",     M * 4)
    res("m2_ptrs",     6 * self.n_mamba * 8)

    self.scratch_bytes = tot
    self.d_scratch = self.ctx.malloc(tot)
    self.s = {k: self.d_scratch + o for k, o in off.items()}
    self.ctx.write_vram(self.s["locks"], bytes(65536))
    self.ctx.write_vram(self.s["gemv_ws"], bytes(65536))

    # Populate all-23 Mamba-2 commit pointer table on GPU (eliminates 44 kernel launches/round!)
    ptr_arr = []
    for lst in [
      self.m2_cs,
      [self.s[f"m2_stg_raw_{m}"]  for m in range(self.n_mamba)],
      [self.s[f"m2_stg_conv_{m}"] for m in range(self.n_mamba)],
      [self.s[f"m2_stg_dt_{m}"]   for m in range(self.n_mamba)],
      [self.s[f"m2_stg_da_{m}"]   for m in range(self.n_mamba)],
      self.m2_ssm,
    ]:
      ptr_arr.extend(lst)
    self.ctx.write_vram(self.s["m2_ptrs"], struct.pack(f"<{len(ptr_arr)}Q", *ptr_arr))
    self.m2_cs_ptrs   = self.s["m2_ptrs"] + 0 * self.n_mamba * 8
    self.m2_raw_ptrs  = self.s["m2_ptrs"] + 1 * self.n_mamba * 8
    self.m2_conv_ptrs = self.s["m2_ptrs"] + 2 * self.n_mamba * 8
    self.m2_dt_ptrs   = self.s["m2_ptrs"] + 3 * self.n_mamba * 8
    self.m2_da_ptrs   = self.s["m2_ptrs"] + 4 * self.n_mamba * 8
    self.m2_ssm_ptrs  = self.s["m2_ptrs"] + 5 * self.n_mamba * 8

    self.d_io_va, self.d_io_off = self.ctx.mapped_alloc(16384)
    self.d_io_state = self.d_io_va
    self.d_out_ids  = self.d_io_va + 64
    self.d_io_toks  = self.d_io_va + 256
    self.d_state    = self.s["d_state_v"]

    # Hardware-calibrated fused VCD(vm=k+1) wall-time cost curve (ms) for Bayes-optimal k*(p)
    self.vcd_cost_ms = [12.3, 14.5, 16.1, 17.1, 17.8, 18.8, 19.6]

  def reset_state(self):
    n_u32 = self.state_zero_bytes // 4
    self.ctx.launch(self.k_zero_u32, ((n_u32 + 255) // 256, 1, 1), (256, 1, 1), 0,
                    struct.pack("<Qi", self.d_kv_state, n_u32))
    self.ctx.synchronize()
    self.pos = 0
    self.df2_ctx_len = 0

  def _pack_state(self, pos0: int, total_seqlen: int, ov_full: int = 0,
                  n_acc: int = 0, df2_ctx_before: int = 0, df2_ctx_after: int = 0,
                  k_draft: int = 0, anchor: int = 0) -> bytes:
    return struct.pack("<iiiiiiii", pos0, total_seqlen, ov_full, n_acc, df2_ctx_before, df2_ctx_after, k_draft, anchor)

  def _read_out_ids(self, count: int) -> tuple[int, ...]:
    return struct.unpack(f"<{count}i", bytes(self.ctx.mapped_mv[self.d_io_off + 64 : self.d_io_off + 64 + count * 4]))

  def _launch_fast_sync(self, tok_bytes: bytes, st_bytes: bytes, g_va: int):
    mv = self.ctx.mapped_mv
    mv[self.d_io_off : self.d_io_off + len(st_bytes)] = st_bytes
    mv[self.d_io_off + 256 : self.d_io_off + 256 + len(tok_bytes)] = tok_bytes
    self.ctx.graph_launch(g_va)
    self.ctx.synchronize()

  def _launch_fast_d2h(self, tok_bytes: bytes, st_bytes: bytes, g_va: int, d2h_va: int, d2h_n: int) -> bytes:
    mv = self.ctx.mapped_mv
    mv[self.d_io_off : self.d_io_off + len(st_bytes)] = st_bytes
    mv[self.d_io_off + 256 : self.d_io_off + 256 + len(tok_bytes)] = tok_bytes
    want = self.ctx.sem_value + 1
    self.ctx.ace.d2h_arm(d2h_va, d2h_n, self.ctx.sem_va, want)
    self.ctx.graph_launch(g_va)
    return bytes(self.ctx.ace.d2h_collect(timeout=20000))

  # --------------------------------------------------------------------------
  # EXL3 Dispatch Helpers
  # --------------------------------------------------------------------------
  def _exl3_dense(self, proj, d_A, d_C, M: int, fp32_out: bool, ksplit: int = 0):
    va_tr, va_su, va_sv, K, N, bits, hk = proj
    # Fast M_TILE=64 prefill path for integer bits 3..8
    if (not hk) and M >= 32 and (N % 128 == 0) and ((bits, fp32_out) in self.exl3_m64):
      k = self.exl3_m64[(bits, fp32_out)]
      smem = 64 * 128 * 2 + 2 * 4 * 8 * (16 * bits // 8) * 16
      self.ctx.launch(k, ((N // 128) * ((M + 63) // 64), 1, 1), (256, 1, 1), smem,
                      struct.pack("<QQQiii4xQQ", d_A, va_tr, d_C, M, K, N, va_su, va_sv))
      return

    # If M > 16 and half_k (only 2 shared-expert tensors in SC-3.0bpw-H5!), slice into 16-row chunks using exl3_sk
    if M > 16 and hk:
      out_elem = 4 if fp32_out else 2
      for m0 in range(0, M, 16):
        mc = min(16, M - m0)
        self._exl3_dense(proj, d_A + m0 * K * 2, d_C + m0 * N * out_elem, mc, fp32_out, ksplit=1)
      return

    # If M > 16 and integer bits: use M_TILE=16 multi-M split-K kernel
    if M > 16 and (not hk) and ((bits, fp32_out, 128) in self.exl3_m16):
      tn = 256 if (N >= 16384 and (bits, fp32_out, 256) in self.exl3_m16) else 128
      k = self.exl3_m16[(bits, fp32_out, tn)]
      smem = exl3_smem_bytes(tn, bits, False)
      self.ctx.launch(k, ((N // tn) * ((M + 15) // 16), 1, 1), (128, 1, 1), smem,
                      struct.pack("<QQQiii4xQQQ", d_A, va_tr, d_C, M, K, N, self.s["locks"], va_su, va_sv))
      return

    # Fast Blackwell FP32 GEMV (L2-cold proven winners!):
    #   M==1: all N<=50000 with tuned ks (k8 for N=10368 -> 364 GB/s; k6 for N=2688/3712/4096 -> 291-340 GB/s!)
    #   M==2: only N>=8192 (m2_in_proj k6 -> 322 GB/s!); sk128 wins on smaller N & all M>=3!
    use_fp32_gemv = (
      self.use_gemv and (not hk) and N <= 50000
      and ((M == 1) or (M == 2 and N >= 8192))
      and ((bits, M, fp32_out) in self.exl3_gemv)
    )
    if use_fp32_gemv:
      kfp = self.exl3_gemv[(bits, M, fp32_out)]
      nb128, kc = N // 128, K // 128
      if ksplit > 0:
        ks = ksplit
      elif N >= 8192:
        ks = 8 if M == 1 else 6
      elif N >= 2048:
        ks = 6
      else:
        ks = max(1, min(kc, 144 // max(1, nb128)))
      ks = min(ks, kc)
      extra = (256 * 4) if bits <= 4 else (4 * 4 * (2 * 8 * bits) * 4)
      while ks < kc and (M * ((kc + ks - 1) // ks) * 128 * 4 + extra) > 46080:
        ks += 1
      mkc = (kc + ks - 1) // ks
      sm = M * mkc * 128 * 4 + extra
      if sm <= 48128 and (ks * M * N * 4) < (15 * 1024 * 1024):
        self.ctx.launch(kfp, (nb128 * ks, 1, 1), (128, 1, 1), sm,
                        struct.pack("<QQQQQQQiii", d_A, va_tr, d_C, va_su, 0, va_sv, self.s["gemv_ws"], K, N, ks))
        return

    # M <= 16: wave-aligned exl3_splitk_sm120!
    # For bits == 8 (DFlash-2!), always use tn=128 (20.5 KiB SMEM = 4 blk/SM vs tn=256 36.9 KiB = 2 blk/SM!)
    tn = 256 if (bits < 8 and N % 256 == 0 and N >= 16384 and (bits, hk, fp32_out, 256, 128) in self.exl3_sk) else 128
    k = self.exl3_sk[(bits, hk, fp32_out, tn, 128)]
    ntiles = N // tn
    kc = K // 128
    if ksplit > 0:
      ks = ksplit
    elif N > 50000:
      ks = 1
    elif N >= 8192:
      ks = min(kc, 2)
    elif N >= 4096:
      ks = min(kc, 2 if N >= 6144 else 6)
    elif N >= 2048:
      ks = min(kc, 6)
    else:
      ks = max(1, min(kc, (144 + ntiles - 1) // ntiles))
    smem = exl3_smem_bytes(tn, bits, hk)
    self.ctx.launch(k, (ntiles, 1, ks), (128, 1, 1), smem,
                    struct.pack("<QQQiiiIQQQQ", d_A, va_tr, d_C, M, K, N, 0, self.s["locks"], va_su, 0, va_sv))

  def _moe_gemv_smem(self, K: int, bits: int, hk: bool, ks: int = 1) -> int:
    max_kc = ((K // 128) + ks - 1) // ks
    twords = 8 * bits + (4 if hk else 0)
    extra_u32 = (4 * 4 * 2 * (2 * twords)) if hk else 256
    return max_kc * 128 * 4 + extra_u32 * 4

  # --------------------------------------------------------------------------
  # Forward Graph Emission (Target Cascade-3 52 layers)
  # --------------------------------------------------------------------------
  def _emit_forward(self, M: int, compute_logits: bool, write_recurrent: bool, capture_taps: bool,
                    gpu_embed: bool = True, out_ids_va: int | None = None):
    s = self.s
    d_oid = self.d_out_ids if out_ids_va is None else out_ids_va
    if gpu_embed:
      self.ctx.launch(self.k_embed, ((self.H + 255) // 256, M, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQQQii", self.d_embed_bf16, self.d_io_toks, self.d_io_state,
                                  s["tok_ids"], self.d_state, s["resid"], self.H, self.VOCAB))
    # Keep identical split-K counts across M=1 and M=2..8 for exact parity!
    attn_splits = 16 if M <= 8 else (4 if M <= 32 else 2)

    pending_add = False
    for l in range(self.NL):
      ld = self.layers[l]
      lt = ld["type"]

      # Pre-RMSNorm (eps=1e-5), fused with previous Mamba-2 / Attention residual add!
      if pending_add:
        self.ctx.launch(self.k_add_rmsnorm, (M, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQQif", s["resid"], s["y_sub"], ld["norm"], s["x_norm"], self.H, self.RMS_EPS))
        pending_add = False
      else:
        self.ctx.launch(self.k_rmsnorm, (M, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQif", s["resid"], ld["norm"], s["x_norm"], self.H, self.RMS_EPS))

      if lt == "M":
        mi = ld["m_idx"]
        # 1. in_proj: [M, 2688] -> [M, 10368] FP32
        self._exl3_dense(ld["in_proj"], s["x_norm"], s["m2_proj"], M, fp32_out=True)

        # 2. Causal Conv1d + SiLU + dt softplus + dA = exp(dt * -exp(A_log))
        dt_dst = s["m2_dt"] if write_recurrent else s[f"m2_stg_dt_{mi}"]
        da_dst = s["m2_da"] if write_recurrent else s[f"m2_stg_da_{mi}"]
        raw_stg  = 0 if write_recurrent else s[f"m2_stg_raw_{mi}"]
        conv_stg = 0 if write_recurrent else s[f"m2_stg_conv_{mi}"]
        self.ctx.launch(self.k_m2_conv_dt, (25, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQQQQQQQQQiiii",
                                    s["m2_proj"], self.m2_cs[mi], ld["conv_w"], ld["conv_b"],
                                    ld["dt_bias"], ld["neg_A"], s["m2_xbc_conv"], dt_dst, da_dst,
                                    raw_stg, conv_stg, M, self.M_PROJ_PAD,
                                    1 if write_recurrent else 0, 0 if write_recurrent else 1))

        # 3. Register-resident Mamba-2 SSM Scan (512 blocks x 128 threads, 8 FP32 state regs/thr!)
        self.ctx.launch(self.k_m2_ssm_scan, (self.M_HEADS, 8, 1), (128, 1, 1), 0,
                        struct.pack("<QQQQQQii",
                                    s["m2_xbc_conv"], dt_dst, da_dst, ld["D"],
                                    self.m2_ssm[mi], s["m2_y"], M, 1 if write_recurrent else 0))

        # 4. Grouped Gated RMSNorm (gate_first=True, 8 groups x 512 channels, eps=1e-5) -> FP16
        self.ctx.launch(self.k_m2_gnorm, (self.M_NGROUPS, M, 1), (256, 1, 1), 0,
                        struct.pack("<QQQQif", s["m2_y"], s["m2_proj"], ld["m2_norm"], s["m2_out_f16"],
                                    self.M_PROJ_PAD, self.RMS_EPS))

        # 5. out_proj: [M, 4096] -> [M, 2688] FP32 (residual add fused into next layer's RMSNorm!)
        self._exl3_dense(ld["out_proj"], s["m2_out_f16"], s["y_sub"], M, fp32_out=True)
        if capture_taps and l in self.DF2_TAPS:
          n_el = M * self.H
          self.ctx.launch(self.k_add_f32, ((n_el + 255) // 256, 1, 1), (256, 1, 1), 0,
                          struct.pack("<QQi", s["resid"], s["y_sub"], n_el))
        else:
          pending_add = True

      elif lt == "*":
        ai = ld["a_idx"]
        kv = self.attn_kv[ai]
        # 1. Q, K, V projections (NoPE, no QK-norm!)
        self._exl3_dense(ld["q_proj"], s["x_norm"], s["attn_q"], M, fp32_out=False)
        self._exl3_dense(ld["k_proj"], s["x_norm"], s["attn_k"], M, fp32_out=False)
        self._exl3_dense(ld["v_proj"], s["x_norm"], s["attn_v"], M, fp32_out=False)

        # 2. Store K/V into 32-token Hadamard-32 Paged KV cache (+ FP16 sinks)
        self.ctx.launch(self.k_kv_store, (self.NKV, M, 1), (32, 1, 1), 0,
                        struct.pack("<QQQQQQQQQiiif",
                                    s["attn_k"], s["attn_v"], kv["kp"], kv["vp"],
                                    kv["ks"], kv["vs"], 0, 0,
                                    self.d_state, self.NKV, self.n_sinks, self.n_recent, self.comp_a))

        # 3. Pre-rotate Q by H32 * sm_scale * LOG2E and run Blackwell Tensor-Core Paged FlashDecoding!
        self.ctx.launch(self.k_kv_qrot, (self.NQ, M, 1), (32, 1, 1), 0,
                        struct.pack("<QQif", s["attn_q"], s["attn_qrot"], self.NQ, self.SM_SCALE))
        self.ctx.launch(self.k_kv_attn_w8, (self.NKV, attn_splits, (M + 7) // 8), (256, 1, 1), 0,
                        struct.pack("<QQQQQQQQQQiiiiiif",
                                    s["attn_qrot"], kv["kp"], kv["vp"], kv["ks"], kv["vs"], 0, 0,
                                    s["attn_po"], s["attn_ml"], self.d_state,
                                    M, self.NQ, self.NKV, self.n_sinks, self.n_recent, attn_splits, self.comp_a))
        self.ctx.launch(self.k_kv_red, (self.NQ, M, 1), (32, 1, 1), 0,
                        struct.pack("<QQQQii", s["attn_po"], s["attn_ml"], 0, s["attn_o"], self.NQ, attn_splits))

        # 4. o_proj (residual add fused into next layer's RMSNorm!)
        self._exl3_dense(ld["o_proj"], s["attn_o"], s["y_sub"], M, fp32_out=True)
        if capture_taps and l in self.DF2_TAPS:
          n_el = M * self.H
          self.ctx.launch(self.k_add_f32, ((n_el + 255) // 256, 1, 1), (256, 1, 1), 0,
                          struct.pack("<QQi", s["resid"], s["y_sub"], n_el))
        else:
          pending_add = True

      elif lt == "E":
        # 1. Fast 32-CTA Parallel Split-Expert Router + 1-warp exact top-6 (scale=2.5)
        self.ctx.launch(self.k_moe_rt_dot, (32, (M + 7) // 8, 1), (128, 1, 1), 0,
                        struct.pack("<QQQii", s["x_norm"], ld["gate_w"], s["rt_logits"], M, self.H))
        self.ctx.launch(self.k_moe_rt_sel, (M, 1, 1), (32, 1, 1), 0,
                        struct.pack("<QQQQf", s["rt_logits"], ld["gate_b"], s["topk_ids"], s["topk_w"], self.ROUTED_SCALE))

        # 2. Shared expert (up_proj [2688->3712] -> relu2 -> down_proj [3712->2688])
        self._exl3_dense(ld["sh_up"], s["x_norm"], s["sh_up"], M, fp32_out=False)
        n_sh = M * self.SHARED_INTER
        self.ctx.launch(self.k_relu2_f16, ((n_sh + 255) // 256, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQiii", s["sh_up"], s["sh_act"], M, self.SHARED_INTER, self.SHARED_INTER))
        self._exl3_dense(ld["sh_down"], s["sh_act"], s["sh_out"], M, fp32_out=True)

        # 3. Routed top-6 experts (up_proj [2688->1920] -> relu2+padzero[1856..1919] -> down_proj [1920->2688])
        tr_u, su_u, sv_u, Ku, Nu, bits, hk, su16_u = ld["moe_up_proj"]
        tr_d, su_d, sv_d, Kd, Nd, _, _, su16_d = ld["moe_down_proj"]
        smem_128 = exl3_smem_bytes(128, bits, hk)
        if M == 1:
          # Wave 3 Blackwell FP32 MoE GEMV ks=2 (exact 5.0 & 7.0 waves on 36 SMs, 1.72 ms = 297 GB/s!)
          sm_u = self._moe_gemv_smem(Ku, bits, hk, 2)
          sm_d = self._moe_gemv_smem(Kd, bits, hk, 2)
          self.ctx.launch(self.mg_m1[(bits, hk, False)], ((Nu // 128) * self.TOPK * 2, 1, 1), (128, 1, 1), sm_u,
                          struct.pack("<QQQQQQQQiiiiii", s["x_norm"], tr_u, s["moe_act"], s["topk_ids"],
                                      su_u, sv_u, s["gemv_ws"], su16_u, self.TOPK, 0, Ku, Nu, 2, self.MOE_INTER))
          self.ctx.launch(self.mg_m1[(bits, hk, True)], ((Nd // 128) * self.TOPK * 2, 1, 1), (128, 1, 1), sm_d,
                          struct.pack("<QQQQQQQQiiiiii", s["moe_act"], tr_d, s["moe_out"], s["topk_ids"],
                                      su_d, sv_d, s["gemv_ws"], su16_d, self.TOPK, 1, Kd, Nd, 2, 0))
        elif M <= 8:
          # Wave 3 Hybrid MoE Verify: cnt==1 singletons -> 52-63 reg FP32 MoE GEMV (ks=2 for M<=3, ks=1 for M>=4);
          # cnt>=2 shared experts -> Blackwell Tensor Core Grouped MMA!
          n_slots = M * self.TOPK
          max_singles = min(128, n_slots)
          max_multi   = min(128, n_slots // 2)
          ks_s = 2 if M <= 3 else 1
          sm_u = self._moe_gemv_smem(Ku, bits, hk, ks_s)
          sm_d = self._moe_gemv_smem(Kd, bits, hk, ks_s)
          self.ctx.launch(self.k_moe_split, (1, 1, 1), (128, 1, 1), 0,
                          struct.pack("<QQQi", s["topk_ids"], s["single_meta"], s["grp_meta"], n_slots))
          # Up proj: singletons (fused relu2 -> moe_act) + multi (MMA -> moe_up -> indexed relu2 -> moe_act)
          self.ctx.launch(self.mg_single[(bits, hk, False)], ((Nu // 128) * max_singles * ks_s, 1, 1), (128, 1, 1), sm_u,
                          struct.pack("<QQQQQQQQiiiiiii", s["x_norm"], tr_u, s["moe_act"], s["single_meta"],
                                      su_u, sv_u, s["gemv_ws"], su16_u, max_singles, self.TOPK, 0, Ku, Nu, ks_s, self.MOE_INTER))
          self.ctx.launch(self.moe_grp[(bits, hk, False, 128)], ((Nu // 128) * max_multi, 1, 1), (128, 1, 1), smem_128,
                          struct.pack("<QQQQiiiiQQQQ", s["x_norm"], tr_u, s["moe_up"], s["grp_meta"],
                                      self.TOPK, 0, Ku, Nu, su16_u, self.s["locks"], su_u, sv_u))
          self.ctx.launch(self.k_relu2_ind, ((Nu + 255) // 256, n_slots, 1), (256, 1, 1), 0,
                          struct.pack("<QQQii", s["moe_up"], s["moe_act"], s["grp_meta"], Nu, self.MOE_INTER))
          # Down proj: singletons -> moe_out + multi -> moe_out
          self.ctx.launch(self.mg_single[(bits, hk, True)], ((Nd // 128) * max_singles * ks_s, 1, 1), (128, 1, 1), sm_d,
                          struct.pack("<QQQQQQQQiiiiiii", s["moe_act"], tr_d, s["moe_out"], s["single_meta"],
                                      su_d, sv_d, s["gemv_ws"], su16_d, max_singles, self.TOPK, 1, Kd, Nd, ks_s, 0))
          self.ctx.launch(self.moe_grp[(bits, hk, True, 128)], ((Nd // 128) * max_multi, 1, 1), (128, 1, 1), smem_128,
                          struct.pack("<QQQQiiiiQQQQ", s["moe_act"], tr_d, s["moe_out"], s["grp_meta"],
                                      self.TOPK, 1, Kd, Nd, su16_d, self.s["locks"], su_d, sv_d))
        else:
          max_grps = min(384, M * self.TOPK)
          self.ctx.launch(self.k_moe_group, (1, 1, 1), (128, 1, 1), 0,
                          struct.pack("<QQi", s["topk_ids"], s["grp_meta"], M * self.TOPK))
          k_up = self.moe_grp[(bits, hk, False, 128)]
          k_dn = self.moe_grp[(bits, hk, True,  128)]
          self.ctx.launch(k_up, ((Nu // 128) * max_grps, 1, 1), (128, 1, 1), smem_128,
                          struct.pack("<QQQQiiiiQQQQ", s["x_norm"], tr_u, s["moe_up"], s["grp_meta"],
                                      self.TOPK, 0, Ku, Nu, su16_u, self.s["locks"], su_u, sv_u))
          n_re = M * self.TOPK * self.MOE_INTER_PAD
          self.ctx.launch(self.k_relu2_f16, ((n_re + 255) // 256, 1, 1), (256, 1, 1), 0,
                          struct.pack("<QQiii", s["moe_up"], s["moe_act"], M * self.TOPK, self.MOE_INTER_PAD, self.MOE_INTER))
          self.ctx.launch(k_dn, ((Nd // 128) * max_grps, 1, 1), (128, 1, 1), smem_128,
                          struct.pack("<QQQQiiiiQQQQ", s["moe_act"], tr_d, s["moe_out"], s["grp_meta"],
                                      self.TOPK, 1, Kd, Nd, su16_d, self.s["locks"], su_d, sv_d))

        # 4. Combine routed + shared and add to residual!
        self.ctx.launch(self.k_moe_reduce, ((self.H + 255) // 256, M, 1), (256, 1, 1), 0,
                        struct.pack("<QQQQii", s["resid"], s["moe_out"], s["sh_out"], s["topk_w"], self.H, self.TOPK))

      # Capture DFlash-2 tap AFTER target layer completes (HF hidden_states[l + 1] == output of layer l!)
      if capture_taps and l in self.DF2_TAPS:
        n_el = M * self.H
        self.ctx.launch(self.k_df2_tap, ((n_el + 255) // 256, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQiiii", s["resid"], s["df2_taps"], M, self.H, self.DF2_TAPS[l], 5))

    if pending_add:
      n_el = M * self.H
      self.ctx.launch(self.k_add_f32, ((n_el + 255) // 256, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQi", s["resid"], s["y_sub"], n_el))

    if compute_logits:
      if M > 8:
        # Prefill final chunk: only norm & lm_head on the last token!
        last_res = s["resid"] + (M - 1) * self.H * 4
        self.ctx.launch(self.k_rmsnorm, (1, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQif", last_res, self.d_norm_f, s["x_norm"], self.H, self.RMS_EPS))
        self._exl3_dense(self.lm_head, s["x_norm"], s["logits"], 1, fp32_out=True, ksplit=1)
        self.ctx.launch(self.k_argmax, (1, 1, 1), (512, 1, 1), 0,
                        struct.pack("<QQii", s["logits"], d_oid, self.VOCAB, self.VOCAB))
      else:
        self.ctx.launch(self.k_rmsnorm, (M, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQif", s["resid"], self.d_norm_f, s["x_norm"], self.H, self.RMS_EPS))
        self._exl3_dense(self.lm_head, s["x_norm"], s["logits"], M, fp32_out=True, ksplit=1)
        self.ctx.launch(self.k_argmax, (M, 1, 1), (512, 1, 1), 0,
                        struct.pack("<QQii", s["logits"], d_oid, self.VOCAB, self.VOCAB))

  # --------------------------------------------------------------------------
  # Causal DFlash-2 Context Append + Speculative Commit + Parallel Block Draft
  # --------------------------------------------------------------------------
  def _emit_df2_ctx_append(self, M: int, ind_mode: bool):
    s = self.s
    # fc: [M, 5*H=13440] -> [M, 2688] FP16 + hidden_norm
    self._exl3_dense(self.df2["fc"], s["df2_taps"], s["df2_ctx_h"], M, fp32_out=False)
    self.ctx.launch(self.k_rmsnorm_f16, (M, 1, 1), (256, 1, 1), 0,
                    struct.pack("<QQQif", s["df2_ctx_h"], self.df2["hidden_norm"], s["df2_ctx_h"], self.H, self.DF2_EPS))
    for l in range(self.DF2_NL):
      dl = self.df2["layers"][l]
      self._exl3_dense(dl["k_proj"], s["df2_ctx_h"], s["df2_k"], M, fp32_out=False)
      self._exl3_dense(dl["v_proj"], s["df2_ctx_h"], s["df2_v"], M, fp32_out=False)
      if ind_mode:
        # Uses d_state[4] = df2_ctx_pos_before for RoPE and d_state[3] = n_acc for ring write!
        self.ctx.launch(self.k_df2_rope_ind, (self.DF2_NKV, M, 1), (64, 1, 1), 0,
                        struct.pack("<QQQiiff", s["df2_k"], dl["k_norm"], self.d_state, 4,
                                    self.DF2_NKV, self.DF2_EPS, self.DF2_ROPE_THETA))
        self.ctx.launch(self.k_df2_kv_wr_ind, (self.DF2_NKV, M, 1), (128, 1, 1), 0,
                        struct.pack("<QQQQQii", s["df2_k"], s["df2_v"], dl["k_ring"], dl["v_ring"],
                                    self.d_state, self.DF2_NKV, self.DF2_SWA))
      else:
        # Used during prefill & m1: d_state[4] = pos0, writes all M rows (d_state[3] = M)
        self.ctx.launch(self.k_df2_rope_ind, (self.DF2_NKV, M, 1), (64, 1, 1), 0,
                        struct.pack("<QQQiiff", s["df2_k"], dl["k_norm"], self.d_state, 4,
                                    self.DF2_NKV, self.DF2_EPS, self.DF2_ROPE_THETA))
        self.ctx.launch(self.k_df2_kv_wr_ind, (self.DF2_NKV, M, 1), (128, 1, 1), 0,
                        struct.pack("<QQQQQii", s["df2_k"], s["df2_v"], dl["k_ring"], dl["v_ring"],
                                    self.d_state, self.DF2_NKV, self.DF2_SWA))

  def _emit_commit_and_df2_draft(self, fused_verify: bool = False):
    s = self.s
    M = self.DF2_BLK  # 8

    # 0. When standalone commit_draft: copy BAR1 io_state -> VRAM d_state & embed anchor -> df2_res[0], fill masks 1..7!
    if not fused_verify:
      self.ctx.launch(self.k_embed, ((self.H + 255) // 256, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQQQii", self.d_embed_bf16, self.d_io_toks, self.d_io_state,
                                  0, self.d_state, s["df2_res"], self.H, self.VOCAB))
      n_mask_el = (M - 1) * self.H
      self.ctx.launch(self.k_df2_fill_mask, ((n_mask_el + 255) // 256, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQii", s["df2_res"], s["df2_mask_row"], M - 1, self.H))

    # 1. Commit accepted n_acc = d_state[3] tokens into ALL 23 Mamba-2 conv & SSM states in 2 launches!
    self.ctx.launch(self.k_m2_conv_com23, (24, self.n_mamba, 1), (256, 1, 1), 0,
                    struct.pack("<QQQ", self.m2_cs_ptrs, self.m2_raw_ptrs, self.d_state))
    self.ctx.launch(self.k_m2_ssm_com23, (self.M_HEADS, 8, self.n_mamba), (128, 1, 1), 0,
                    struct.pack("<QQQQQ", self.m2_conv_ptrs, self.m2_dt_ptrs, self.m2_da_ptrs, self.m2_ssm_ptrs, self.d_state))

    # 2. Append accepted n_acc = d_state[3] tokens into DFlash-2 SWA-2048 rings (from df2_taps[0..n_acc-1])!
    self._emit_df2_ctx_append(8, ind_mode=True)

    # 4. Run 5-layer CAUSAL DFlash-2 EXL3-8.0bpw on M=8 block at pos0 = d_state[0] (= df2_ctx_len_after)!
    swa_splits = 4
    for l in range(self.DF2_NL):
      dl = self.df2["layers"][l]
      # Attention sublayer
      self.ctx.launch(self.k_rmsnorm, (M, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQif", s["df2_res"], dl["in_ln"], s["df2_h16"], self.H, self.DF2_EPS))
      self._exl3_dense(dl["ac_proj"], s["df2_h16"], s["df2_dyn"], M, fp32_out=False)
      self.ctx.launch(self.k_df2_cprep, ((self.H + 255) // 256, M, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQiiii", s["df2_h16"], s["df2_dyn"], dl["ac_base"], s["df2_h16_b"],
                                  M, self.H, self.DF2_CONV_GROUP, self.DF2_DYN_STRIDE))
      self._exl3_dense(dl["q_proj"], s["df2_h16_b"], s["df2_q"], M, fp32_out=False)
      self._exl3_dense(dl["k_proj"], s["df2_h16_b"], s["df2_k"], M, fp32_out=False)
      self._exl3_dense(dl["v_proj"], s["df2_h16_b"], s["df2_v"], M, fp32_out=False)
      self.ctx.launch(self.k_df2_rope_ind, (self.DF2_NQ, M, 1), (64, 1, 1), 0,
                      struct.pack("<QQQiiff", s["df2_q"], dl["q_norm"], self.d_state, 0,
                                  self.DF2_NQ, self.DF2_EPS, self.DF2_ROPE_THETA))
      self.ctx.launch(self.k_df2_rope_ind, (self.DF2_NKV, M, 1), (64, 1, 1), 0,
                      struct.pack("<QQQiiff", s["df2_k"], dl["k_norm"], self.d_state, 0,
                                  self.DF2_NKV, self.DF2_EPS, self.DF2_ROPE_THETA))
      self.ctx.launch(self.k_df2_attn_sp, (self.DF2_NQ, swa_splits, 1), (128, 1, 1), 0,
                      struct.pack("<QQQQQQQQiiiiif",
                                  s["df2_q"], s["df2_k"], s["df2_v"], dl["k_ring"], dl["v_ring"],
                                  s["df2_swa_po"], s["df2_swa_ml"], self.d_state,
                                  self.DF2_NQ, self.DF2_NKV, self.DF2_SWA, M, swa_splits, self.SM_SCALE))
      self.ctx.launch(self.k_df2_attn_rd, (self.DF2_NQ, M, 1), (32, 1, 1), 0,
                      struct.pack("<QQQii", s["df2_swa_po"], s["df2_swa_ml"], s["df2_o"], self.DF2_NQ, swa_splits))
      self._exl3_dense(dl["o_proj"], s["df2_o"], s["df2_sub32"], M, fp32_out=True)
      self.ctx.launch(self.k_df2_cfin, ((self.H + 255) // 256, M, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQiiii", s["df2_sub32"], s["df2_dyn"], dl["ac_base"], s["df2_res"],
                                  M, self.H, self.DF2_CONV_GROUP, self.DF2_DYN_STRIDE))

      # MLP sublayer
      self.ctx.launch(self.k_rmsnorm, (M, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQif", s["df2_res"], dl["pa_ln"], s["df2_h16"], self.H, self.DF2_EPS))
      self._exl3_dense(dl["mc_proj"], s["df2_h16"], s["df2_dyn"], M, fp32_out=False)
      self.ctx.launch(self.k_df2_cprep, ((self.H + 255) // 256, M, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQiiii", s["df2_h16"], s["df2_dyn"], dl["mc_base"], s["df2_h16_b"],
                                  M, self.H, self.DF2_CONV_GROUP, self.DF2_DYN_STRIDE))
      self._exl3_dense(dl["gate"], s["df2_h16_b"], s["df2_g"], M, fp32_out=False)
      self._exl3_dense(dl["up"],   s["df2_h16_b"], s["df2_u"], M, fp32_out=False)
      n_mlp = M * self.DF2_I
      self.ctx.launch(self.k_df2_swiglu, ((n_mlp + 255) // 256, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQi", s["df2_g"], s["df2_u"], s["df2_g"], n_mlp))
      self._exl3_dense(dl["down"], s["df2_g"], s["df2_sub32"], M, fp32_out=True)
      self.ctx.launch(self.k_df2_cfin, ((self.H + 255) // 256, M, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQiiii", s["df2_sub32"], s["df2_dyn"], dl["mc_base"], s["df2_res"],
                                  M, self.H, self.DF2_CONV_GROUP, self.DF2_DYN_STRIDE))

    # 5. Final norm + Target LM head on draft rows 1..7 + Top-16 + candidate_selector.hidden_projection + pack!
    self.ctx.launch(self.k_rmsnorm, (M, 1, 1), (256, 1, 1), 0,
                    struct.pack("<QQQif", s["df2_res"], self.df2["norm"], s["df2_h16"], self.H, self.DF2_EPS))
    d_h_draft = s["df2_h16"] + self.H * 2  # rows 1..7
    self._exl3_dense(self.lm_head, d_h_draft, s["logits"], 7, fp32_out=True, ksplit=1)
    self.ctx.launch(self.k_df2_topk16, (7, 1, 1), (512, 1, 1), 0,
                    struct.pack("<QQQii", s["logits"], s["df2_topv"], s["df2_topi"], self.VOCAB, self.VOCAB))
    self.ctx.launch(self.k_df2_lin16, (self.DF2_SEL_RANK // 4, 1, 1), (128, 1, 1), 0,
                    struct.pack("<QQQiii", d_h_draft, self.df2["sel_hproj"], s["df2_gate"], 7, self.H, self.DF2_SEL_RANK))
    if fused_verify:
      self.ctx.launch(self.k_df2_packfull, (1, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQQQii", s["t_out_v"], self.d_state, s["df2_topv"], s["df2_topi"],
                                  s["df2_gate"], s["df2_pack"], 7, self.DF2_SEL_RANK))
    else:
      self.ctx.launch(self.k_df2_packbar1, (1, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQii", s["df2_topv"], s["df2_topi"], s["df2_gate"], s["df2_pack"], 7, self.DF2_SEL_RANK))

  def _get_graph(self, key):
    if key in self.graphs:
      return self.graphs[key]
    assert not self.ctx.pending
    if key == "m1_base":
      self._emit_forward(1, compute_logits=True, write_recurrent=True, capture_taps=False)
    elif key == "m1":
      self._emit_forward(1, compute_logits=True, write_recurrent=True, capture_taps=self.has_df2)
      if self.has_df2:
        self._emit_df2_ctx_append(1, ind_mode=False)
    elif key[0] == "verify":
      _, M = key
      self._emit_forward(M, compute_logits=True, write_recurrent=False, capture_taps=True)
    elif key == "commit_draft":
      self._emit_commit_and_df2_draft(fused_verify=False)
    elif key[0] == "vcd":
      # Wave 2 FUSED 1-ROUNDTRIP GRAPH: verify(M) -> GPU exact verify + anchor embed -> Mamba2 commit -> DF2 ctx + draft!
      _, M = key
      k_draft = M - 1
      self._emit_forward(M, compute_logits=True, write_recurrent=False, capture_taps=True, out_ids_va=self.s["t_out_v"])
      self.ctx.launch(self.k_verify_prep, (1, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQQQiii", self.s["t_out_v"], self.s["tok_ids"], self.d_state,
                                  self.d_embed_bf16, self.s["df2_mask_row"], self.s["df2_res"],
                                  k_draft, self.H, self.VOCAB))
      self._emit_commit_and_df2_draft(fused_verify=True)
    elif key[0] == "pf":
      _, M, do_df2, do_logits = key
      self._emit_forward(M, compute_logits=do_logits, write_recurrent=True, capture_taps=do_df2)
      if do_df2:
        self._emit_df2_ctx_append(M, ind_mode=False)
    else:
      raise ValueError(key)
    recs = self.ctx.pending
    self.ctx.pending = []
    va = self.ctx.graph_instantiate(recs)
    self.graphs[key] = va
    return va

  # --------------------------------------------------------------------------
  # High-level Execution APIs
  # --------------------------------------------------------------------------
  def prefill(self, token_ids: list[int], need_df2: bool = True) -> int:
    self.reset_state()
    n = len(token_ids)
    assert n > 0 and n < self.max_ctx
    arr = np.asarray(token_ids, dtype=np.int32)
    C = self.prefill_chunk
    use_df2 = self.has_df2 and need_df2
    df2_start = max(0, n - self.DF2_SWA)

    pos = 0
    while pos < n:
      rem = n - pos
      if rem >= C: m = C
      elif rem >= 64 and C > 64: m = 64
      elif rem >= 16: m = 16
      else: m = 1
      is_last = (pos + m == n)
      do_df2 = use_df2 and (pos + m > df2_start)
      tok_bytes = arr[pos:pos + m].tobytes()
      st_bytes = self._pack_state(pos, pos + m, 0, m, pos, pos + m)
      if m == 1 and is_last:
        g = self._get_graph("m1" if do_df2 else "m1_base")
      else:
        g = self._get_graph(("pf", m, do_df2, is_last))
      self._launch_fast_sync(tok_bytes, st_bytes, g)
      pos += m
      if do_df2:
        self.df2_ctx_len = pos

    self.pos = n
    return int(self._read_out_ids(1)[0])

  def step_m1(self, tok_id: int, update_df2: bool = False) -> int:
    tok_bytes = struct.pack("<i", tok_id)
    st_bytes = self._pack_state(self.pos, self.pos + 1, 0, 1, self.pos, self.pos + 1)
    g = self._get_graph("m1" if (self.has_df2 and update_df2) else "m1_base")
    self._launch_fast_sync(tok_bytes, st_bytes, g)
    self.pos += 1
    if self.has_df2 and update_df2:
      self.df2_ctx_len = self.pos
    return int(self._read_out_ids(1)[0])

  def generate_base(self, token_ids: list[int], max_new_tokens: int = 128,
                    on_batch=None, cancel_ev=None, already_prefilled_anchor: int | None = None,
                    prefill_dt: float = 0.0) -> tuple[list[int], dict]:
    self._get_graph("m1_base")
    if already_prefilled_anchor is not None:
      nxt = already_prefilled_anchor
      t_pf = prefill_dt
    else:
      t0 = time.perf_counter()
      nxt = self.prefill(token_ids, need_df2=False)
      t_pf = time.perf_counter() - t0
    out = [nxt]
    if on_batch is not None and nxt not in self.STOP_IDS:
      on_batch([nxt])
    t_dec0 = time.perf_counter()
    while len(out) < max_new_tokens and nxt not in self.STOP_IDS and self.pos + 1 < self.max_ctx:
      if cancel_ev is not None and cancel_ev.is_set():
        return out, {"cancelled": True}
      nxt = self.step_m1(nxt, update_df2=False)
      out.append(nxt)
      if on_batch is not None and nxt not in self.STOP_IDS:
        on_batch([nxt])
    t_dec = time.perf_counter() - t_dec0
    gen_steps = max(0, len(out) - 1)
    return out, {
      "prompt_toks": len(token_ids),
      "prefill_s": t_pf,
      "prefill_tps": len(token_ids) / max(t_pf, 1e-6),
      "gen_toks": len(out),
      "decode_s": t_dec,
      "decode_tps": gen_steps / max(t_dec, 1e-6),
    }

  def _run_commit_draft(self, anchor_tok: int, n_acc: int, ctx_before: int) -> tuple[list[int], list[float]]:
    ctx_after = ctx_before + n_acc
    tok_bytes = struct.pack("<i", anchor_tok)
    st_bytes = self._pack_state(ctx_after, ctx_after, 0, n_acc, ctx_before, ctx_after)
    g = self._get_graph("commit_draft")
    pack_bytes = 7 * 16 * 4 + 7 * 16 * 4 + 7 * self.DF2_SEL_RANK * 2  # 4480 B
    raw = self._launch_fast_d2h(tok_bytes, st_bytes, g, self.s["df2_pack"], pack_bytes)
    top_v = np.frombuffer(raw, dtype=np.float32, count=7 * 16, offset=0)
    top_i = np.frombuffer(raw, dtype=np.int32,   count=7 * 16, offset=7 * 16 * 4)
    gate  = np.frombuffer(raw, dtype=np.uint16,  count=7 * self.DF2_SEL_RANK, offset=2 * 7 * 16 * 4)
    self.host.df2_select(top_v, top_i, gate, anchor_tok, 7, self._h_draft_ids, self._h_draft_probs)
    return self._h_draft_ids.tolist(), self._h_draft_probs.tolist()

  def _choose_draft_k(self, probs: list[float], tau: float) -> int:
    # tau < 0 -> Bayes-optimal hardware cost model: argmax_k E[acc(k)] / T_vcd[k-1]!
    if tau < 0.0:
      best_k, best_tps = 1, -1.0
      surv = 1.0
      e_acc = 1.0
      for j in range(7):
        surv *= probs[j]
        e_acc += surv
        tps = e_acc / self.vcd_cost_ms[j]
        if tps > best_tps:
          best_tps = tps
          best_k = j + 1
      return best_k
    if tau == 0.0:
      return 7
    p_cum = 1.0
    k = 0
    for j in range(7):
      p_cum *= probs[j]
      if p_cum >= tau:
        k = j + 1
      else:
        break
    return max(1, k)

  def generate_dflash2(self, token_ids: list[int], max_new_tokens: int = 128,
                       tau: float | None = None, fixed_k: int | None = None,
                       auto_fastlane: bool = True, on_batch=None, cancel_ev=None,
                       already_prefilled_anchor: int | None = None, prefill_dt: float = 0.0) -> tuple[list[int], dict]:
    assert self.has_df2, "DFlash-2 not loaded"
    use_tau = self.dyn_tau if tau is None else float(tau)
    if fixed_k is not None:
      use_tau = 0.0

    # Pre-instantiate commit_draft, m1, + fused 1-roundtrip vcd graphs before timing!
    self._get_graph("commit_draft")
    self._get_graph("m1")
    if fixed_k is not None:
      self._get_graph(("vcd", fixed_k + 1))
    else:
      for vm in range(2, 9):
        self._get_graph(("vcd", vm))

    if already_prefilled_anchor is not None:
      anchor = already_prefilled_anchor
      t_pf = prefill_dt
    else:
      t0 = time.perf_counter()
      anchor = self.prefill(token_ids, need_df2=True)
      t_pf = time.perf_counter() - t0
    out = [anchor]
    if on_batch is not None and anchor not in self.STOP_IDS:
      on_batch([anchor])
    if anchor in self.STOP_IDS or max_new_tokens <= 1:
      return out, {"prompt_toks": len(token_ids), "prefill_s": t_pf, "prefill_tps": len(token_ids)/max(t_pf,1e-6),
                   "gen_toks": len(out), "decode_s": 0.0, "decode_tps": 0.0, "rounds": 0, "tok_per_round": 0.0,
                   "avg_verify_m": 0.0, "tau": use_tau}

    t_dec0 = time.perf_counter()
    rounds = 0
    total_acc = 0
    total_vm = 0
    m1_steps = 0
    ema_acc = 3.0
    low_streak = 0

    # Round 0 draft (n_acc=0: Mamba-2 & DFlash-2 ctx already committed through self.pos!)
    draft_ids, draft_probs = self._run_commit_draft(anchor, n_acc=0, ctx_before=self.pos)
    pack_full_bytes = 10 * 4 + 7 * 16 * 4 + 7 * 16 * 4 + 7 * self.DF2_SEL_RANK * 2  # 4520 B

    while len(out) < max_new_tokens and self.pos + 8 < self.max_ctx:
      if cancel_ev is not None and cancel_ev.is_set():
        return out, {"cancelled": True}
      rem = max_new_tokens - len(out)
      k_draft = fixed_k if fixed_k is not None else self._choose_draft_k(draft_probs, use_tau)
      k_draft = min(k_draft, rem, 7)
      vm = k_draft + 1  # [anchor, d_0, ..., d_{k_draft-1}]

      tok_bytes = struct.pack(f"<{vm}i", anchor, *draft_ids[:k_draft])
      st_bytes = self._pack_state(self.pos, self.pos + vm, 0, 0, self.pos, self.pos, k_draft, 0)
      g_vcd = self._get_graph(("vcd", vm))
      raw = self._launch_fast_d2h(tok_bytes, st_bytes, g_vcd, self.s["df2_pack"], pack_full_bytes)

      hdr = struct.unpack_from("<10i", raw, 0)
      t_out = hdr[:vm]
      n_acc_gpu, new_anchor_gpu = hdr[8], hdr[9]

      # Exact lossless greedy verification (matches GPU cas_verify_and_prep_df2!)
      n_match = 0
      stopped = False
      batch_new = []
      for j in range(k_draft):
        tgt_tok = int(t_out[j])
        if tgt_tok == draft_ids[j]:
          out.append(tgt_tok)
          if tgt_tok not in self.STOP_IDS:
            batch_new.append(tgt_tok)
          n_match += 1
          if tgt_tok in self.STOP_IDS or len(out) >= max_new_tokens:
            stopped = True
            break
        else:
          out.append(tgt_tok)
          if tgt_tok not in self.STOP_IDS:
            batch_new.append(tgt_tok)
          anchor = tgt_tok
          if tgt_tok in self.STOP_IDS or len(out) >= max_new_tokens:
            stopped = True
          break
      else:
        bonus = int(t_out[k_draft])
        out.append(bonus)
        if bonus not in self.STOP_IDS:
          batch_new.append(bonus)
        anchor = bonus
        if bonus in self.STOP_IDS or len(out) >= max_new_tokens:
          stopped = True

      if on_batch is not None and batch_new:
        on_batch(batch_new)

      n_acc = n_match + 1
      rounds += 1
      total_acc += n_acc
      total_vm += vm
      self.pos += n_acc_gpu
      self.df2_ctx_len = self.pos

      if stopped:
        break

      anchor = int(new_anchor_gpu)
      ema_acc = 0.75 * ema_acc + 0.25 * n_acc
      low_streak = (low_streak + 1) if n_acc <= 2 else 0

      # Adaptive M=1 fast-lane ONLY for sustained low-acceptance prose (never interrupts Math/Code/Reasoning!):
      # keeps DFlash-2 SWA synced at ~128 tok/s, then re-probes after 24 tokens if structure/code begins!
      if auto_fastlane and fixed_k is None and rounds >= 8 and ema_acc < 1.50 and low_streak >= 6:
        burst = min(24, max_new_tokens - len(out))
        for _ in range(burst):
          if cancel_ev is not None and cancel_ev.is_set():
            return out, {"cancelled": True}
          if self.pos + 8 >= self.max_ctx:
            break
          anchor = self.step_m1(anchor, update_df2=True)
          out.append(anchor)
          m1_steps += 1
          if anchor not in self.STOP_IDS and on_batch is not None:
            on_batch([anchor])
          if anchor in self.STOP_IDS or len(out) >= max_new_tokens:
            stopped = True
            break
        if stopped or len(out) >= max_new_tokens or self.pos + 8 >= self.max_ctx:
          break
        draft_ids, draft_probs = self._run_commit_draft(anchor, n_acc=0, ctx_before=self.pos)
        low_streak = 0
        continue

      top_v = np.frombuffer(raw, dtype=np.float32, count=7 * 16, offset=40)
      top_i = np.frombuffer(raw, dtype=np.int32,   count=7 * 16, offset=40 + 7 * 16 * 4)
      gate  = np.frombuffer(raw, dtype=np.uint16,  count=7 * self.DF2_SEL_RANK, offset=40 + 2 * 7 * 16 * 4)
      self.host.df2_select(top_v, top_i, gate, anchor, 7, self._h_draft_ids, self._h_draft_probs)
      draft_ids = self._h_draft_ids.tolist()
      draft_probs = self._h_draft_probs.tolist()

    t_dec = time.perf_counter() - t_dec0
    gen_steps = max(0, len(out) - 1)
    return out, {
      "prompt_toks": len(token_ids),
      "prefill_s": t_pf,
      "prefill_tps": len(token_ids) / max(t_pf, 1e-6),
      "gen_toks": len(out),
      "decode_s": t_dec,
      "decode_tps": gen_steps / max(t_dec, 1e-6),
      "rounds": rounds,
      "m1_steps": m1_steps,
      "tok_per_round": total_acc / max(rounds, 1),
      "avg_verify_m": total_vm / max(rounds, 1),
      "tau": use_tau,
    }


def format_chat(prompt: str, enable_thinking: bool = False) -> str:
  # Official Nemotron-Labs Cascade-3 chat_template.jinja format
  s = f"<|im_start|>system\n<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
  if enable_thinking:
    s += "<think>"
  else:
    s += "<think></think>"
  return s


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--model-dir", default=str(MODEL_DIR))
  ap.add_argument("--dflash-dir", default=str(DFLASH_DIR))
  ap.add_argument("--kv", default="q4", choices=["q4", "q8", "k3v2", "fp16"])
  ap.add_argument("--max-ctx", type=int, default=1048576)
  ap.add_argument("--prefill-chunk", type=int, default=128)
  ap.add_argument("--no-dflash", action="store_true")
  ap.add_argument("--tau", type=float, default=0.35)
  ap.add_argument("--fixed-k", type=int, default=None)
  ap.add_argument("--max-new", type=int, default=128)
  ap.add_argument("--thinking", action="store_true")
  ap.add_argument("--prompt", default="Write a Python function to compute the nth Fibonacci number iteratively with O(1) space and explain its time complexity.")
  ap.add_argument("--verify-parity", action="store_true")
  ap.add_argument("--bench", action="store_true")
  ap.add_argument("--niah-ctx", type=int, default=0)
  ap.add_argument("--no-gemv", action="store_true")
  args = ap.parse_args()

  r = Cascade3Runner(
      model_dir=Path(args.model_dir),
      dflash_dir=None if args.no_dflash else Path(args.dflash_dir),
      kv_mode=args.kv,
      max_ctx=args.max_ctx,
      prefill_chunk=args.prefill_chunk,
      use_dflash=not args.no_dflash,
      dyn_tau=args.tau,
      use_gemv=not args.no_gemv,
  )

  if args.bench:
    prompts = [
      ("code", "Write a Python class implementing a thread-safe LRU cache with O(1) get and put operations using a doubly linked list and hash map, including full type hints and docstrings.", False),
      ("math", "Prove step by step that the sum of the first n odd positive integers equals n^2, and then compute the sum of all odd integers between 101 and 999 inclusive.", False),
      ("prose", "Explain in clear prose how hybrid Mamba-2 and attention transformer architectures combine constant-memory recurrence with exact long-range retrieval.", False),
      ("reasoning", "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost? Explain carefully.", True),
    ]
    for dom, p, thk in prompts:
      ids = r.tok.encode(format_chat(p, enable_thinking=thk)).ids
      ob, sb = r.generate_base(ids, max_new_tokens=args.max_new)
      print(f"\n[{dom.upper()} BASE M=1] {sb['decode_tps']:.1f} tok/s | pf={sb['prefill_tps']:.1f} | {sb['gen_toks']} toks", flush=True)
      if not args.no_dflash:
        for label, tau_v, fk_v in [("bayes", -1.0, None), ("cum:0.35", 0.35, None), ("cum:0.45", 0.45, None), ("fix:7", 0.0, 7)]:
          od, sd = r.generate_dflash2(ids, max_new_tokens=args.max_new, tau=tau_v, fixed_k=fk_v)
          n_cmp = min(len(ob), len(od))
          eq = sum(1 for a, b in zip(ob[:n_cmp], od[:n_cmp]) if a == b)
          fdiff = next((i for i in range(n_cmp) if ob[i] != od[i]), -1)
          print(f"  [{dom.upper()} DF2 {label:8s}] {sd['decode_tps']:.1f} tok/s ({sd['decode_tps']/max(sb['decode_tps'],1e-6):.2f}x) | "
                f"{sd['tok_per_round']:.2f} tok/rnd (avg M={sd['avg_verify_m']:.2f}, m1={sd.get('m1_steps',0)}) | parity={eq}/{n_cmp} (diff={fdiff})", flush=True)
        print("  SAMPLE:", r.tok.decode(od[:60]).replace("\n", "\\n")[:180], flush=True)
    if args.niah_ctx > 0:
      filler = r.tok.encode("In distributed systems engineering, careful profiling of memory hierarchies and bandwidth bounds enables high throughput across heterogeneous interconnects. ").ids
      needle = r.tok.encode("\n\nIMPORTANT SECRET FACT: The secret vault override passcode for Project Cascade is TITANIUM-PHOENIX-8492.\n\n").ids
      q_head = r.tok.encode("<|im_start|>system\n<|im_end|>\n<|im_start|>user\nRead the following long document carefully and remember every detail.\n\n").ids
      q_tail = r.tok.encode("\n\nBased on the text above, what is the exact secret vault override passcode for Project Cascade?<|im_end|>\n<|im_start|>assistant\n<think></think>").ids
      target = args.niah_ctx
      body_len = target - len(q_head) - len(needle) - len(q_tail)
      reps_before = max(1, int(body_len * 0.45) // len(filler))
      reps_after  = max(1, (body_len - reps_before * len(filler)) // len(filler))
      doc = q_head + filler * reps_before + needle + filler * reps_after + q_tail
      print(f"\n[NIAH {len(doc)} toks] Prefilling...", flush=True)
      od, sd = r.generate_dflash2(doc, max_new_tokens=48, tau=0.25)
      ans = r.tok.decode(od)
      ok = "TITANIUM-PHOENIX-8492" in ans
      print(f"[NIAH {len(doc)} toks] {'PASS' if ok else 'FAIL'} | pf={sd['prefill_tps']:.1f} tok/s ({sd['prefill_s']:.1f}s) | "
            f"dec={sd['decode_tps']:.1f} tok/s ({sd['tok_per_round']:.2f} tok/rnd) | ans={ans.strip()[:140]!r}", flush=True)
    return

  text_in = format_chat(args.prompt, enable_thinking=args.thinking)
  ids = r.tok.encode(text_in).ids
  print(f"\nPrompt ({len(ids)} toks): {args.prompt}", flush=True)

  if args.verify_parity or args.no_dflash:
    out_b, st_b = r.generate_base(ids, max_new_tokens=args.max_new)
    print(f"\n[BASE M=1] {st_b['decode_tps']:.1f} tok/s | prefill {st_b['prefill_tps']:.1f} tok/s | {st_b['gen_toks']} toks", flush=True)
    print(r.tok.decode(out_b))

  if not args.no_dflash:
    out_d, st_d = r.generate_dflash2(ids, max_new_tokens=args.max_new, tau=args.tau, fixed_k=args.fixed_k)
    print(f"\n[DFLASH-2 tau={st_d['tau']}] {st_d['decode_tps']:.1f} tok/s | prefill {st_d['prefill_tps']:.1f} tok/s | "
          f"{st_d['tok_per_round']:.2f} tok/rnd (avg M={st_d['avg_verify_m']:.2f}) | {st_d['gen_toks']} toks", flush=True)
    print(r.tok.decode(out_d))
    if args.verify_parity:
      n_cmp = min(len(out_b), len(out_d))
      match = sum(1 for a, b in zip(out_b[:n_cmp], out_d[:n_cmp]) if a == b)
      first_diff = next((i for i in range(n_cmp) if out_b[i] != out_d[i]), -1)
      print(f"\n=== PARITY CHECK: {match}/{n_cmp} exact token match (first_diff={first_diff}) ===", flush=True)


if __name__ == "__main__":
  main()
