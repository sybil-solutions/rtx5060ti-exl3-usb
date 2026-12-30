#!/usr/bin/env python3
"""
run_inkling2_v4.py — Wave 4 Ultra-Fast Bare-Metal Inkling-2-Mini (EXL3 3.60bpw) +
Bundled 3-Layer MTP/DFlare + 1-Bit POPC/INT4 Draft Head + 262,144-Token (256K) Paged H32 KV
on single NVIDIA RTX 5060 Ti 16GB over Chestnut ASM2464 USB4 (Mac mini M4).

All custom sm_120 kernels compile with 0 bytes stack frame & 0 bytes register spill:
  - Optimal 7-bit SplitK dense (wq/gate ks=3, wo ks=4, wk/wv/wr ks=9 -> 405 GB/s)
  - High-throughput M=64/128 EXL3 dense prefill (qwen4_dense_m64_kernel, 4x weight reuse)
  - Dual Gate+Up single-launch + TN=256 Down 3.5-bit Grouped MoE (100% deterministic M=1..128)
  - Wave 1.5 Quarter-Warp Softmax + Paired-V sh_vp 262K Global KV (300 GB/s) & 40x SWA-1024 (0.79 ms)
  - Fused Q/K/R/V Norm+Clip (-144 launches), M=1..128 parallel MessageGate & Router
  - Fused single-graph commit_and_draft (2 USB4 round-trips/round, dynamic n_acc store/commit)
  - 1-Bit per-word 5-bit __popc() Full-200K Screener (0.156 ms, 370 GB/s) + INT4 Re-rank (0.035 ms)
  - Apple M4 ARM64 NEON mul1 embedding decoder (libinkling2_host.dylib, 0.029 ms for M=5, 0.000 maxerr)
"""

import ctypes
import fcntl
import json
import math
import os
import re
import struct
import sys
import time
from pathlib import Path
import numpy as np
import tokenizers
import tgcu

MODEL_DIR = Path.home() / "models/inkling-2-mini-exl3-3.60bpw"
_HERE = Path(__file__).resolve().parent
CUBIN_DIR = (_HERE / "cubins") if (_HERE / "cubins/inkling2_fast_kv_sm120.cubin").exists() else (Path.home() / "b5060")
HOST_DYLIB = (_HERE / "host/libinkling2_host.dylib") if (_HERE / "host/libinkling2_host.dylib").exists() else (Path.home() / "b5060/libinkling2_host.dylib")


def align256(n: int) -> int:
  return (n + 255) & ~255


def pg_bytes(b: int) -> int:
  return (32 * 128 * 2) if b == 16 else (32 * 4 * b * 4 + 32 * 4 * 2)


def bf16_to_f32(raw_bytes: bytes) -> np.ndarray:
  u16 = np.frombuffer(raw_bytes, dtype=np.uint16)
  return (u16.astype(np.uint32) << 16).view(np.float32)


def f16_to_f32(raw_bytes: bytes) -> np.ndarray:
  return np.frombuffer(raw_bytes, dtype=np.float16).astype(np.float32)


def exl3_smem_bytes(tn: int, bits: int, half_k: bool, stages: int | None = None) -> int:
  if stages is None:
    stages = 3 if (tn == 128 or bits <= 4) else 2
  tile_u16 = 16 * bits + (8 if half_k else 0)
  sh_a = 2 * 16 * 128 * 2
  sh_b = stages * 4 * (tn // 16) * (tile_u16 // 8) * 16
  epi = 16 * tn * 4
  return max(sh_a + sh_b, epi)


def dense_m64_smem_bytes(bits: int, half_k: bool = False, stages: int = 2) -> int:
  tile_u16 = 16 * bits + (8 if half_k else 0)
  sh_a = 64 * 128 * 2  # 16,384 B
  sh_b = stages * 4 * 8 * (tile_u16 // 8) * 16
  return max(sh_a + sh_b, 16 * 128 * 4)


class SafetensorStore:
  def __init__(self, model_dir: Path):
    self.model_dir = Path(model_dir)
    self.weight_map = json.loads((self.model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    self.files, self.headers, self.data_off = {}, {}, {}
    F_NOCACHE = 48
    for fn in sorted(set(self.weight_map.values())):
      f = open(self.model_dir / fn, "rb", buffering=0)
      try:
        fcntl.fcntl(f.fileno(), F_NOCACHE, 1)
      except Exception:
        pass
      n = struct.unpack("<Q", f.read(8))[0]
      hdr = json.loads(f.read(n))
      self.files[fn], self.headers[fn], self.data_off[fn] = f, hdr, 8 + n

  def info(self, key: str):
    fn = self.weight_map[key]
    return fn, self.headers[fn][key]

  def read_bytes(self, key: str):
    fn, meta = self.info(key)
    f = self.files[fn]
    s, e = meta["data_offsets"]
    return os.pread(f.fileno(), e - s, self.data_off[fn] + s), meta["dtype"], meta["shape"]

  def mmap_i16(self, key: str):
    fn, meta = self.info(key)
    s, e = meta["data_offsets"]
    off = self.data_off[fn] + s
    return np.memmap(self.model_dir / fn, dtype=np.int16, mode="r", offset=off, shape=tuple(meta["shape"]))

  def close(self):
    for f in self.files.values():
      try:
        f.close()
      except Exception:
        pass
    self.files.clear()


class NEONEmbedDecoder:
  """Zero-overhead Apple M4 ARM64 NEON mul1 embedding decoder (falls back to NumPy if dylib absent)."""

  def __init__(self, st: SafetensorStore, signs_f16_bytes: bytes):
    self.embed_mm = st.mmap_i16("model.llm.embed.trellis")
    self.signs_u16 = np.ascontiguousarray(np.frombuffer(signs_f16_bytes, dtype=np.uint16))
    self.embed_signs = np.frombuffer(signs_f16_bytes, dtype=np.float16).reshape(9, 256).astype(np.float32)
    self._lib = None
    self._ctx = None
    if HOST_DYLIB.exists():
      try:
        fn, meta = st.info("model.llm.embed.trellis")
        emb_path = str(st.model_dir / fn).encode("utf-8")
        emb_off = int(st.data_off[fn] + meta["data_offsets"][0])
        lib = ctypes.CDLL(str(HOST_DYLIB))
        lib.inkling2_host_init.argtypes = [ctypes.c_char_p, ctypes.c_uint64, ctypes.c_void_p]
        lib.inkling2_host_init.restype = ctypes.c_void_p
        lib.inkling2_host_embed.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_void_p]
        lib.inkling2_host_free.argtypes = [ctypes.c_void_p]
        self._ctx = lib.inkling2_host_init(emb_path, ctypes.c_uint64(emb_off), ctypes.c_void_p(self.signs_u16.ctypes.data))
        if self._ctx:
          self._lib = lib
      except Exception as e:
        print(f"[Inkling2-V4] NEON dylib load warning ({e}); falling back to NumPy", flush=True)
        self._lib = None
    if self._lib is None:
      s = np.arange(65536, dtype=np.uint64)
      prod = (s * np.uint64(0x83DCD12D)) & np.uint64(0xFFFFFFFF)
      bsum = (prod & 255) + ((prod >> 8) & 255) + ((prod >> 16) & 255) + ((prod >> 24) & 255)
      h = 1024.0 + bsum.astype(np.float32)
      k_inv = np.array([0x1eee], dtype=np.uint16).view(np.float16).astype(np.float32)[0]
      k_bias = np.array([0xc931], dtype=np.uint16).view(np.float16).astype(np.float32)[0]
      self._cb = (h * k_inv + k_bias).astype(np.float16).astype(np.float32)
      self._bit_idx = np.arange(256, dtype=np.int64) * 6

  def decode(self, token_ids, out_buf: np.ndarray | None = None) -> np.ndarray:
    arr = np.ascontiguousarray(token_ids, dtype=np.int32)
    M = int(arr.size)
    if out_buf is None or out_buf.shape[0] < M:
      out = np.empty((M, 2304), dtype=np.float32)
    else:
      out = out_buf[:M]
    if self._lib is not None and self._ctx:
      self._lib.inkling2_host_embed(
        self._ctx, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), M, ctypes.c_void_p(out.ctypes.data)
      )
      return out
    rows = np.asarray(self.embed_mm[arr], dtype=np.int16)
    rings = rows.reshape(M * 9, 97)
    scales = rings[:, 0].view(np.float16).astype(np.float32)
    stream = rings[:, 1:].view(np.uint16).astype(np.int64)
    b = self._bit_idx
    w_idx = b >> 4
    w_nxt = (w_idx + 1) % 96
    win = stream[:, w_idx] | (stream[:, w_nxt] << 16)
    syms = (win >> (b & 15)) & 63
    states = (syms | (np.roll(syms, 1, axis=1) << 6) | (np.roll(syms, 2, axis=1) << 12)) & 0xFFFF
    vals = self._cb[states] * scales[:, None]
    y = vals.reshape(-1, 256).copy()
    h = 1
    while h < 256:
      y = y.reshape(-1, 256 // (2 * h), 2, h)
      a, b2 = y[:, :, 0, :], y[:, :, 1, :]
      y = np.stack((a + b2, a - b2), axis=2)
      h <<= 1
    y = y.reshape(M, 9, 256) * (256.0 ** -0.5) * self.embed_signs[None, :, :]
    out[:] = y.reshape(M, 2304)
    return out

  def close(self):
    if self._lib is not None and self._ctx:
      self._lib.inkling2_host_free(self._ctx)
      self._ctx = None


class Inkling2V4Runner:
  """Wave 4 100%-Resident Inkling-2-Mini + Bundled 3-Layer MTP/DFlare + 262K KV + 1-Bit POPC Draft Head."""

  HYBRID_PASS = [(4, 4), (3, 2), (3, 2), (3, 2), (3, 2), (3, 2), (3, 2), (4, 4)]

  def __init__(
    self,
    model_dir: Path = MODEL_DIR,
    kv_mode: str = "q4",
    max_ctx: int = 262144,
    comp_a: float = 0.65,
    n_recent: int = 0,
    mtp_kv_bits: tuple[int, int] = (3, 2),
    mtp_comp_a: float = 0.65,
    mtp_n_recent: int = 64,
    use_fast_draft_head: bool = True,
    prefill_chunk: int = 128,
    verify_k: int = 6,
    glob_splits: int = 27,
  ):
    t0 = time.perf_counter()
    self.model_dir = Path(model_dir)
    self.kv_mode = kv_mode.lower()
    self.max_ctx = int(max_ctx)
    self.comp_a = float(comp_a)
    self.n_recent = int(n_recent)
    self.mtp_kv_bits = mtp_kv_bits
    self.mtp_comp_a = float(mtp_comp_a)
    self.mtp_n_recent = int(mtp_n_recent)
    self.use_fast_draft_head = bool(use_fast_draft_head)
    self.prefill_chunk = int(prefill_chunk)
    self.verify_k = int(verify_k)
    self.glob_splits = int(glob_splits)

    root_cfg = json.loads((self.model_dir / "config.json").read_text())
    self.cfg = root_cfg["text_config"]
    self.mcfg = root_cfg["mtp_config"]
    self.tok = tokenizers.Tokenizer.from_file(str(self.model_dir / "tokenizer.json")).compile()
    self.st = SafetensorStore(self.model_dir)

    # Zero-copy mmap mul1 embeddings in Mac mini RAM + Apple M4 NEON decoder!
    signs_b, _, _ = self.st.read_bytes("model.llm.embed.signs")
    self.embed_dec = NEONEmbedDecoder(self.st, signs_b)
    self._h_emb_buf = np.empty((128, 2304), dtype=np.float32)

    # Target model dimensions
    self.H = self.cfg["hidden_size"]                  # 2304
    self.I = self.cfg["intermediate_size"]            # 1152
    self.NL = self.cfg["num_hidden_layers"]           # 24
    self.NQ = self.cfg["num_attention_heads"]         # 24
    self.NKV = self.cfg["num_key_value_heads"]        # 8
    self.D = self.cfg["head_dim"]                     # 128
    self.D_REL = self.cfg["d_rel"]                    # 16
    self.REL_EXT = self.cfg["rel_extent"]             # 1024
    self.SWA_WIN = self.cfg["sliding_window_size"]    # 1024
    self.V = self.cfg["unpadded_vocab_size"]          # 200058
    self.RMS_EPS = float(self.cfg["rms_norm_eps"])
    self.SM_SCALE = 1.0 / math.sqrt(self.D)
    self.QK_CLIP = float(self.cfg["qk_l2_clip_threshold"])
    self.REL_CLIP = float(self.cfg["rel_l2_clip_threshold"])
    self.LOG_ALPHA = float(self.cfg["log_scaling_alpha"])
    self.LOG_FLOOR = float(self.cfg["log_scaling_n_floor"])
    self.SOFTCAP = float(self.cfg["final_logit_softcapping"])
    self.GATE_SC = float(self.cfg["mlp_gate_softcap"])
    self.UP_SC = float(self.cfg["mlp_up_softcap"])
    self.ROUTE_SCALE = float(self.cfg["route_scale"])
    self.NE = self.cfg["n_routed_experts"]            # 128
    self.TOPK = self.cfg["num_experts_per_tok"]       # 8
    self.BS = self.cfg["n_layers_per_attn_res_block"] # 6
    self.MAX_BLOCKS = self.NL // self.BS              # 4
    self.SLOTS = 1 + self.MAX_BLOCKS + 2              # 7
    self.LOCAL_IDS = set(self.cfg["local_layer_ids"])
    self.CORE_START = self.cfg["loop_config"]["core_start"]  # 6
    self.CORE_END = self.cfg["loop_config"]["core_end"]      # 18
    self.NUM_PASSES = self.cfg["loop_config"]["num_passes"]  # 3
    # NOTE: <|content_model_end_sampling|> = 200006 is the ONLY true end-of-turn EOS!
    # <|end_message|> = 200010 separates thinking/text/tool sub-messages within a single turn!
    self.EOS_TURN_ID = 200006
    self.END_MSG_ID = 200010
    self.EOS_IDS = {200006}

    # MTP/DFlare dimensions
    self.mH = self.mcfg["hidden_size"]
    self.mI = self.mcfg["intermediate_size"]
    self.mNL = self.mcfg["num_hidden_layers"]         # 3
    self.mNQ = self.mcfg["num_attention_heads"]       # 24
    self.mNKV = self.mcfg["num_key_value_heads"]      # 8
    self.mD = self.mcfg["head_dim"]                   # 128
    self.mBLK = self.mcfg["block_size"]               # 8
    self.mRANK = self.mcfg["markov_rank"]             # 256
    self.mSWA = self.mcfg["sliding_window_size"]      # 1024
    self.mLOCAL = set(self.mcfg["local_layer_ids"])   # {0, 2}
    self.mEPS = float(self.mcfg["rms_norm_eps"])
    self.mROPE = float(self.mcfg["rope_theta"])
    self.mSCALE = 1.0 / math.sqrt(self.mD)

    # 48-step looped execution schedule: (layer_idx, pass_idx, eff_idx, is_swa, swa_or_glob_slot)
    self.schedule = []
    swa_c, glob_c = 0, 0
    seq = list(range(self.CORE_START))
    seq_passes = [0] * self.CORE_START
    for p in range(self.NUM_PASSES):
      for l in range(self.CORE_START, self.CORE_END):
        seq.append(l); seq_passes.append(p)
    for l in range(self.CORE_END, self.NL):
      seq.append(l); seq_passes.append(0)
    for eff_i, (l, p) in enumerate(zip(seq, seq_passes)):
      is_swa = l in self.LOCAL_IDS
      if is_swa:
        self.schedule.append((l, p, eff_i, True, swa_c)); swa_c += 1
      else:
        self.schedule.append((l, p, eff_i, False, glob_c)); glob_c += 1
    self.NUM_SWA_EFF = swa_c    # 40
    self.NUM_GLOB_EFF = glob_c  # 8

    # Load GPU context & zero-spill sm_120 cubins
    self.ctx = tgcu.Context()
    self._load_modules()
    self._load_weights()
    self._load_mtp_weights()
    self._alloc_scratch()

    # Build 1-bit POPC + INT4 exact draft head from live 5-bit EXL3 unembed (~230 ms!)
    self.d_dh_w1 = self.d_dh_w1sc = self.d_dh_w4 = self.d_dh_sc4 = 0
    if self.use_fast_draft_head:
      self._build_fast_draft_head()

    # Allocate 262K Target KV + 262K MTP L1 KV
    self.graphs = {}
    self.kv_alloc = None
    self.mtp_gkv = None
    self.kv_arena_bytes = int(2.38 * 1073741824)  # fits 262,144 Q4 (2.250 GiB) + sinks!
    self.kv_arena = self.ctx.malloc(self.kv_arena_bytes)
    self.mtp_gkv_arena_bytes = int(0.24 * 1073741824)  # fits 262,144 K3V2 (0.192 GiB) or Q4 (0.281 GiB if larger)
    self.mtp_gkv_arena = self.ctx.malloc(self.mtp_gkv_arena_bytes)

    self.configure_kv(self.kv_mode, self.max_ctx, comp_a=self.comp_a, n_recent=self.n_recent,
                      mtp_kv_bits=self.mtp_kv_bits, mtp_comp_a=self.mtp_comp_a, mtp_n_recent=self.mtp_n_recent)

    self.pos = 0
    self.mtp_ctx_len = 0
    tot_vram = (
      self.weight_bytes + self.mtp_weight_bytes + self.swa_total_bytes + self.mtp_swa_bytes
      + self.kv_alloc["total_bytes"] + self.mtp_gkv["total_bytes"] + self.draft_head_bytes
    )
    print(
      f"[Inkling2-V4] Ready in {time.perf_counter()-t0:.1f}s | "
      f"tgt={self.weight_bytes/1073741824:.3f} + mtp={self.mtp_weight_bytes/1073741824:.3f} + "
      f"swa={(self.swa_total_bytes+self.mtp_swa_bytes)/1048576:.0f}MiB + "
      f"kv({self.kv_mode}@{self.max_ctx})={self.kv_alloc['total_bytes']/1073741824:.3f} + "
      f"mtp_kv={self.mtp_gkv['total_bytes']/1073741824:.3f} + "
      f"1bit_dh={self.draft_head_bytes/1048576:.0f}MiB = {tot_vram/1073741824:.3f} GiB VRAM | "
      f"NEON={'ON' if self.embed_dec._lib else 'OFF'}",
      flush=True,
    )

  def _load_modules(self):
    def mod(name):
      p = CUBIN_DIR / name
      if not p.exists():
        p = Path("/Users/sero/b5060") / name
      return tgcu.Module(self.ctx, p.read_bytes())

    self.mod_sk    = mod("exl3_splitk_sm120.cubin")
    self.mod_exl   = mod("inkling2_exl3_sm120.cubin")
    self.mod_fast  = mod("inkling2_fast_kv_sm120.cubin")
    self.mod_ink   = mod("inkling2_ops_sm120.cubin")
    self.mod_ops   = mod("muse_ops_kv_sm120.cubin")
    self.mod_kv    = mod("kv_paged_tc_sm120.cubin")
    self.mod_mtp   = mod("inkling2_mtp_sm120.cubin")

    def find_k(m, *subs):
      for nm, k in m.kernels.items():
        if all(s in nm for s in subs):
          return k
      return None

    self._find_sk = lambda bits, hk, fp32, tn, thr: find_k(
      self.mod_sk,
      f"ILi{bits}E{'Lb1' if hk else 'Lb0'}E{'Lb1' if fp32 else 'Lb0'}ELi2ELi{tn}ELi4E",
      f"ELi{thr}E",
    )

    # M=64 dense EXL3 prefill kernels (7-bit target, 8-bit MTP ctx, 5-bit unembed)
    self.k_m64 = {
      (7, False): find_k(self.mod_exl, "qwen4_dense_m64_kernel", "ILi7ELb0ELb0E"),
      (7, True):  find_k(self.mod_exl, "qwen4_dense_m64_kernel", "ILi7ELb0ELb1E"),
      (8, False): find_k(self.mod_exl, "qwen4_dense_m64_kernel", "ILi8ELb0ELb0E"),
      (5, True):  find_k(self.mod_exl, "qwen4_dense_m64_kernel", "ILi5ELb0ELb1E"),
    }

    # Wave 1.5 Dual-GU + Down 3.5-bit Grouped MoE (0 spill, 100% deterministic M=1..128!):
    #   - M == 1 : GU(128,128,s3) + DN(256,256,s3) -> 3.89 ms (343.6 GB/s!)
    #   - M >= 2 : GU(384,256,s2) + DN(384,256,s2) -> 13.60 ms @ M=5 (344 GB/s), 19.48 ms @ M=8 (361 GB/s), 66.7 ms @ M=128 (359 GB/s!)
    self.k_moe_grp_128    = self.mod_exl.kernels["inkling2_moe_group_slots_128"]
    self.k_moe_gu_128_s3  = find_k(self.mod_exl, "inkling2_moe_dual_gu_grouped_kernel", "ILi3ELb1ELi2ELi128ELi4ELi3ELi128E")
    self.k_moe_dn_256_256 = find_k(self.mod_exl, "inkling2_moe_grouped_splitk_kernel", "ILi3ELb1ELb1ELi2ELi256ELi4ELi3ELi256ELi2ELb1E")
    self.k_moe_gu_384_s2  = find_k(self.mod_exl, "inkling2_moe_dual_gu_grouped_kernel", "ILi3ELb1ELi2ELi384ELi4ELi2ELi256E")
    self.k_moe_dn_384_s2  = find_k(self.mod_exl, "inkling2_moe_grouped_splitk_kernel", "ILi3ELb1ELb1ELi2ELi384ELi4ELi2ELi256ELi2ELb1E")
    self.smem_gu_128_s3   = exl3_smem_bytes(128, 3, True, stages=3)
    self.smem_dn_256_s3   = exl3_smem_bytes(256, 3, True, stages=3)
    self.smem_384_s2      = exl3_smem_bytes(384, 3, True, stages=2)

    # Wave 1.5 KV + SWA + Fused QKRV + Generalized M=1..128 MessageGate/Router + 1-Bit POPC Draft Head + Dyn Commit
    self.k_paged_fast = {}
    for kb, vb in [(4, 4), (4, 3), (3, 2), (2, 2)]:
      for unif in (False, True):
        tag = f"ILi{kb}ELi{vb}ELb{1 if unif else 0}EE"
        self.k_paged_fast[(kb, vb, unif)] = find_k(self.mod_fast, "inkling2_paged_attn_fast_m5_ind", tag)
    self.k_swa_fast       = self.mod_fast.kernels["inkling2_swa_attn_fast_m5_ind"]
    self.k_mtp_swa_mrg    = self.mod_fast.kernels["inkling2_mtp_swa_reduce_with_block_f16"]
    self.k_msg_down_m     = self.mod_fast.kernels["inkling2_msg_down_m_f32"]
    self.k_msg_up_m       = self.mod_fast.kernels["inkling2_msg_up_gate_m_f32"]
    self.k_rt_p1_m        = self.mod_fast.kernels["inkling2_router_dots_p1_m"]
    self.k_fused_qkrv     = self.mod_fast.kernels["inkling2_fused_qkrv_norm_clip_ind"]
    self.k_pack_u_slice64 = self.mod_fast.kernels["inkling2_pack_unembed_slice64"]
    self.k_fin_1bit_sc    = self.mod_fast.kernels["inkling2_finalize_1bit_scale"]
    self.k_dh_screen      = self.mod_fast.kernels["inkling2_draft_head_1bit_screen"]
    self.k_dh_rerank      = self.mod_fast.kernels["inkling2_draft_head_i4_rerank_store"]
    self.k_cc_commit_ind  = self.mod_fast.kernels["inkling2_conv_tails_commit_ind"]
    self.k_fuse_head_ind  = self.mod_fast.kernels["inkling2_mtp_fuse_committed_head_ind_f32"]
    self.k_swa_st_dyn     = self.mod_fast.kernels["inkling2_swa_kv_store_dyn_f16"]
    self.k_kv_st_dyn = {
      (kb, vb): find_k(self.mod_fast, "inkling2_paged_kv_store_dyn", f"ILi{kb}ELi{vb}EE")
      for (kb, vb) in [(4, 4), (4, 3), (3, 2), (2, 2)]
    }

    # Target standard ops
    self.k_expand     = self.mod_ink.kernels["inkling_expand_embed_f32"]
    self.k_restart    = self.mod_ink.kernels["inkling_loop_restart_f32"]
    self.k_ar_mix     = self.mod_ink.kernels["inkling_attn_res_mix_f16"]
    self.k_ar_prep    = self.mod_ink.kernels["inkling_ar_prep_msg_f32"]
    self.k_role_rms   = self.mod_ink.kernels["inkling_role_rmsnorm_f16"]
    self.k_final_norm = self.mod_ink.kernels["inkling_final_collapse_norm_f16"]
    self.k_fnorm_mul  = self.mod_ink.kernels["inkling_final_collapse_norm_multi_f16"]
    self.k_dyn_taps   = self.mod_ink.kernels["inkling_dyn_taps_f32"]
    self.k_cconv_f16  = self.mod_ink.kernels["inkling_causal_conv_f16"]
    self.k_cconv_app  = self.mod_ink.kernels["inkling_causal_conv_apply_f32"]
    self.k_cc_hist16  = self.mod_ink.kernels["inkling_causal_conv_hist_f16"]
    self.k_cc_hist32  = self.mod_ink.kernels["inkling_causal_conv_apply_hist_f32"]
    self.k_sink_proj  = self.mod_ink.kernels["inkling_sink_proj_f32"]
    self.k_rel_eval   = self.mod_ink.kernels["inkling_rel_bias_eval_f16"]
    self.k_rt_p2      = self.mod_ink.kernels["inkling_router_top8_p2"]
    self.k_softcap_sw = self.mod_ink.kernels["inkling_softcap_swiglu_f16"]
    self.k_moe_sum    = self.mod_ink.kernels["inkling_moe_weighted_sum_f32"]
    self.k_glob_red   = self.mod_ink.kernels["inkling_paged_attn_reduce_h32_sink_gate_f16"]
    self.k_swa_red    = self.mod_ink.kernels["inkling_swa_attn_tc_reduce_sink_gate_f16"]
    self.k_cap_stack  = self.mod_ink.kernels["inkling_capture_tap_stack_f16"]
    self.k_cap_f16    = self.mod_ink.kernels["inkling_capture_tap_f16"]
    self.k_swa_st     = self.mod_ops.kernels["swa_kv_store_ind_f16"]
    self.k_argmax     = self.mod_ops.kernels["softcap_argmax_f32"]
    self.k_kv_st_ind = {
      (kb, vb): find_k(self.mod_kv, "paged_kv_store_h32_ind", f"ILi{kb}ELi{vb}EE")
      for (kb, vb) in [(4, 4), (4, 3), (3, 2), (2, 2)]
    }

    # MTP ops
    self.k_fuse_taps = self.mod_mtp.kernels["mtp_fuse_taps_rmsnorm_f16"]
    self.k_fuse_head = self.mod_mtp.kernels["mtp_fuse_committed_head_f32"]
    self.k_build_in  = self.mod_mtp.kernels["mtp_build_block_in_f32"]
    self.k_rms16     = self.mod_mtp.kernels["mtp_rmsnorm_f32_to_f16"]
    self.k_fnorm_t   = self.mod_mtp.kernels["mtp_final_norm_tail_f32"]
    self.k_add32     = self.mod_mtp.kernels["mtp_add_f32"]
    self.k_silu      = self.mod_mtp.kernels["mtp_silu_mul_f16"]
    self.k_qkr_ind   = self.mod_mtp.kernels["mtp_head_rmsnorm_rope_ind_f16"]
    self.k_glob_mrg  = self.mod_mtp.kernels["mtp_global_reduce_with_block_f16"]
    self.k_mk_terms  = self.mod_mtp.kernels["mtp_markov_block_terms_f32"]
    self.k_mk_z      = self.mod_mtp.kernels["mtp_markov_z_step_f32"]
    self.k_mk_y      = self.mod_mtp.kernels["mtp_markov_y_step_f16"]
    self.k_argmax_st = self.mod_mtp.kernels["mtp_argmax_store_i32"]

  def _make_dense_proj(self, bits: int, hk: bool, fp32: bool, va_tr: int, va_su: int, va_sv: int, K: int, N: int):
    """Build optimal Blackwell sm_120 SplitK config (exact 36-SM wave alignment!) + optional M=64 prefill config."""
    if N > 50000:
      tn, thr, ks = 128, 128, 1
    elif bits == 7 and not hk and K == 2304 and N == 3072:
      # Measured 403.7 GB/s (36 blocks = 1.00 exact wave on GB206!)
      tn, thr, ks = 256, 256, 3
    elif bits == 7 and not hk and K == 3072 and N == 2304:
      # Measured 405.1 GB/s (36 blocks = 1.00 exact wave!)
      tn, thr, ks = 256, 128, 4
    elif bits == 7 and not hk and K == 2304 and N == 1024:
      # Measured 280.7 GB/s (36 blocks = 1.00 exact wave!)
      tn, thr, ks = 256, 256, 9
    elif bits == 7 and not hk and K == 2304 and N == 384:
      # Measured 0.03 ms vs 0.17 ms (27 blocks!)
      tn, thr, ks = 128, 128, 9
    elif N % 256 == 0 and self._find_sk(bits, hk, fp32, 256, 256) is not None:
      tn, thr = 256, 256
      ks = min(K // 128, max(1, 36 // (N // 256)))
      while ks > 1 and (K // 128) % ks != 0:
        ks -= 1
    else:
      tn, thr = 128, 128
      ks = min(K // 128, max(1, 36 // (N // 128)))
      while ks > 1 and (K // 128) % ks != 0:
        ks -= 1

    ksk = self._find_sk(bits, hk, fp32, tn, thr)
    if ksk is None and tn == 256 and thr == 128:
      thr = 256
      ksk = self._find_sk(bits, hk, fp32, tn, thr)
    assert ksk is not None, f"Missing SplitK kernel {(bits, hk, fp32, tn, thr)}"
    sm_sk = exl3_smem_bytes(tn, bits, hk)
    km64 = self.k_m64.get((bits, fp32)) if (not hk and N % 128 == 0) else None
    sm_m64 = dense_m64_smem_bytes(bits, hk) if km64 is not None else 0
    return (va_tr, va_su, va_sv, K, N, bits, fp32, (ksk, N // tn, ks, sm_sk, thr), (km64, sm_m64))

  def _launch_dense(self, proj, d_A: int, d_C: int, M: int):
    va_tr, va_su, va_sv, K, N, bits, fp32, (ksk, nt, ks, sm_sk, thr), (km64, sm_m64) = proj
    if M >= 32 and km64 is not None:
      nt_m = (M + 63) // 64
      p_m64 = struct.pack("<QQQiiiIQQ", d_A, va_tr, d_C, M, K, N, 0, va_su, va_sv)
      self.ctx.launch(km64, ((N // 128) * nt_m, 1, 1), (256, 1, 1), sm_m64, p_m64)
    elif M <= 16:
      self.ctx.launch(
        ksk, (nt, 1, ks), (thr, 1, 1), sm_sk,
        struct.pack("<QQQiiiIQQQQ", d_A, va_tr, d_C, M, K, N, 0, self.d_locks, va_su, 0, va_sv),
      )
    else:
      # Fallback for M > 16 without M64 kernel: loop 16-row slices
      elem_c = 4 if fp32 else 2
      for off in range(0, M, 16):
        mb = min(16, M - off)
        self.ctx.launch(
          ksk, (nt, 1, ks), (thr, 1, 1), sm_sk,
          struct.pack(
            "<QQQiiiIQQQQ",
            d_A + off * K * 2, va_tr, d_C + off * N * elem_c, mb, K, N, 0, self.d_locks, va_su, 0, va_sv,
          ),
        )

  def _load_weights(self):
    total, layout = 0, {}
    def reserve(tag, nbytes):
      nonlocal total
      off = total; total += align256(nbytes); layout[tag] = (off, nbytes); return off

    reserve("embed_norm", self.H * 4)
    reserve("final_norm", self.H * 4)
    reserve("output_query", self.H * 4)
    for suf in (".trellis", ".suh", ".svh"):
      _, meta = self.st.info(f"model.llm.unembed{suf}")
      s, e = meta["data_offsets"]; reserve(f"unembed{suf}", e - s)

    self.layers = []
    for l in range(self.NL):
      is_swa = l in self.LOCAL_IDS
      in_loop = self.CORE_START <= l < self.CORE_END
      lk = f"model.llm.layers.{l}"
      ld = {"is_swa": is_swa, "in_loop": in_loop}
      if l > 0:
        _, m = self.st.info(f"model.llm.attn_res.attn_queries.{l-1}")
        reserve(f"L{l}.aq", m["data_offsets"][1] - m["data_offsets"][0])
      reserve(f"L{l}.mq", self.H * 4)
      reserve(f"L{l}.attn_nw", (1 if is_swa else 3) * self.H * 4)
      reserve(f"L{l}.mlp_nw", self.H * 4)
      if in_loop:
        reserve(f"L{l}.attn_msgq", 3 * self.H * 4)
        reserve(f"L{l}.mlp_msgq", self.H * 4)
        reserve(f"L{l}.attn_gdown", 3 * 64 * 2 * self.H * 2)
        reserve(f"L{l}.attn_gforget", 3 * self.H * 64 * 2)
        reserve(f"L{l}.attn_ggain", 3 * self.H * 64 * 2)
        reserve(f"L{l}.mlp_gdown", 64 * 2 * self.H * 2)
        reserve(f"L{l}.mlp_gforget", self.H * 64 * 2)
        reserve(f"L{l}.mlp_ggain", self.H * 64 * 2)

      for pn in ("wq_du", "wk_dv", "wv_dv", "gate_attn", "wr_du", "wo_ud"):
        for suf in (".trellis", ".suh", ".svh"):
          _, meta = self.st.info(f"{lk}.attn.{pn}{suf}")
          reserve(f"L{l}.{pn}{suf}", meta["data_offsets"][1] - meta["data_offsets"][0])

      reserve(f"L{l}.q_clip_sc", self.NQ * self.D * 4)
      reserve(f"L{l}.rel_clip_sc", self.NQ * self.D_REL * 4)
      reserve(f"L{l}.rel_bank", self.D_REL * self.REL_EXT * 2)
      reserve(f"L{l}.sink_w", self.NQ * self.H * 2)
      reserve(f"L{l}.k_sconv_w", self.NKV * self.D * 4 * 4)
      reserve(f"L{l}.v_sconv_w", self.NKV * self.D * 4 * 4)
      if not is_swa:
        reserve(f"L{l}.k_sconv_dp", 32 * self.H * 4)
        reserve(f"L{l}.v_sconv_dp", 32 * self.H * 4)
      reserve(f"L{l}.attn_sconv_w", self.H * 4 * 4)
      reserve(f"L{l}.mlp_sconv_w", self.H * 4 * 4)
      reserve(f"L{l}.router_w", self.NE * self.H * 2)
      reserve(f"L{l}.router_b", self.NE * 2)

      for mp in ("gate_proj", "up_proj", "down_proj"):
        _, mt = self.st.info(f"{lk}.mlp.experts.0.{mp}.trellis")
        _, msu = self.st.info(f"{lk}.mlp.experts.0.{mp}.suh")
        _, msv = self.st.info(f"{lk}.mlp.experts.0.{mp}.svh")
        t_sz = mt["data_offsets"][1] - mt["data_offsets"][0]
        su_sz = msu["data_offsets"][1] - msu["data_offsets"][0]
        sv_sz = msv["data_offsets"][1] - msv["data_offsets"][0]
        reserve(f"L{l}.moe.{mp}.trellis", self.NE * t_sz)
        reserve(f"L{l}.moe.{mp}.suh", self.NE * su_sz)
        reserve(f"L{l}.moe.{mp}.svh", self.NE * sv_sz)
      self.layers.append(ld)

    self.weight_bytes = total
    print(f"[Inkling2-V4] Uploading {total/1073741824:.3f} GiB target slab...", flush=True)
    self.d_weights = self.ctx.malloc(total)
    t_up = time.perf_counter()
    STAGE_MAX = 32 * 1024 * 1024
    stage, stage_base = bytearray(), 0

    def flush_stage():
      nonlocal stage, stage_base
      if stage:
        self.ctx.write_vram(self.d_weights + stage_base, bytes(stage))
        stage_base += len(stage); stage = bytearray()

    def emit(tag, raw: bytes):
      nonlocal stage, stage_base
      off, nbytes = layout[tag]
      assert len(raw) == nbytes and off == stage_base + len(stage)
      pad = align256(nbytes) - nbytes
      if len(stage) + nbytes + pad > STAGE_MAX and stage:
        flush_stage()
      if nbytes + pad > STAGE_MAX:
        flush_stage()
        for pos in range(0, nbytes, STAGE_MAX):
          self.ctx.write_vram(self.d_weights + off + pos, raw[pos:pos + STAGE_MAX])
        if pad:
          self.ctx.write_vram(self.d_weights + off + nbytes, bytes(pad))
        stage_base = off + nbytes + pad
      else:
        stage.extend(raw)
        if pad:
          stage.extend(bytes(pad))
      return self.d_weights + off

    def emit_exl3(tag_pref, key_pref, fp32):
      tr_b, _, tr_sh = self.st.read_bytes(key_pref + ".trellis")
      su_b, _, _     = self.st.read_bytes(key_pref + ".suh")
      sv_b, _, _     = self.st.read_bytes(key_pref + ".svh")
      K, N, w16 = tr_sh[0] * 16, tr_sh[1] * 16, tr_sh[2]
      bits, hk = w16 // 16, (w16 % 16) == 8
      va_tr = emit(tag_pref + ".trellis", tr_b)
      va_su = emit(tag_pref + ".suh", su_b)
      va_sv = emit(tag_pref + ".svh", sv_b)
      return self._make_dense_proj(bits, hk, fp32, va_tr, va_su, va_sv, K, N)

    self.d_embed_norm = emit("embed_norm", bf16_to_f32(self.st.read_bytes("model.llm.embed_norm.weight")[0]).tobytes())
    self.d_final_norm = emit("final_norm", bf16_to_f32(self.st.read_bytes("model.llm.norm.weight")[0]).tobytes())
    self.d_out_query  = emit("output_query", self.st.read_bytes("model.llm.attn_res.output_query")[0])
    self.unembed      = emit_exl3("unembed", "model.llm.unembed", True)
    self.N_VOCAB_PAD  = self.unembed[4]  # 201088

    cp_q   = np.frombuffer(self.st.read_bytes("model.llm.middle_cycle_cross_pass_queries")[0], dtype=np.float32).reshape(24, self.H)
    cp_kvq = np.frombuffer(self.st.read_bytes("model.llm.middle_cycle_cross_pass_kv_queries")[0], dtype=np.float32).reshape(24, self.H)
    s_stat, s_dyn = 5.0 ** -0.5, 9.0 ** -0.5

    for l in range(self.NL):
      ld = self.layers[l]
      is_swa, in_loop = ld["is_swa"], ld["in_loop"]
      lk = f"model.llm.layers.{l}"
      ld["aq"] = emit(f"L{l}.aq", self.st.read_bytes(f"model.llm.attn_res.attn_queries.{l-1}")[0]) if l > 0 else 0
      ld["mq"] = emit(f"L{l}.mq", self.st.read_bytes(f"model.llm.attn_res.mlp_queries.{l}")[0])
      if is_swa:
        ld["attn_nw"] = emit(f"L{l}.attn_nw", bf16_to_f32(self.st.read_bytes(f"{lk}.attn_norm.weight")[0]).tobytes())
      else:
        nw3 = np.concatenate([bf16_to_f32(self.st.read_bytes(f"{lk}.{r}_input_norm.weight")[0]) for r in ("q", "k", "v")])
        ld["attn_nw"] = emit(f"L{l}.attn_nw", nw3.tobytes())
      ld["mlp_nw"] = emit(f"L{l}.mlp_nw", bf16_to_f32(self.st.read_bytes(f"{lk}.mlp_norm.weight")[0]).tobytes())

      if in_loop:
        j = l - self.CORE_START
        amq = np.stack([cp_q[2 * j], cp_kvq[2 * j], cp_kvq[2 * j + 1]], axis=0)
        ld["attn_msgq"]    = emit(f"L{l}.attn_msgq", amq.tobytes())
        ld["mlp_msgq"]     = emit(f"L{l}.mlp_msgq", cp_q[2 * j + 1].tobytes())
        ld["attn_gdown"]   = emit(f"L{l}.attn_gdown",   b"".join(self.st.read_bytes(f"{lk}.controllers.{c}.down_weight")[0] for c in ("attn", "k", "v")))
        ld["attn_gforget"] = emit(f"L{l}.attn_gforget", b"".join(self.st.read_bytes(f"{lk}.controllers.{c}.forget_weight")[0] for c in ("attn", "k", "v")))
        ld["attn_ggain"]   = emit(f"L{l}.attn_ggain",   b"".join(self.st.read_bytes(f"{lk}.controllers.{c}.gain_weight")[0] for c in ("attn", "k", "v")))
        ld["mlp_gdown"]    = emit(f"L{l}.mlp_gdown",    self.st.read_bytes(f"{lk}.controllers.mlp.down_weight")[0])
        ld["mlp_gforget"]  = emit(f"L{l}.mlp_gforget",  self.st.read_bytes(f"{lk}.controllers.mlp.forget_weight")[0])
        ld["mlp_ggain"]    = emit(f"L{l}.mlp_ggain",    self.st.read_bytes(f"{lk}.controllers.mlp.gain_weight")[0])

      for pn, fp32 in (("wq_du", False), ("wk_dv", False), ("wv_dv", False), ("gate_attn", False), ("wr_du", False), ("wo_ud", True)):
        ld[pn] = emit_exl3(f"L{l}.{pn}", f"{lk}.attn.{pn}", fp32)

      ld["q_clip_sc"]   = emit(f"L{l}.q_clip_sc",   f16_to_f32(self.st.read_bytes(f"{lk}.attn.q_l2_clip.scale")[0]).tobytes())
      ld["rel_clip_sc"] = emit(f"L{l}.rel_clip_sc", f16_to_f32(self.st.read_bytes(f"{lk}.attn.rel_l2_clip.scale")[0]).tobytes())
      ld["rel_bank"]    = emit(f"L{l}.rel_bank",    self.st.read_bytes(f"{lk}.attn.rel_logits_proj.proj")[0])
      ld["sink_w"]      = emit(f"L{l}.sink_w",      self.st.read_bytes(f"{lk}.attn.attn_sink_proj.weight")[0])

      if is_swa:
        kw = f16_to_f32(self.st.read_bytes(f"{lk}.attn.k_sconv.weight")[0]).reshape(1024, 4) * s_stat; kw[:, 3] += s_stat
        vw = f16_to_f32(self.st.read_bytes(f"{lk}.attn.v_sconv.weight")[0]).reshape(1024, 4) * s_stat; vw[:, 3] += s_stat
        ld["k_sconv_w"] = emit(f"L{l}.k_sconv_w", kw.astype(np.float32).tobytes())
        ld["v_sconv_w"] = emit(f"L{l}.v_sconv_w", vw.astype(np.float32).tobytes())
      else:
        kw = f16_to_f32(self.st.read_bytes(f"{lk}.attn.k_sconv.static_w")[0]).reshape(4, 1024)[::-1].T.copy() * s_dyn; kw[:, 3] += s_dyn
        vw = f16_to_f32(self.st.read_bytes(f"{lk}.attn.v_sconv.static_w")[0]).reshape(4, 1024)[::-1].T.copy() * s_dyn; vw[:, 3] += s_dyn
        kdp = f16_to_f32(self.st.read_bytes(f"{lk}.attn.k_sconv.weight_proj")[0]) * s_dyn
        vdp = f16_to_f32(self.st.read_bytes(f"{lk}.attn.v_sconv.weight_proj")[0]) * s_dyn
        ld["k_sconv_w"]  = emit(f"L{l}.k_sconv_w",  kw.astype(np.float32).tobytes())
        ld["v_sconv_w"]  = emit(f"L{l}.v_sconv_w",  vw.astype(np.float32).tobytes())
        ld["k_sconv_dp"] = emit(f"L{l}.k_sconv_dp", kdp.astype(np.float32).tobytes())
        ld["v_sconv_dp"] = emit(f"L{l}.v_sconv_dp", vdp.astype(np.float32).tobytes())

      aw = f16_to_f32(self.st.read_bytes(f"{lk}.attn_sconv.weight")[0]).reshape(self.H, 4) * s_stat; aw[:, 3] += s_stat
      mw = f16_to_f32(self.st.read_bytes(f"{lk}.mlp_sconv.weight")[0]).reshape(self.H, 4) * s_stat;  mw[:, 3] += s_stat
      ld["attn_sconv_w"] = emit(f"L{l}.attn_sconv_w", aw.astype(np.float32).tobytes())
      ld["mlp_sconv_w"]  = emit(f"L{l}.mlp_sconv_w",  mw.astype(np.float32).tobytes())

      ld["router_w"] = emit(f"L{l}.router_w", self.st.read_bytes(f"{lk}.mlp.gate.weight")[0])
      ld["router_b"] = emit(f"L{l}.router_b", self.st.read_bytes(f"{lk}.mlp.gate.bias")[0])

      for mp in ("gate_proj", "up_proj", "down_proj"):
        tr_buf = bytearray()
        for e in range(self.NE):
          tr_buf.extend(self.st.read_bytes(f"{lk}.mlp.experts.{e}.{mp}.trellis")[0])
        va_tr = emit(f"L{l}.moe.{mp}.trellis", bytes(tr_buf))
        su_buf = bytearray()
        for e in range(self.NE):
          su_buf.extend(self.st.read_bytes(f"{lk}.mlp.experts.{e}.{mp}.suh")[0])
        va_su = emit(f"L{l}.moe.{mp}.suh", bytes(su_buf))
        sv_buf = bytearray()
        for e in range(self.NE):
          sv_buf.extend(self.st.read_bytes(f"{lk}.mlp.experts.{e}.{mp}.svh")[0])
        va_sv = emit(f"L{l}.moe.{mp}.svh", bytes(sv_buf))
        _, mt = self.st.info(f"{lk}.mlp.experts.0.{mp}.trellis")
        sh = mt["shape"]
        K, N = sh[0] * 16, sh[1] * 16
        stride_u16 = sh[0] * sh[1] * sh[2]
        ld[f"moe_{mp}"] = (va_tr, va_su, va_sv, K, N, stride_u16)

    flush_stage()
    dt = time.perf_counter() - t_up
    print(f"  target uploaded: {total/1048576:.1f} MiB in {dt:.1f}s ({total/1048576/dt:.1f} MiB/s)", flush=True)

  def _load_mtp_weights(self):
    parts = []
    def put(raw: bytes):
      off = sum(len(x) for x in parts)
      pad = align256(len(raw)) - len(raw)
      parts.append(raw + bytes(pad))
      return off

    fw = bf16_to_f32(self.st.read_bytes("fuse_weight")[0]).reshape(4, 4)
    fw_e = np.exp(fw - fw.max(axis=-1, keepdims=True))
    alpha = (fw_e / fw_e.sum(axis=-1, keepdims=True)).astype(np.float32)
    off_alpha = put(alpha.tobytes())
    off_mask  = put(bf16_to_f32(self.st.read_bytes("mask_embed")[0]).tobytes())
    off_norm  = put(bf16_to_f32(self.st.read_bytes("norm.weight")[0]).tobytes())

    lay_specs = []
    for l in range(self.mNL):
      lk = f"layers.{l}"
      sp = {"local": l in self.mLOCAL}
      for nk, sk in [
        ("df_n", f"{lk}.dflare_norm.weight"), ("in_n", f"{lk}.input_layernorm.weight"),
        ("pa_n", f"{lk}.post_attention_layernorm.weight"), ("q_n", f"{lk}.self_attn.q_norm.weight"),
        ("k_n", f"{lk}.self_attn.k_norm.weight"), ("kc_n", f"{lk}.self_attn.k_norm_ctx.weight"),
      ]:
        sp[nk] = put(bf16_to_f32(self.st.read_bytes(sk)[0]).tobytes())
      sp["projs"] = {}
      for pn, fp32 in [
        ("self_attn.q_proj", False), ("self_attn.k_proj", False), ("self_attn.v_proj", False),
        ("self_attn.k_proj_ctx", False), ("self_attn.v_proj_ctx", False), ("self_attn.o_proj", True),
        ("mlp.gate_proj", False), ("mlp.up_proj", False), ("mlp.down_proj", True),
      ]:
        tr_b, _, tr_sh = self.st.read_bytes(f"{lk}.{pn}.trellis")
        su_b, _, _     = self.st.read_bytes(f"{lk}.{pn}.suh")
        sv_b, _, _     = self.st.read_bytes(f"{lk}.{pn}.svh")
        K, N, w16 = tr_sh[0] * 16, tr_sh[1] * 16, tr_sh[2]
        bits, hk = w16 // 16, (w16 % 16) == 8
        sp["projs"][pn] = (bits, hk, fp32, put(tr_b), put(su_b), put(sv_b), K, N)
      lay_specs.append(sp)

    off_mk_dfn    = put(bf16_to_f32(self.st.read_bytes("markov_head.dflare_norm.weight")[0]).tobytes())
    off_mk_w1     = put(self.st.read_bytes("markov_head.markov_w1.weight")[0])
    rnn_b, _, rnn_sh = self.st.read_bytes("markov_head.rnn_proj.weight")
    rnn_f32 = f16_to_f32(rnn_b).reshape(rnn_sh)
    off_mk_wstep  = put(np.ascontiguousarray(rnn_f32[:, :2 * self.mRANK], dtype=np.float32).tobytes())
    off_mk_wblock = put(np.ascontiguousarray(rnn_f32[:, 2 * self.mRANK:], dtype=np.float32).tobytes())
    off_mk_brnn   = put(f16_to_f32(self.st.read_bytes("markov_head.rnn_proj.bias")[0]).tobytes())
    off_mk_wout   = put(f16_to_f32(self.st.read_bytes("markov_head.hidden_out.weight")[0]).tobytes())
    off_mk_bout   = put(f16_to_f32(self.st.read_bytes("markov_head.hidden_out.bias")[0]).tobytes())

    blob = b"".join(parts)
    self.mtp_weight_bytes = len(blob)
    self.d_mtp_slab = self.ctx.malloc(len(blob))
    for pos in range(0, len(blob), 32 * 1024 * 1024):
      self.ctx.write_vram(self.d_mtp_slab + pos, blob[pos:pos + 32 * 1024 * 1024])
    B = self.d_mtp_slab
    self.d_alpha     = [B + off_alpha + i * 16 for i in range(4)]
    self.d_mask      = B + off_mask
    self.d_mtp_norm  = B + off_norm
    self.d_mk_dfn    = B + off_mk_dfn
    self.d_mk_w1     = B + off_mk_w1
    self.d_mk_wstep  = B + off_mk_wstep
    self.d_mk_wblock = B + off_mk_wblock
    self.d_mk_brnn   = B + off_mk_brnn
    self.d_mk_wout   = B + off_mk_wout
    self.d_mk_bout   = B + off_mk_bout
    self.mtp_layers = []
    for sp in lay_specs:
      ld = {"local": sp["local"]}
      for nk in ("df_n", "in_n", "pa_n", "q_n", "k_n", "kc_n"):
        ld[nk] = B + sp[nk]
      ld["projs"] = {
        pn: self._make_dense_proj(bits, hk, fp32, B + otr, B + osu, B + osv, K, N)
        for pn, (bits, hk, fp32, otr, osu, osv, K, N) in sp["projs"].items()
      }
      self.mtp_layers.append(ld)

  def _alloc_scratch(self):
    self.MAX_M = 128
    self.MAX_SPLITS = 36
    # SplitK locks + partials (24 MiB covers all dense + MoE splitK reductions)
    self.d_locks = self.ctx.malloc(24 * 1024 * 1024)
    self.ctx.write_vram(self.d_locks, b"\x00" * (2 * 1024 * 1024))

    # Target activation scratch (sized for M=128 batched prefill!)
    M = self.MAX_M
    self.d_emb      = self.ctx.malloc(M * self.H * 4)
    self.d_stack    = self.ctx.malloc(M * self.SLOTS * self.H * 4)
    self.d_roles    = self.ctx.malloc(3 * M * self.H * 2)
    self.d_mg_yr    = self.ctx.malloc(3 * M * self.H * 4)
    self.d_mg_msg   = self.ctx.malloc(3 * M * self.H * 4)
    self.d_mg_cat   = self.ctx.malloc(3 * M * 2 * self.H * 2)
    self.d_mg_d     = self.ctx.malloc(3 * M * 64 * 4)
    self.d_q        = self.ctx.malloc(M * self.NQ * self.D * 2)
    self.d_k_raw    = self.ctx.malloc(M * self.NKV * self.D * 2)
    self.d_v_raw    = self.ctx.malloc(M * self.NKV * self.D * 2)
    self.d_k        = self.ctx.malloc(M * self.NKV * self.D * 2)
    self.d_v        = self.ctx.malloc(M * self.NKV * self.D * 2)
    self.d_g        = self.ctx.malloc(M * self.NQ * self.D * 2)
    self.d_r        = self.ctx.malloc(M * self.NQ * self.D_REL * 2)
    self.d_reltb    = self.ctx.malloc(M * self.NQ * self.REL_EXT * 2)
    self.d_sinks    = self.ctx.malloc(M * self.NQ * 4)
    self.d_dtaps    = self.ctx.malloc(M * 32 * 4)
    self.d_aout     = self.ctx.malloc(M * self.NQ * self.D * 2)
    self.d_sub32    = self.ctx.malloc(M * self.H * 4)
    self.d_rt_sig   = self.ctx.malloc(M * 128 * 4)
    self.d_rt_key   = self.ctx.malloc(M * 128 * 4)
    self.d_topk_ids = self.ctx.malloc(M * self.TOPK * 4)
    self.d_topk_w   = self.ctx.malloc(M * self.TOPK * 4)
    self.d_grp_meta = self.ctx.malloc((1 + 3 * 384 + 1024) * 4)
    self.d_mgate    = self.ctx.malloc(M * self.TOPK * self.I * 2)
    self.d_mup      = self.ctx.malloc(M * self.TOPK * self.I * 2)
    self.d_mout     = self.ctx.malloc(M * self.TOPK * self.H * 4)
    self.d_fnorm_m  = self.ctx.malloc(M * self.H * 2)
    self.d_logits_m = self.ctx.malloc(8 * self.N_VOCAB_PAD * 4)
    self.d_taps     = self.ctx.malloc(M * 4 * self.H * 2)
    # part_o / part_ml: max(M=8 * sp=36, M=128 * sp=2) * 24
    max_po_slots = max(8 * self.MAX_SPLITS, M * 2) * self.NQ
    self.d_part_o   = self.ctx.malloc(max_po_slots * self.D * 4)
    self.d_part_ml  = self.ctx.malloc(max_po_slots * 2 * 4)

    # Mapped IO (host <-> GPU zero-copy for states & token IDs!)
    # Offsets:
    #   +0  : d_state_tgt    [pos0, total_seqlen, ov_full, n_acc]
    #   +16 : d_state_commit [old_pos0, new_ctx_len, 0, n_acc]
    #   +32 : d_state_draft  [new_ctx_len, new_ctx_len, 1, 0]
    #   +64 : d_out_id[8]
    #   +128: d_out_val[8]
    #   +192: d_draft_ids[8]
    #   +256: d_draft_probs[8] (calibrated top-1 softmax prob per draft step for adaptive verify_K!)
    self.d_io_va, self.d_io_off = self.ctx.mapped_alloc(4096)
    self.d_state_tgt    = self.d_io_va + 0
    self.d_state_commit = self.d_io_va + 16
    self.d_state_draft  = self.d_io_va + 32
    self.d_out_id       = self.d_io_va + 64
    self.d_out_val      = self.d_io_va + 128
    self.d_draft_ids    = self.d_io_va + 192
    self.d_draft_probs  = self.d_io_va + 256

    # Contiguous CausalConv tails + rollback history (48 eff layers x 4 convs)
    n_eff = len(self.schedule)
    self.c16, self.c32 = self.NKV * self.D, self.H
    self.n_f16, self.n_f32 = 2 * n_eff, 2 * n_eff
    self.tails_f16_bytes = self.n_f16 * 3 * self.c16 * 2
    self.tails_f32_bytes = self.n_f32 * 3 * self.c32 * 4
    self.d_tails_f16 = self.ctx.malloc(self.tails_f16_bytes)
    self.d_hist_f16  = self.ctx.malloc(self.n_f16 * 11 * self.c16 * 2)
    self.d_tails_f32 = self.ctx.malloc(self.tails_f32_bytes)
    self.d_hist_f32  = self.ctx.malloc(self.n_f32 * 11 * self.c32 * 4)
    self.tail_ptrs, self.hist_ptrs = [], []
    for i in range(n_eff):
      self.tail_ptrs.append((
        self.d_tails_f16 + (2 * i)     * 3 * self.c16 * 2,
        self.d_tails_f16 + (2 * i + 1) * 3 * self.c16 * 2,
        self.d_tails_f32 + (2 * i)     * 3 * self.c32 * 4,
        self.d_tails_f32 + (2 * i + 1) * 3 * self.c32 * 4,
      ))
      self.hist_ptrs.append((
        self.d_hist_f16 + (2 * i)     * 11 * self.c16 * 2,
        self.d_hist_f16 + (2 * i + 1) * 11 * self.c16 * 2,
        self.d_hist_f32 + (2 * i)     * 11 * self.c32 * 4,
        self.d_hist_f32 + (2 * i + 1) * 11 * self.c32 * 4,
      ))

    # 40 Target SWA FP16 ring buffers (160 MiB) + 2 MTP SWA FP16 ring buffers (8 MiB)
    swa_layer_bytes = self.SWA_WIN * self.NKV * self.D * 2
    self.swa_total_bytes = self.NUM_SWA_EFF * 2 * swa_layer_bytes
    self.d_swa_slab = self.ctx.malloc(self.swa_total_bytes)
    self.d_swa_k = [self.d_swa_slab + (2 * i) * swa_layer_bytes for i in range(self.NUM_SWA_EFF)]
    self.d_swa_v = [self.d_swa_slab + (2 * i + 1) * swa_layer_bytes for i in range(self.NUM_SWA_EFF)]

    mswa_b = self.mSWA * self.mNKV * self.mD * 2
    self.mtp_swa_bytes = 4 * mswa_b
    self.d_mswa_slab = self.ctx.malloc(self.mtp_swa_bytes)
    self.d_mswa_k = {0: self.d_mswa_slab, 2: self.d_mswa_slab + 2 * mswa_b}
    self.d_mswa_v = {0: self.d_mswa_slab + mswa_b, 2: self.d_mswa_slab + 3 * mswa_b}

    # MTP activations (d_mx16/mk/mv sized for M=128 prefill!)
    self.d_anchor_emb = self.ctx.malloc(self.mH * 4)
    self.d_mres    = self.ctx.malloc(self.mBLK * self.mH * 4)
    self.d_mx16    = self.ctx.malloc(M * self.mH * 2)
    self.d_mq      = self.ctx.malloc(self.mBLK * self.mNQ * self.mD * 2)
    self.d_mk      = self.ctx.malloc(M * self.mNKV * self.mD * 2)
    self.d_mv      = self.ctx.malloc(M * self.mNKV * self.mD * 2)
    self.d_mao     = self.ctx.malloc(self.mBLK * self.mNQ * self.mD * 2)
    self.d_msub32  = self.ctx.malloc(self.mBLK * self.mH * 4)
    self.d_mmg     = self.ctx.malloc(self.mBLK * self.mI * 2)
    self.d_mmu     = self.ctx.malloc(self.mBLK * self.mI * 2)
    self.d_mhid    = self.ctx.malloc((self.mBLK - 1) * self.mH * 4)
    self.d_mcomm   = self.ctx.malloc(self.mH * 4)
    self.d_mterms  = self.ctx.malloc((self.mBLK - 1) * 3 * self.mRANK * 4)
    self.d_mstate  = self.ctx.malloc(self.mRANK * 4)
    self.d_mz      = self.ctx.malloc(3 * self.mRANK * 4)
    self.d_my16    = self.ctx.malloc(self.mH * 2)
    self.d_dh_cand = self.ctx.malloc(1024 * 4)
    self.draft_head_bytes = 0
    self.reset_state()

  def _build_fast_draft_head(self):
    """Build 1-bit POPC full-200K screener (57.6 MiB) + INT4 group-32 re-rank (259 MiB) on GPU (~230 ms)."""
    u_tr, u_su, u_sv, uK, uN, *_ = self.unembed
    V = self.V
    self.d_dh_w1   = self.ctx.malloc(V * 72 * 4)
    self.d_dh_w1sc = self.ctx.malloc(V * 2)
    self.d_dh_w4   = self.ctx.malloc(V * 288 * 4)
    self.d_dh_sc4  = self.ctx.malloc(V * 72 * 2)
    self.draft_head_bytes = V * (72 * 4 + 2 + 288 * 4 + 72 * 2)

    d_wl1   = self.ctx.malloc(V * 4)
    d_eye64 = self.ctx.malloc(64 * uK * 2)
    d_tmp64 = self.ctx.malloc(64 * uN * 4)
    k_m64_5b = self.k_m64[(5, True)]
    sm_m64 = dense_m64_smem_bytes(5, False)

    t0 = time.perf_counter()
    for k0 in range(0, uK, 64):
      eye = np.zeros((64, uK), dtype=np.float16)
      for i in range(64):
        eye[i, k0 + i] = np.float16(1.0)
      self.ctx.write_vram(d_eye64, eye.tobytes())
      self.ctx.launch(k_m64_5b, (uN // 128, 1, 1), (256, 1, 1), sm_m64,
                      struct.pack("<QQQiiiIQQ", d_eye64, u_tr, d_tmp64, 64, uK, uN, 0, u_su, u_sv))
      self.ctx.launch(self.k_pack_u_slice64, ((V + 127) // 128, 1, 1), (128, 1, 1), 0,
                      struct.pack("<QQQQQiii", d_tmp64, self.d_dh_w1, d_wl1, self.d_dh_w4, self.d_dh_sc4, k0, V, uN))
      self.ctx.flush(); self.ctx.synchronize()
    self.ctx.launch(self.k_fin_1bit_sc, ((V + 255) // 256, 1, 1), (256, 1, 1), 0,
                    struct.pack("<QQif", d_wl1, self.d_dh_w1sc, V, 1.0 / uK))
    self.ctx.flush(); self.ctx.synchronize()
    self.ctx.free(d_tmp64); self.ctx.free(d_eye64); self.ctx.free(d_wl1)
    print(f"  built 1-bit POPC + INT4 draft head ({self.draft_head_bytes/1048576:.1f} MiB) in {(time.perf_counter()-t0)*1000:.0f} ms", flush=True)

  def _free_graphs(self):
    for va in self.graphs.values():
      self.ctx.free(va)
    self.graphs.clear()

  def reset_state(self):
    self.ctx.write_vram(self.d_tails_f16, bytes(self.tails_f16_bytes))
    self.ctx.write_vram(self.d_tails_f32, bytes(self.tails_f32_bytes))
    self.pos = 0
    self.mtp_ctx_len = 0

  def configure_kv(
    self,
    kv_mode: str = "q4",
    max_seq: int = 262144,
    n_sinks: int = 8,
    n_recent: int = 0,
    comp_a: float = 0.65,
    mtp_kv_bits: tuple[int, int] = (3, 2),
    mtp_comp_a: float = 0.65,
    mtp_n_recent: int = 64,
  ):
    self._free_graphs()
    lbits_map = {
      "q4": [(4, 4)] * 8,
      "k4v3": [(4, 3)] * 8,
      "k3v2": [(3, 2)] * 8,
      "k2v2": [(2, 2)] * 8,
      "hybrid": self.HYBRID_PASS,
    }
    layer_bits = lbits_map[kv_mode.lower()]
    self.kv_mode = kv_mode.lower()
    self.max_ctx = int(max_seq)
    self.comp_a = float(comp_a)
    self.n_recent = int(n_recent)

    num_pages = (max_seq + 31) // 32
    rec_ring = max(64, n_recent) if n_recent > 0 else 0
    k_p, v_p, k_s, v_s, k_r, v_r, kb_l, vb_l, ca_l, ns_l, nr_l, rr_l = ([] for _ in range(12))
    b = self.kv_arena
    for kb, vb in layer_bits:
      kp_b = align256(num_pages * self.NKV * pg_bytes(kb))
      vp_b = align256(num_pages * self.NKV * pg_bytes(vb))
      ks_b = align256(n_sinks * self.NKV * self.D * 2) if n_sinks > 0 else 0
      kr_b = align256(rec_ring * self.NKV * self.D * 2) if rec_ring > 0 else 0
      k_p.append(b); b += kp_b
      v_p.append(b); b += vp_b
      if n_sinks > 0:
        k_s.append(b); b += ks_b; v_s.append(b); b += ks_b
      else:
        k_s.append(0); v_s.append(0)
      if rec_ring > 0:
        k_r.append(b); b += kr_b; v_r.append(b); b += kr_b
      else:
        k_r.append(0); v_r.append(0)
      kb_l.append(kb); vb_l.append(vb); ca_l.append(comp_a)
      ns_l.append(n_sinks); nr_l.append(n_recent); rr_l.append(rec_ring)
    total = b - self.kv_arena
    assert total <= self.kv_arena_bytes, f"Target KV {total/1073741824:.3f} GiB > arena {self.kv_arena_bytes/1073741824:.3f} GiB"
    self.kv_alloc = {
      "layer_bits": layer_bits, "max_seq": max_seq, "total_bytes": total,
      "kp": k_p, "vp": v_p, "ks": k_s, "vs": v_s, "kr": k_r, "vr": v_r,
      "kb_l": kb_l, "vb_l": vb_l, "ca_l": ca_l, "ns_l": ns_l, "nr_l": nr_l, "rr_l": rr_l,
    }

    # MTP L1 262K Global KV (n_recent=64 FP16 ring boosts short-ctx draft acceptance with zero effect on target bit-exactness!)
    mkb, mvb = mtp_kv_bits
    mrr = max(64, int(mtp_n_recent)) if mtp_n_recent > 0 else 0
    mkp_b = align256(num_pages * self.mNKV * pg_bytes(mkb))
    mvp_b = align256(num_pages * self.mNKV * pg_bytes(mvb))
    mks_b = align256(8 * self.mNKV * self.mD * 2)
    mkr_b = align256(mrr * self.mNKV * self.mD * 2) if mrr > 0 else 0
    mb = self.mtp_gkv_arena
    mkp = mb; mb += mkp_b
    mvp = mb; mb += mvp_b
    mks = mb; mb += mks_b
    mvs = mb; mb += mks_b
    if mrr > 0:
      mkr = mb; mb += mkr_b
      mvr = mb; mb += mkr_b
    else:
      mkr = mvr = 0
    mtot = mb - self.mtp_gkv_arena
    assert mtot <= self.mtp_gkv_arena_bytes, f"MTP KV {mtot/1073741824:.3f} GiB > arena"
    self.mtp_gkv = {
      "kb": mkb, "vb": mvb, "ns": 8, "nr": int(mtp_n_recent), "rr": mrr, "ca": float(mtp_comp_a),
      "kp": mkp, "vp": mvp, "ks": mks, "vs": mvs, "kr": mkr, "vr": mvr, "total_bytes": mtot,
    }

  def _record_target_body(
    self,
    M: int,
    compute_mode: str,
    capture_taps: bool,
    hist_conv: bool,
    glob_splits: int,
    swa_splits: int,
  ):
    kv = self.kv_alloc
    use_m_par = (M <= 128)
    m_blks_8 = (M + 7) // 8
    m_blks_5 = (M + 4) // 5

    self.ctx.launch(self.k_expand, (M, 1, 1), (256, 1, 1), 0,
                    struct.pack("<QQQiif", self.d_emb, self.d_embed_norm, self.d_stack, self.H, self.SLOTS, self.RMS_EPS))

    for (l, p_idx, eff_i, is_swa, slot_i) in self.schedule:
      ld = self.layers[l]
      later_pass = 1 if (ld["in_loop"] and p_idx > 0) else 0
      t_kc, t_vc, t_ac, t_mc = self.tail_ptrs[eff_i]
      h_kc, h_vc, h_ac, h_mc = self.hist_ptrs[eff_i]
      if l == self.CORE_START and later_pass:
        self.ctx.launch(self.k_restart, (M, 1, 1), (256, 1, 1), 0, struct.pack("<Qii", self.d_stack, self.H, self.SLOTS))

      attn_nb = (l + self.BS - 1) // self.BS
      n_q0 = 1 if is_swa else 3
      n_w = 1 if is_swa else 3
      n_roles = 3 if (not is_swa or later_pass) else 1

      if later_pass and use_m_par:
        self.ctx.launch(self.k_ar_prep, (M, n_roles, 1), (256, 1, 1), 0,
                        struct.pack("<QQQQQQiiiiif", self.d_stack, ld["aq"], ld["attn_msgq"],
                                    self.d_mg_yr, self.d_mg_msg, self.d_mg_cat,
                                    M, self.SLOTS, self.H, attn_nb, n_q0, self.RMS_EPS))
        self.ctx.launch(self.k_msg_down_m, (64, n_roles, m_blks_8), (128, 1, 1), 0,
                        struct.pack("<QQQii", self.d_mg_cat, ld["attn_gdown"], self.d_mg_d, M, self.H))
        self.ctx.launch(self.k_msg_up_m, (72, n_roles, m_blks_8), (128, 1, 1), 0,
                        struct.pack("<QQQQQii", self.d_mg_yr, self.d_mg_msg, self.d_mg_d,
                                    ld["attn_gforget"], ld["attn_ggain"], M, self.H))
        self.ctx.launch(self.k_role_rms, (M, n_roles, 1), (256, 1, 1), 0,
                        struct.pack("<QQQiiif", self.d_mg_yr, ld["attn_nw"], self.d_roles, M, self.H, n_w, self.RMS_EPS))
      else:
        self.ctx.launch(self.k_ar_mix, (M, n_roles, 1), (256, 1, 1), 0,
                        struct.pack("<QQQQQQQQiiiiiiif", self.d_stack, ld["aq"], ld["attn_msgq"] if later_pass else 0,
                                    ld["attn_nw"], ld["attn_gdown"] if later_pass else 0,
                                    ld["attn_gforget"] if later_pass else 0, ld["attn_ggain"] if later_pass else 0,
                                    self.d_roles, M, self.SLOTS, self.H, attn_nb, n_q0, n_w, later_pass, self.RMS_EPS))

      x_q = self.d_roles
      x_k = self.d_roles + (M * self.H * 2 if n_roles == 3 else 0)
      x_v = self.d_roles + (2 * M * self.H * 2 if n_roles == 3 else 0)
      self._launch_dense(ld["wq_du"],     x_q, self.d_q, M)
      self._launch_dense(ld["wk_dv"],     x_k, self.d_k_raw, M)
      self._launch_dense(ld["wv_dv"],     x_v, self.d_v_raw, M)
      self._launch_dense(ld["gate_attn"], x_q, self.d_g, M)
      self._launch_dense(ld["wr_du"],     x_q, self.d_r, M)

      if is_swa:
        if hist_conv:
          self.ctx.launch(self.k_cc_hist16, (4, 1, 1), (256, 1, 1), 0,
                          struct.pack("<QQQQQQiii", self.d_k_raw, t_kc, h_kc, ld["k_sconv_w"], 0, self.d_k, M, 1024, 128))
          self.ctx.launch(self.k_cc_hist16, (4, 1, 1), (256, 1, 1), 0,
                          struct.pack("<QQQQQQiii", self.d_v_raw, t_vc, h_vc, ld["v_sconv_w"], 0, self.d_v, M, 1024, 128))
        else:
          self.ctx.launch(self.k_cconv_f16, (4, 1, 1), (256, 1, 1), 0,
                          struct.pack("<QQQQQiii", self.d_k_raw, t_kc, ld["k_sconv_w"], 0, self.d_k, M, 1024, 128))
          self.ctx.launch(self.k_cconv_f16, (4, 1, 1), (256, 1, 1), 0,
                          struct.pack("<QQQQQiii", self.d_v_raw, t_vc, ld["v_sconv_w"], 0, self.d_v, M, 1024, 128))
      else:
        self.ctx.launch(self.k_dyn_taps, (32, M, 1), (256, 1, 1), 0, struct.pack("<QQQi", x_k, ld["k_sconv_dp"], self.d_dtaps, self.H))
        if hist_conv:
          self.ctx.launch(self.k_cc_hist16, (4, 1, 1), (256, 1, 1), 0,
                          struct.pack("<QQQQQQiii", self.d_k_raw, t_kc, h_kc, ld["k_sconv_w"], self.d_dtaps, self.d_k, M, 1024, 128))
        else:
          self.ctx.launch(self.k_cconv_f16, (4, 1, 1), (256, 1, 1), 0,
                          struct.pack("<QQQQQiii", self.d_k_raw, t_kc, ld["k_sconv_w"], self.d_dtaps, self.d_k, M, 1024, 128))
        self.ctx.launch(self.k_dyn_taps, (32, M, 1), (256, 1, 1), 0, struct.pack("<QQQi", x_v, ld["v_sconv_dp"], self.d_dtaps, self.H))
        if hist_conv:
          self.ctx.launch(self.k_cc_hist16, (4, 1, 1), (256, 1, 1), 0,
                          struct.pack("<QQQQQQiii", self.d_v_raw, t_vc, h_vc, ld["v_sconv_w"], self.d_dtaps, self.d_v, M, 1024, 128))
        else:
          self.ctx.launch(self.k_cconv_f16, (4, 1, 1), (256, 1, 1), 0,
                          struct.pack("<QQQQQiii", self.d_v_raw, t_vc, ld["v_sconv_w"], self.d_dtaps, self.d_v, M, 1024, 128))

      # FUSED Q/K/R HeadClip + V RMSNorm in ONE launch! (-144 launches per forward!)
      la = 0.0 if is_swa else self.LOG_ALPHA
      self.ctx.launch(self.k_fused_qkrv, (64, M, 1), (128, 1, 1), 0,
                      struct.pack("<QQQQQQQfffff", self.d_q, self.d_k, self.d_r, self.d_v,
                                  ld["q_clip_sc"], ld["rel_clip_sc"], self.d_state_tgt,
                                  self.QK_CLIP, self.REL_CLIP, la, self.LOG_FLOOR, self.RMS_EPS))
      self.ctx.launch(self.k_sink_proj, (self.NQ, M, 1), (256, 1, 1), 0, struct.pack("<QQQi", x_q, ld["sink_w"], self.d_sinks, self.H))
      self.ctx.launch(self.k_rel_eval, (self.NQ, M, 1), (256, 1, 1), 0, struct.pack("<QQQii", self.d_r, ld["rel_bank"], self.d_reltb, self.NQ, self.REL_EXT))

      if is_swa:
        tot_kv = M * self.NKV * self.D
        self.ctx.launch(self.k_swa_st, ((tot_kv + 255) // 256, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQQQiii", self.d_k, self.d_v, self.d_swa_k[slot_i], self.d_swa_v[slot_i],
                                    self.d_state_tgt, self.NKV, self.SWA_WIN, M))
        self.ctx.launch(self.k_swa_fast, (self.NKV, swa_splits, m_blks_5), (128, 1, 1), 0,
                        struct.pack("<QQQQQQQiiiiif", self.d_q, self.d_swa_k[slot_i], self.d_swa_v[slot_i],
                                    self.d_reltb, self.d_part_o, self.d_part_ml, self.d_state_tgt,
                                    M, self.NQ, self.NKV, self.SWA_WIN, swa_splits, self.SM_SCALE))
        self.ctx.launch(self.k_swa_red, (self.NQ, M, 1), (32, 1, 1), 0,
                        struct.pack("<QQQQQii", self.d_part_o, self.d_part_ml, self.d_sinks, self.d_g, self.d_aout, self.NQ, swa_splits))
      else:
        kb, vb = kv["kb_l"][slot_i], kv["vb_l"][slot_i]
        ca, ns_i, nr_i, rr_i = kv["ca_l"][slot_i], kv["ns_l"][slot_i], kv["nr_l"][slot_i], kv["rr_l"][slot_i]
        unif = (ca == 0.0)
        self.ctx.launch(self.k_kv_st_ind[(kb, vb)], (self.NKV, M, 1), (32, 1, 1), 0,
                        struct.pack("<QQQQQQQQQiiif", self.d_k, self.d_v, kv["kp"][slot_i], kv["vp"][slot_i],
                                    kv["ks"][slot_i], kv["vs"][slot_i], kv["kr"][slot_i], kv["vr"][slot_i],
                                    self.d_state_tgt, self.NKV, ns_i, rr_i, ca))
        self.ctx.launch(self.k_paged_fast[(kb, vb, unif)], (self.NKV, glob_splits, m_blks_5), (128, 1, 1), 0,
                        struct.pack("<QQQQQQQQQQQiiiiiiiiff", self.d_q, kv["kp"][slot_i], kv["vp"][slot_i],
                                    kv["ks"][slot_i], kv["vs"][slot_i], kv["kr"][slot_i], kv["vr"][slot_i],
                                    self.d_reltb, self.d_part_o, self.d_part_ml, self.d_state_tgt,
                                    M, self.NQ, self.NKV, self.REL_EXT, ns_i, rr_i, nr_i, glob_splits, self.SM_SCALE, ca))
        self.ctx.launch(self.k_glob_red, (self.NQ, M, 1), (32, 1, 1), 0,
                        struct.pack("<QQQQQii", self.d_part_o, self.d_part_ml, self.d_sinks, self.d_g, self.d_aout, self.NQ, glob_splits))

      self._launch_dense(ld["wo_ud"], self.d_aout, self.d_sub32, M)
      push_slot = (1 + attn_nb) if (l % self.BS == 0) else -1
      if hist_conv:
        self.ctx.launch(self.k_cc_hist32, (self.H // 256, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQQQiiii", self.d_sub32, t_ac, h_ac, ld["attn_sconv_w"], self.d_stack, M, self.H, self.SLOTS, push_slot))
      else:
        self.ctx.launch(self.k_cconv_app, (self.H // 256, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQQiiii", self.d_sub32, t_ac, ld["attn_sconv_w"], self.d_stack, M, self.H, self.SLOTS, push_slot))

      # --- MoE MLP SITE (100% IDENTICAL DualGU + DN(256) ACROSS M=1, M=K, AND M=128!) ---
      mlp_nb = l // self.BS + 1
      if later_pass and use_m_par:
        self.ctx.launch(self.k_ar_prep, (M, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQQQQiiiiif", self.d_stack, ld["mq"], ld["mlp_msgq"],
                                    self.d_mg_yr, self.d_mg_msg, self.d_mg_cat,
                                    M, self.SLOTS, self.H, mlp_nb, 1, self.RMS_EPS))
        self.ctx.launch(self.k_msg_down_m, (64, 1, m_blks_8), (128, 1, 1), 0,
                        struct.pack("<QQQii", self.d_mg_cat, ld["mlp_gdown"], self.d_mg_d, M, self.H))
        self.ctx.launch(self.k_msg_up_m, (72, 1, m_blks_8), (128, 1, 1), 0,
                        struct.pack("<QQQQQii", self.d_mg_yr, self.d_mg_msg, self.d_mg_d,
                                    ld["mlp_gforget"], ld["mlp_ggain"], M, self.H))
        self.ctx.launch(self.k_role_rms, (M, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQiiif", self.d_mg_yr, ld["mlp_nw"], self.d_roles, M, self.H, 1, self.RMS_EPS))
      else:
        self.ctx.launch(self.k_ar_mix, (M, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQQQQQQiiiiiiif", self.d_stack, ld["mq"], ld["mlp_msgq"] if later_pass else 0,
                                    ld["mlp_nw"], ld["mlp_gdown"] if later_pass else 0,
                                    ld["mlp_gforget"] if later_pass else 0, ld["mlp_ggain"] if later_pass else 0,
                                    self.d_roles, M, self.SLOTS, self.H, mlp_nb, 1, 1, later_pass, self.RMS_EPS))

      self.ctx.launch(self.k_rt_p1_m, (32, 1, m_blks_8), (128, 1, 1), 0,
                      struct.pack("<QQQQQii", self.d_roles, ld["router_w"], ld["router_b"], self.d_rt_sig, self.d_rt_key, M, self.H))
      self.ctx.launch(self.k_rt_p2, (M, 1, 1), (128, 1, 1), 0,
                      struct.pack("<QQQQf", self.d_rt_sig, self.d_rt_key, self.d_topk_ids, self.d_topk_w, self.ROUTE_SCALE))

      n_slots = M * self.TOPK
      self.ctx.launch(self.k_moe_grp_128, (1, 1, 1), (128, 1, 1), 0,
                      struct.pack("<QQi", self.d_topk_ids, self.d_grp_meta, n_slots))

      max_grps = min(384, n_slots)
      g_tr, g_su, g_sv, gK, gN, g_str = ld["moe_gate_proj"]
      u_tr, u_su, u_sv, _, _, _       = ld["moe_up_proj"]
      d_tr, d_su, d_sv, dK, dN, d_str = ld["moe_down_proj"]

      # Single-launch Dual Gate+Up + Down Grouped MoE (360 GB/s TN=384 for M>=2, 344 GB/s TN=128/256 for M=1!)
      if M == 1:
        self.ctx.launch(
          self.k_moe_gu_128_s3, (max_grps * 2 * (gN // 128), 1, 1), (128, 1, 1), self.smem_gu_128_s3,
          struct.pack("<QQQQQQiiQQQQQQ", self.d_roles, g_tr, u_tr, self.d_mgate, self.d_mup, self.d_grp_meta,
                      gK, gN, g_str, self.d_locks, g_su, g_sv, u_su, u_sv),
        )
        n_m = n_slots * self.I
        self.ctx.launch(self.k_softcap_sw, ((n_m + 255) // 256, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQiff", self.d_mgate, self.d_mup, self.d_mgate, n_m, self.GATE_SC, self.UP_SC))
        self.ctx.launch(
          self.k_moe_dn_256_256, (max_grps * (dN // 256), 1, 1), (256, 1, 1), self.smem_dn_256_s3,
          struct.pack("<QQQQiiQQQQ", self.d_mgate, d_tr, self.d_mout, self.d_grp_meta,
                      dK, dN, d_str, self.d_locks, d_su, d_sv),
        )
      else:
        self.ctx.launch(
          self.k_moe_gu_384_s2, (max_grps * 2 * (gN // 384), 1, 1), (256, 1, 1), self.smem_384_s2,
          struct.pack("<QQQQQQiiQQQQQQ", self.d_roles, g_tr, u_tr, self.d_mgate, self.d_mup, self.d_grp_meta,
                      gK, gN, g_str, self.d_locks, g_su, g_sv, u_su, u_sv),
        )
        n_m = n_slots * self.I
        self.ctx.launch(self.k_softcap_sw, ((n_m + 255) // 256, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQiff", self.d_mgate, self.d_mup, self.d_mgate, n_m, self.GATE_SC, self.UP_SC))
        self.ctx.launch(
          self.k_moe_dn_384_s2, (max_grps * (dN // 384), 1, 1), (256, 1, 1), self.smem_384_s2,
          struct.pack("<QQQQiiQQQQ", self.d_mgate, d_tr, self.d_mout, self.d_grp_meta,
                      dK, dN, d_str, self.d_locks, d_su, d_sv),
        )
      self.ctx.launch(self.k_moe_sum, (self.H // 256, M, 1), (256, 1, 1), 0,
                      struct.pack("<QQQi", self.d_mout, self.d_topk_w, self.d_sub32, self.H))
      if hist_conv:
        self.ctx.launch(self.k_cc_hist32, (self.H // 256, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQQQiiii", self.d_sub32, t_mc, h_mc, ld["mlp_sconv_w"], self.d_stack, M, self.H, self.SLOTS, -1))
      else:
        self.ctx.launch(self.k_cconv_app, (self.H // 256, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQQiiii", self.d_sub32, t_mc, ld["mlp_sconv_w"], self.d_stack, M, self.H, self.SLOTS, -1))

      if capture_taps and eff_i in (4, 22, 40):
        tap_i = {4: 0, 22: 1, 40: 2}[eff_i]
        self.ctx.launch(self.k_cap_stack, ((M * self.H + 255) // 256, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQiiii", self.d_stack, self.d_taps, M, self.SLOTS, self.H, tap_i))

    if capture_taps or compute_mode == "all":
      self.ctx.launch(self.k_fnorm_mul, (M, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQiif", self.d_stack, self.d_out_query, self.d_final_norm, self.d_fnorm_m, self.SLOTS, self.H, self.RMS_EPS))
      if capture_taps:
        self.ctx.launch(self.k_cap_f16, ((M * self.H + 255) // 256, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQiii", self.d_fnorm_m, self.d_taps, M, self.H, 3))
      if compute_mode == "all":
        self._launch_dense(self.unembed, self.d_fnorm_m, self.d_logits_m, M)
        self.ctx.launch(self.k_argmax, (M, 1, 1), (512, 1, 1), 0,
                        struct.pack("<QQQiif", self.d_logits_m, self.d_out_id, self.d_out_val, self.V, self.N_VOCAB_PAD, self.SOFTCAP))
      elif compute_mode == "last":
        self._launch_dense(self.unembed, self.d_fnorm_m + (M - 1) * self.H * 2, self.d_logits_m, 1)
        self.ctx.launch(self.k_argmax, (1, 1, 1), (512, 1, 1), 0,
                        struct.pack("<QQQiif", self.d_logits_m, self.d_out_id, self.d_out_val, self.V, self.N_VOCAB_PAD, self.SOFTCAP))
    elif compute_mode == "last":
      self.ctx.launch(self.k_final_norm, (1, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQiiif", self.d_stack, self.d_out_query, self.d_final_norm, self.d_fnorm_m, M - 1, self.SLOTS, self.H, self.RMS_EPS))
      self._launch_dense(self.unembed, self.d_fnorm_m, self.d_logits_m, 1)
      self.ctx.launch(self.k_argmax, (1, 1, 1), (512, 1, 1), 0,
                      struct.pack("<QQQiif", self.d_logits_m, self.d_out_id, self.d_out_val, self.V, self.N_VOCAB_PAD, self.SOFTCAP))

  def _record_mtp_ctx_update(self, n_tok: int, state_va: int, dynamic_count: bool, do_swa: bool, do_head: bool):
    """Record MTP context KV update (either static M=1..128 during prefill, or dynamic n_acc=d_state[3] during commit!)."""
    g = self.mtp_gkv
    if do_head:
      if dynamic_count:
        self.ctx.launch(self.k_fuse_head_ind, (1, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQQQif", self.d_taps, self.d_alpha[3], self.d_mk_dfn, self.d_mcomm, state_va, self.mH, self.mEPS))
      else:
        self.ctx.launch(self.k_fuse_head, (1, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQQiif", self.d_taps, self.d_alpha[3], self.d_mk_dfn, self.d_mcomm, n_tok - 1, self.mH, self.mEPS))

    tot_kv = n_tok * self.mNKV * self.mD
    for l in range(self.mNL):
      ld = self.mtp_layers[l]
      if ld["local"] and not do_swa:
        continue
      self.ctx.launch(self.k_fuse_taps, (n_tok, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQif", self.d_taps, self.d_alpha[l], ld["df_n"], self.d_mx16, self.mH, self.mEPS))
      self._launch_dense(ld["projs"]["self_attn.k_proj_ctx"], self.d_mx16, self.d_mk, n_tok)
      self._launch_dense(ld["projs"]["self_attn.v_proj_ctx"], self.d_mx16, self.d_mv, n_tok)
      self.ctx.launch(self.k_qkr_ind, (self.mNKV, n_tok, 1), (64, 1, 1), 0,
                      struct.pack("<QQQiff", self.d_mk, ld["kc_n"], state_va, self.mNKV, self.mEPS, self.mROPE))
      if ld["local"]:
        if dynamic_count:
          self.ctx.launch(self.k_swa_st_dyn, ((tot_kv + 255) // 256, 1, 1), (256, 1, 1), 0,
                          struct.pack("<QQQQQii", self.d_mk, self.d_mv, self.d_mswa_k[l], self.d_mswa_v[l], state_va, self.mNKV, self.mSWA))
        else:
          self.ctx.launch(self.k_swa_st, ((tot_kv + 255) // 256, 1, 1), (256, 1, 1), 0,
                          struct.pack("<QQQQQiii", self.d_mk, self.d_mv, self.d_mswa_k[l], self.d_mswa_v[l], state_va, self.mNKV, self.mSWA, n_tok))
      else:
        if dynamic_count:
          self.ctx.launch(self.k_kv_st_dyn[(g["kb"], g["vb"])], (self.mNKV, n_tok, 1), (32, 1, 1), 0,
                          struct.pack("<QQQQQQQQQiiif", self.d_mk, self.d_mv, g["kp"], g["vp"],
                                      g["ks"], g["vs"], g["kr"], g["vr"], state_va, self.mNKV, g["ns"], g["rr"], g["ca"]))
        else:
          self.ctx.launch(self.k_kv_st_ind[(g["kb"], g["vb"])], (self.mNKV, n_tok, 1), (32, 1, 1), 0,
                          struct.pack("<QQQQQQQQQiiif", self.d_mk, self.d_mv, g["kp"], g["vp"],
                                      g["ks"], g["vs"], g["kr"], g["vr"], state_va, self.mNKV, g["ns"], g["rr"], g["ca"]))

  def _record_mtp_draft_body(self, verify_k: int, mtp_g_splits: int):
    """Record 3-layer MTP/DFlare (batched TC SWA + fast_m5 2-blk L1 KV) + 1-bit POPC/INT4 MarkovHead."""
    M = self.mBLK  # 8
    steps = verify_k - 1
    g = self.mtp_gkv
    unif_m = (g["ca"] == 0.0)
    k_gkv_m5 = self.k_paged_fast[(g["kb"], g["vb"], unif_m)]

    self.ctx.launch(self.k_build_in, (M, 1, 1), (256, 1, 1), 0,
                    struct.pack("<QQQQif", self.d_anchor_emb, self.d_embed_norm, self.d_mask, self.d_mres, self.mH, self.RMS_EPS))
    for l in range(self.mNL):
      ld = self.mtp_layers[l]
      self.ctx.launch(self.k_rms16, (M, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQif", self.d_mres, ld["in_n"], self.d_mx16, self.mH, self.mEPS))
      self._launch_dense(ld["projs"]["self_attn.q_proj"], self.d_mx16, self.d_mq, M)
      self._launch_dense(ld["projs"]["self_attn.k_proj"], self.d_mx16, self.d_mk, M)
      self._launch_dense(ld["projs"]["self_attn.v_proj"], self.d_mx16, self.d_mv, M)
      self.ctx.launch(self.k_qkr_ind, (self.mNQ, M, 1), (64, 1, 1), 0,
                      struct.pack("<QQQiff", self.d_mq, ld["q_n"], self.d_state_draft, self.mNQ, self.mEPS, self.mROPE))
      self.ctx.launch(self.k_qkr_ind, (self.mNKV, M, 1), (64, 1, 1), 0,
                      struct.pack("<QQQiff", self.d_mk, ld["k_n"], self.d_state_draft, self.mNKV, self.mEPS, self.mROPE))
      if ld["local"]:
        # Wave 1.5 Batched TC SWA-1024 (0.050 ms total for L0+L2 vs 0.221 ms scalar!)
        self.ctx.launch(self.k_swa_fast, (self.mNKV, 4, 2), (128, 1, 1), 0,
                        struct.pack("<QQQQQQQiiiiif", self.d_mq, self.d_mswa_k[l], self.d_mswa_v[l], 0,
                                    self.d_part_o, self.d_part_ml, self.d_state_draft,
                                    M, self.mNQ, self.mNKV, self.mSWA, 4, self.mSCALE))
        self.ctx.launch(self.k_mtp_swa_mrg, (self.mNQ, M, 1), (32, 1, 1), 0,
                        struct.pack("<QQQQQQiiiif", self.d_part_o, self.d_part_ml, self.d_mq, self.d_mk, self.d_mv, self.d_mao,
                                    self.mNQ, self.mNKV, 4, M, self.mSCALE))
      else:
        # Wave 1.5 fast_m5 2-blk (1.87 ms @ 262K vs 4.25 ms!)
        self.ctx.launch(k_gkv_m5, (self.mNKV, mtp_g_splits, 2), (128, 1, 1), 0,
                        struct.pack("<QQQQQQQQQQQiiiiiiiiff", self.d_mq, g["kp"], g["vp"], g["ks"], g["vs"], g["kr"], g["vr"],
                                    0, self.d_part_o, self.d_part_ml, self.d_state_draft,
                                    M, self.mNQ, self.mNKV, 0, g["ns"], g["rr"], g["nr"], mtp_g_splits, self.mSCALE, g["ca"]))
        self.ctx.launch(self.k_glob_mrg, (self.mNQ, M, 1), (32, 1, 1), 0,
                        struct.pack("<QQQQQQiiiif", self.d_part_o, self.d_part_ml, self.d_mq, self.d_mk, self.d_mv, self.d_mao,
                                    self.mNQ, self.mNKV, mtp_g_splits, M, self.mSCALE))

      self._launch_dense(ld["projs"]["self_attn.o_proj"], self.d_mao, self.d_msub32, M)
      self.ctx.launch(self.k_add32, ((M * self.mH + 255) // 256, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQi", self.d_mres, self.d_msub32, M * self.mH))
      self.ctx.launch(self.k_rms16, (M, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQif", self.d_mres, ld["pa_n"], self.d_mx16, self.mH, self.mEPS))
      self._launch_dense(ld["projs"]["mlp.gate_proj"], self.d_mx16, self.d_mmg, M)
      self._launch_dense(ld["projs"]["mlp.up_proj"],   self.d_mx16, self.d_mmu, M)
      self.ctx.launch(self.k_silu, ((M * self.mI + 255) // 256, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQi", self.d_mmg, self.d_mmu, self.d_mmg, M * self.mI))
      self._launch_dense(ld["projs"]["mlp.down_proj"], self.d_mmg, self.d_msub32, M)
      self.ctx.launch(self.k_add32, ((M * self.mH + 255) // 256, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQi", self.d_mres, self.d_msub32, M * self.mH))

    self.ctx.launch(self.k_fnorm_t, (steps, 1, 1), (256, 1, 1), 0,
                    struct.pack("<QQQif", self.d_mres, self.d_mtp_norm, self.d_mhid, self.mH, self.mEPS))
    self.ctx.launch(self.k_mk_terms, (3 * self.mRANK // 4, 1, 1), (128, 1, 1), 0,
                    struct.pack("<QQQQQiii", self.d_mhid, self.d_mcomm, self.d_mk_wblock, self.d_mk_brnn, self.d_mterms, steps, self.mH, 3 * self.mRANK))
    for st in range(steps):
      self.ctx.launch(self.k_mk_z, (3 * self.mRANK // 4, 1, 1), (128, 1, 1), 0,
                      struct.pack("<QQQQQQii", self.d_mstate, self.d_draft_ids, self.d_mterms, self.d_mk_w1, self.d_mk_wstep, self.d_mz, st, self.mRANK))
      self.ctx.launch(self.k_mk_y, ((self.mH + 7) // 8, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQQQiii", self.d_mstate, self.d_mz, self.d_mhid, self.d_mk_wout, self.d_mk_bout, self.d_my16, st, self.mRANK, self.mH))
      if self.use_fast_draft_head:
        self.ctx.launch(self.k_dh_screen, (288, 1, 1), (128, 1, 1), 0,
                        struct.pack("<QQQQi", self.d_my16, self.d_dh_w1, self.d_dh_w1sc, self.d_dh_cand, self.V))
        self.ctx.launch(self.k_dh_rerank, (1, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQQQQii", self.d_my16, self.d_dh_w4, self.d_dh_sc4, self.d_dh_cand,
                                    self.d_draft_ids, self.d_draft_probs, 288, st))
      else:
        self._launch_dense(self.unembed, self.d_my16, self.d_logits_m, 1)
        self.ctx.launch(self.k_argmax_st, (1, 1, 1), (512, 1, 1), 0,
                        struct.pack("<QQii", self.d_logits_m, self.d_draft_ids, st, self.V))

  def _compile_graph(self, key, record_fn) -> int:
    if key in self.graphs:
      return self.graphs[key]
    assert not self.ctx.pending
    record_fn()
    recs, self.ctx.pending = self.ctx.pending, []
    sz = sum(self.ctx._rec_size(x) for x in recs)
    va = self.ctx.malloc(sz)
    self.ctx.write_vram(va, self.ctx._layout(recs, va))
    self.graphs[key] = va
    return va

  def get_prefill_graph(self, M: int, do_mtp: bool, do_mtp_swa: bool, is_last: bool) -> int:
    gsp = 2 if M >= 32 else (18 if M <= 8 else 4)
    ssp = 1 if M >= 32 else 4
    key = ("pf", M, do_mtp, do_mtp_swa, is_last, gsp, ssp)
    def rec():
      self._record_target_body(M, "last" if is_last else "none", capture_taps=do_mtp, hist_conv=False, glob_splits=gsp, swa_splits=ssp)
      if do_mtp:
        self._record_mtp_ctx_update(M, self.d_state_tgt, dynamic_count=False, do_swa=do_mtp_swa, do_head=is_last)
    return self._compile_graph(key, rec)

  def get_m1_graph(self, glob_splits: int | None = None) -> int:
    gsp = glob_splits or self.glob_splits
    key = ("m1", gsp)
    return self._compile_graph(key, lambda: self._record_target_body(1, "last", False, False, gsp, 4))

  def get_verify_graph(self, verify_k: int | None = None, glob_splits: int | None = None) -> int:
    vk = verify_k or self.verify_k
    gsp = glob_splits or self.glob_splits
    key = ("ver", vk, gsp)
    return self._compile_graph(key, lambda: self._record_target_body(vk, "all", True, True, gsp, 4))

  def get_draft_only_graph(self, verify_k: int | None = None, mtp_g_splits: int = 18) -> int:
    vk = verify_k or self.verify_k
    key = ("dr_only", vk, mtp_g_splits, self.use_fast_draft_head)
    return self._compile_graph(key, lambda: self._record_mtp_draft_body(vk, mtp_g_splits))

  def get_commit_only_graph(self, verify_k: int | None = None) -> int:
    vk = verify_k or self.verify_k
    key = ("cm_only", vk)
    def rec():
      self.ctx.launch(self.k_cc_commit_ind, ((max(self.n_f16 * self.c16, self.n_f32 * self.c32) + 255) // 256, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQiiQQiiQ", self.d_tails_f16, self.d_hist_f16, self.n_f16, self.c16,
                                  self.d_tails_f32, self.d_hist_f32, self.n_f32, self.c32, self.d_state_commit))
      self._record_mtp_ctx_update(vk, self.d_state_commit, dynamic_count=True, do_swa=True, do_head=True)
    return self._compile_graph(key, rec)

  def get_commit_and_draft_graph(self, verify_k: int | None = None, mtp_g_splits: int = 18) -> int:
    """FUSED single-graph commit_and_draft (reads dynamic n_acc from d_state_commit[3] -> ZERO extra USB4 sync!)."""
    vk = verify_k or self.verify_k
    key = ("cm_dr", vk, mtp_g_splits, self.use_fast_draft_head)
    def rec():
      self.ctx.launch(self.k_cc_commit_ind, ((max(self.n_f16 * self.c16, self.n_f32 * self.c32) + 255) // 256, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQiiQQiiQ", self.d_tails_f16, self.d_hist_f16, self.n_f16, self.c16,
                                  self.d_tails_f32, self.d_hist_f32, self.n_f32, self.c32, self.d_state_commit))
      self._record_mtp_ctx_update(vk, self.d_state_commit, dynamic_count=True, do_swa=True, do_head=True)
      self._record_mtp_draft_body(vk, mtp_g_splits)
    return self._compile_graph(key, rec)

  def _launch_submit(self, gva: int):
    self.ctx._submit(self.ctx._pushbuf(gva))
    self.ctx.synchronize()

  def prefill(self, ids, with_mtp: bool = True, reset: bool = True, cancel_ev=None):
    if reset:
      self.reset_state()
    arr = np.asarray(ids, dtype=np.int32)
    n = int(arr.size)
    C = self.prefill_chunk
    mtp_swa_start = max(0, self.pos + n - self.mSWA)

    t0 = time.perf_counter()
    off = 0
    while off < n:
      if cancel_ev is not None and cancel_ev.is_set():
        return None
      rem = n - off
      if rem >= C:
        m = C
      elif rem >= 64 and C > 64:
        m = 64
      elif rem >= 16:
        m = 16
      elif rem >= 8:
        m = 8
      else:
        m = rem
      is_last = (off + m == n)
      do_swa = with_mtp and (self.pos + m > mtp_swa_start)
      gva = self.get_prefill_graph(m, do_mtp=with_mtp, do_mtp_swa=do_swa, is_last=is_last)
      emb = self.embed_dec.decode(arr[off:off + m], self._h_emb_buf)
      self.ctx.mapped_mv[self.d_io_off:self.d_io_off + 16] = struct.pack("<iiii", self.pos, self.pos + m, 0, m)
      self.ctx.ace.h2d(self.d_emb, emb.tobytes())
      self._launch_submit(gva)
      self.pos += m
      if with_mtp:
        self.mtp_ctx_len = self.pos
      off += m
    dt = max(1e-6, time.perf_counter() - t0)
    nxt = struct.unpack("<i", bytes(self.ctx.mapped_mv[self.d_io_off + 64:self.d_io_off + 68]))[0]
    return nxt, dt

  def step_m1(self, tok_id: int, glob_splits: int | None = None, override_seqlen: int = 0) -> int:
    gva = self.get_m1_graph(glob_splits)
    emb = self.embed_dec.decode([tok_id], self._h_emb_buf)
    tot_seq = override_seqlen if override_seqlen > 0 else (self.pos + 1)
    ov_flag = 1 if override_seqlen > 0 else 0
    self.ctx.mapped_mv[self.d_io_off:self.d_io_off + 16] = struct.pack("<iiii", self.pos, tot_seq, ov_flag, 1)
    self.ctx.ace.h2d(self.d_emb, emb.tobytes())
    self._launch_submit(gva)
    self.pos += 1
    return struct.unpack("<i", bytes(self.ctx.mapped_mv[self.d_io_off + 64:self.d_io_off + 68]))[0]

  def read_logits(self) -> np.ndarray:
    raw = self.ctx.read_vram(self.d_logits_m, self.V * 4)
    lg = np.frombuffer(raw, dtype=np.float32).copy()
    if self.SOFTCAP > 0:
      lg = self.SOFTCAP * np.tanh(lg / self.SOFTCAP)
    return lg

  def generate_base(self, prompt_ids, max_new: int = 128, stop_ids: set[int] | None = None, glob_splits: int | None = None):
    stops = self.EOS_IDS if stop_ids is None else stop_ids
    self.get_m1_graph(glob_splits)
    anchor, t_pf = self.prefill(prompt_ids, with_mtp=False, reset=True)
    gen = [anchor]
    t0 = time.perf_counter()
    while len(gen) < max_new and anchor not in stops:
      anchor = self.step_m1(anchor, glob_splits=glob_splits)
      gen.append(anchor)
    t_dec = max(1e-6, time.perf_counter() - t0)
    return {
      "prompt_toks": len(prompt_ids), "gen_toks": len(gen), "gen_ids": gen,
      "prefill_tps": len(prompt_ids) / t_pf, "decode_tps": max(1, len(gen) - 1) / t_dec,
      "text": self.tok.decode(gen, skip_special_tokens=False),
    }

  def generate_spec(
    self,
    prompt_ids,
    max_new: int = 128,
    verify_k: int | None = None,
    glob_splits: int | None = None,
    mtp_g_splits: int = 18,
    stop_ids: set[int] | None = None,
    on_batch=None,
    cancel_ev=None,
    already_prefilled_anchor: int | None = None,
    prefill_dt: float = 1e-6,
    adaptive_k: bool = True,
  ):
    max_vk = verify_k or self.verify_k
    gsp = glob_splits or self.glob_splits
    stops = self.EOS_IDS if stop_ids is None else stop_ids
    use_adapt = bool(adaptive_k and self.use_fast_draft_head and max_vk >= 3)

    if use_adapt:
      ver_graphs = {k: self.get_verify_graph(k, gsp) for k in range(2, max_vk + 1)}
      cmd_graphs = {3: self.get_commit_and_draft_graph(3, mtp_g_splits), max_vk: self.get_commit_and_draft_graph(max_vk, mtp_g_splits)}
    else:
      ver_graphs = {max_vk: self.get_verify_graph(max_vk, gsp)}
      cmd_graphs = {max_vk: self.get_commit_and_draft_graph(max_vk, mtp_g_splits)}
    g_dr0 = self.get_draft_only_graph(max_vk, mtp_g_splits)
    g_cmo = self.get_commit_only_graph(max_vk)

    # Measured per-K verify latency (ms) at short ctx + 262K KV bandwidth scaling (m_blks_5 = 1 for K<=5, 2 for K>=6!)
    _VER_MS = {2: 17.10, 3: 19.08, 4: 20.62, 5: 22.19, 6: 23.40, 7: 24.55, 8: 25.60}

    cal_ratio = 0.72  # online self-calibrated actual/predicted acceptance scale
    ewma_acc  = 2.60  # online EWMA accepted tokens/round (picks fast draft_k=3 on high-entropy prose!)

    def choose_vk(probs, cur_pos: int, cur_dk: int) -> int:
      if not use_adapt:
        return max_vk
      # For pos >= 16K, cap at K<=5 so fast_m5 uses m_blks_5=1 (single 262K KV scan instead of 2x!)
      hi_k = min(cur_dk, 5) if cur_pos >= 16384 else cur_dk
      kv_ms = cur_pos * (8.67 / 262144.0)
      cmd_ms = (3.48 if cur_dk <= 3 else (3.98 + 0.19 * max(0, cur_dk - 5))) + cur_pos * (2.06 / 262144.0)
      best_k, best_rate = 2, -1.0
      e_acc = 1.0
      p_cum = 1.0
      for k in range(2, hi_k + 1):
        # Sharpened + self-calibrated probability from top-288 INT4 softmax
        pr = probs[k - 2]
        p_step = min(0.96, max(0.02, (pr * pr) * cal_ratio))
        p_cum *= p_step
        e_acc += p_cum
        kv_mult = 2.0 if k >= 6 else 1.0
        rate = e_acc / (_VER_MS[k] + kv_mult * kv_ms + cmd_ms)
        if rate > best_rate:
          best_rate = rate
          best_k = k
      return best_k

    if already_prefilled_anchor is None:
      pf_out = self.prefill(prompt_ids, with_mtp=True, reset=True, cancel_ev=cancel_ev)
      if pf_out is None:
        return None
      anchor, t_pf = pf_out
    else:
      anchor, t_pf = already_prefilled_anchor, prefill_dt

    gen = [anchor]
    if on_batch and anchor not in stops:
      on_batch([anchor])
    if anchor in stops or max_new <= 1:
      return {
        "prompt_toks": len(prompt_ids), "gen_toks": len(gen), "gen_ids": gen,
        "committed_ids": [],
        "prefill_tps": len(prompt_ids) / max(1e-6, t_pf), "decode_tps": 0.0,
        "avg_accept": 0.0, "rounds": 0, "ver_ms": 0.0, "cmd_ms": 0.0,
        "text": self.tok.decode(gen, skip_special_tokens=False),
      }

    # Initial draft (after prefill committed MTP KV + d_mcomm)
    t_dec0 = time.perf_counter()
    ta = time.perf_counter()
    emb0 = self.embed_dec.decode([anchor], self._h_emb_buf)
    self.ctx.mapped_mv[self.d_io_off + 32:self.d_io_off + 48] = struct.pack("<iiii", self.pos, self.pos, 1, 0)
    self.ctx.mapped_mv[self.d_io_off + 192:self.d_io_off + 196] = struct.pack("<i", anchor)
    self.ctx.ace.h2d(self.d_anchor_emb, emb0.tobytes())
    self._launch_submit(g_dr0)
    cur_dk = max_vk
    draft = list(struct.unpack(f"<{cur_dk}i", bytes(self.ctx.mapped_mv[self.d_io_off + 192:self.d_io_off + 192 + 4 * cur_dk])))
    dprobs = struct.unpack(f"<{cur_dk - 1}f", bytes(self.ctx.mapped_mv[self.d_io_off + 256:self.d_io_off + 256 + 4 * (cur_dk - 1)])) if use_adapt else ()
    t_cmd_sum = time.perf_counter() - ta
    t_ver_sum = 0.0
    n_rnd, tot_acc = 0, 0
    committed_ids = []

    while len(gen) < max_new:
      if cancel_ev is not None and cancel_ev.is_set():
        return None
      vk = choose_vk(dprobs, self.pos, cur_dk)
      g_ver = ver_graphs[vk]
      # 1. Verify vk drafted tokens on Target (USB4 sync #1)
      tv0 = time.perf_counter()
      emb = self.embed_dec.decode(draft[:vk], self._h_emb_buf)
      old_pos = self.pos
      self.ctx.mapped_mv[self.d_io_off:self.d_io_off + 16] = struct.pack("<iiii", old_pos, old_pos + vk, 0, vk)
      self.ctx.ace.h2d(self.d_emb, emb.tobytes())
      self._launch_submit(g_ver)
      preds = list(struct.unpack(f"<{vk}i", bytes(self.ctx.mapped_mv[self.d_io_off + 64:self.d_io_off + 64 + 4 * vk])))
      t_ver_sum += time.perf_counter() - tv0

      # Exact greedy acceptance check (stops immediately on stop_id!)
      n_acc = 1
      hit_stop = False
      emitted = []
      while n_acc < vk and preds[n_acc - 1] == draft[n_acc]:
        tok = draft[n_acc]
        n_acc += 1
        gen.append(tok)
        if tok in stops:
          hit_stop = True
          break
        emitted.append(tok)
        if len(gen) >= max_new:
          break
      if not hit_stop and len(gen) < max_new:
        bonus = preds[n_acc - 1]
        gen.append(bonus)
        if bonus in stops:
          hit_stop = True
        else:
          emitted.append(bonus)
      else:
        bonus = preds[n_acc - 1]

      committed_ids.extend(draft[:n_acc])
      self.pos = old_pos + n_acc
      self.mtp_ctx_len = self.pos
      n_rnd += 1
      tot_acc += n_acc
      if use_adapt:
        ewma_acc = 0.85 * ewma_acc + 0.15 * float(n_acc)
        # Update online calibration from step-1 actual match vs pr^2
        pr0 = max(0.15, dprobs[0] * dprobs[0])
        hit0 = 1.0 if n_acc >= 2 else 0.0
        cal_ratio = max(0.35, min(1.05, 0.90 * cal_ratio + 0.10 * (hit0 / pr0)))
      if on_batch and emitted:
        on_batch(emitted)

      # 2. FUSED Commit + Next Draft (USB4 sync #2 — ONLY 2 USB4 syncs per round!)
      if hit_stop or len(gen) >= max_new or (cancel_ev is not None and cancel_ev.is_set()):
        self.ctx.mapped_mv[self.d_io_off + 16:self.d_io_off + 32] = struct.pack("<iiii", old_pos, self.pos, 0, n_acc)
        self._launch_submit(g_cmo)
        break

      tc0 = time.perf_counter()
      anchor = bonus
      emb0 = self.embed_dec.decode([anchor], self._h_emb_buf)
      # Fast prose mode: use draft_k=3 (saves -0.85 ms/rnd!) when stream EWMA acceptance < 1.95 & didn't saturate!
      if use_adapt and n_acc < vk and ewma_acc < 1.95:
        cur_dk = 3
      elif use_adapt and (n_acc == vk or ewma_acc >= 2.15):
        cur_dk = max_vk
      # Note: g_cmd(3) commits up to 3 tokens, so if n_acc > 3 we MUST commit with max_vk graph!
      if cur_dk < n_acc:
        cur_dk = max_vk
      # Write d_state_commit (+16) AND d_state_draft (+32) in ONE 32-byte write!
      self.ctx.mapped_mv[self.d_io_off + 16:self.d_io_off + 48] = struct.pack(
        "<iiiiiiii", old_pos, self.pos, 0, n_acc, self.pos, self.pos, 1, 0
      )
      self.ctx.mapped_mv[self.d_io_off + 192:self.d_io_off + 196] = struct.pack("<i", anchor)
      self.ctx.ace.h2d(self.d_anchor_emb, emb0.tobytes())
      self._launch_submit(cmd_graphs[cur_dk])
      draft = list(struct.unpack(f"<{cur_dk}i", bytes(self.ctx.mapped_mv[self.d_io_off + 192:self.d_io_off + 192 + 4 * cur_dk])))
      dprobs = struct.unpack(f"<{cur_dk - 1}f", bytes(self.ctx.mapped_mv[self.d_io_off + 256:self.d_io_off + 256 + 4 * (cur_dk - 1)])) if use_adapt else ()
      t_cmd_sum += time.perf_counter() - tc0

    t_dec = max(1e-6, time.perf_counter() - t_dec0)
    return {
      "prompt_toks": len(prompt_ids), "gen_toks": len(gen), "gen_ids": gen,
      "committed_ids": committed_ids,
      "prefill_tps": len(prompt_ids) / max(1e-6, t_pf),
      "decode_tps": max(1, len(gen) - 1) / t_dec,
      "avg_accept": tot_acc / max(1, n_rnd),
      "rounds": n_rnd,
      "ver_ms": (t_ver_sum * 1000.0) / max(1, n_rnd),
      "cmd_ms": (t_cmd_sum * 1000.0) / max(1, n_rnd),
      "text": self.tok.decode(gen, skip_special_tokens=False),
    }

  def close(self):
    self.embed_dec.close()
    self.st.close()


if __name__ == "__main__":
  r = Inkling2V4Runner(kv_mode="q4", max_ctx=262144, comp_a=0.65, n_recent=0, mtp_comp_a=0.0)
  p = "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|><|message_user|><|content_text|>What is 17 * 23 + 89? Give brief steps and final answer.<|end_message|>"
  ids = r.tok.encode(p, add_special_tokens=False).ids
  b = r.generate_base(ids, max_new=128)
  s = r.generate_spec(ids, max_new=128, verify_k=5)
  m = sum(1 for a, c in zip(b["gen_ids"], s["gen_ids"]) if a == c)
  print(f"BASE: pf={b['prefill_tps']:.1f} dec={b['decode_tps']:.2f} tok/s | len={b['gen_toks']}")
  print(f"SPEC: pf={s['prefill_tps']:.1f} dec={s['decode_tps']:.2f} tok/s | acc={s['avg_accept']:.2f} ver={s['ver_ms']:.2f}ms cmd={s['cmd_ms']:.2f}ms | match={m}/{min(len(b['gen_ids']), len(s['gen_ids']))}")
  print("TEXT:", s["text"][:400])
