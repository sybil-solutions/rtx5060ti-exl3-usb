#!/usr/bin/env python3
"""OpenAI-compatible bare-metal V3 Max server for RTX 5060 Ti 16GB over Chestnut ASM2464 USB4 (macOS).

Supports:
  - muse-glimmer  : meta-models/Muse-Glimmer-1.5-30B (EXL3 3.0bpw) + DFlash-2 (EXL3 2.8bpw), up to 1M ctx
                    V3 Max path: SplitK-256 + GEMV-FP32 (N<=1024), zero-spill paged_attn_tc_h32_warp8_ind,
                    df2_linear_tc_f16, df2_attn_noncausal_tc_split_ind_f16, df2_fill_mask_rows_f32, 1x DMA pack.
  - inkling-2-mini: thinkingmachines/Inkling-2-Mini (EXL3 3.60bpw) + bundled 3-layer MTP/DFlare + MarkovHead, 200K+ ctx
                    V3 Max path: SplitK-256, zero-spill Grouped MoE (exl3_moe_grouped_splitk_kernel),
                    parallel MessageGate & NaN-guarded Router, TC-SWA, zero-spill rel_b8_ind,
                    contiguous CausalConv rollback, and bundled 3-layer MTP/DFlare (optimal verify_K=5).

All 9 Blackwell sm_120 cubins ship precompiled (0 bytes register spill) in ./cubins/.
"""

import argparse
import builtins
import json
import math
import os
import re
import struct
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CUBINS = ROOT / "cubins"
os.environ.setdefault("DEV", "USB+NV")
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))


def _patch_cubin_paths(cubin_dir: Path):
  """Resolve /Users/sero/b5060/*.cubin references inside runner modules to ./cubins/."""
  orig_open = builtins.open

  def _open(file, *args, **kwargs):
    if isinstance(file, (str, Path)):
      s = str(file)
      if s.startswith("/Users/sero/b5060/") and s.endswith(".cubin"):
        cand = cubin_dir / Path(s).name
        if cand.exists():
          return orig_open(cand, *args, **kwargs)
    return orig_open(file, *args, **kwargs)

  builtins.open = _open


class MuseEngine:
  """V3 Max Muse-Glimmer-1.5-30B (EXL3 3.0bpw) + DFlash-2 (EXL3 2.8bpw, K=16)."""

  def __init__(self, model_dir: Path, draft_dir: Path, kv_mode: str, max_ctx: int, served_name: str, spec: bool = True):
    import numpy as np
    import tgcu
    import run_muse_glimmer as rmg
    import run_muse_dflash2 as rmd

    self.np = np
    self.served_name = served_name
    self.spec = spec
    self.lock = threading.Lock()
    rmg.MODEL_DIR = model_dir
    rmd.DRAFT_DIR = draft_dir

    tgt = rmg.MuseGlimmerRunner(model_dir=model_dir)
    self.tgt = tgt

    # Resize KV arena (200K Q4=0.70 GiB, 200K K3V2=0.47 GiB, 1M K3V2=2.33 GiB)
    arena_gb = 2.75 if max_ctx > 300000 else 1.25
    tgt.ctx.free(tgt.kv_arena)
    tgt.ctx.synchronize()
    tgt.kv_arena_bytes = int(arena_gb * 1073741824)
    tgt.kv_arena = tgt.ctx.malloc(tgt.kv_arena_bytes)

    tgt.ctx.free(tgt.d_locks)
    tgt.ctx.synchronize()
    tgt.d_locks = tgt.ctx.malloc(24 * 1024 * 1024)
    tgt.ctx.write_vram(tgt.d_locks, b"\x00" * (4 * 1024 * 1024))
    d_ws = tgt.ctx.malloc(16 * 1024 * 1024)
    tgt.ctx.write_vram(d_ws, b"\x00" * (256 * 1024))
    self.d_ws = d_ws

    mod_sk = tgcu.Module(tgt.ctx, (CUBINS / "exl3_splitk_sm120.cubin").read_bytes())
    mod_fp32 = tgcu.Module(tgt.ctx, (CUBINS / "exl3_gemv_fp32_sm120.cubin").read_bytes())

    def find_sk(bits, hk, fp32, tn, thr):
      tag = f"ILi{bits}E{'Lb1' if hk else 'Lb0'}E{'Lb1' if fp32 else 'Lb0'}ELi2ELi{tn}ELi4E"
      for nm, k in mod_sk.kernels.items():
        if tag in nm and f"ELi{thr}E" in nm:
          return k
      raise KeyError((bits, hk, fp32, tn, thr))

    def find_fp32(bits, fp32):
      tag = f"21exl3_gemv_fp32_kernelILi{bits}E{'Lb1' if fp32 else 'Lb0'}E"
      for nm, k in mod_fp32.kernels.items():
        if tag in nm:
          return k
      raise KeyError((bits, fp32))

    def make_fast_exl3(proj):
      k, va_tr, va_su, va_sv, K, N, *_ = proj
      m = re.search(r"ILi(\d+)ELb([01])ELb([01])ELi2E", k.name)
      bits, hk, fp32 = int(m.group(1)), m.group(2) == "1", m.group(3) == "1"
      m1_cfg = None
      if N <= 1024 and not hk and bits <= 8:
        kfp = find_fp32(bits, fp32)
        nb128, kc = N // 128, K // 128
        ks = 8 if (K == 6656 and N == 256) else (9 if (K == 6656 and N == 1024) else max(1, min(kc, 144 // max(1, nb128))))
        mkc = (kc + ks - 1) // ks
        sm = mkc * 128 * 4 + (256 * 4 if bits <= 4 else 4 * 4 * (2 * 8 * bits) * 4)
        m1_cfg = (kfp, nb128 * ks, sm, ks)
      if N > 50000:
        tn, thr, ks = 128, 128, 1
      elif K == 6656 and N == 4096:
        tn, thr, ks = 256, 256, 2
      elif K == 6656 and N == 256:
        tn, thr, ks = 128, 128, 18
      elif K == 4096 and N == 6656:
        tn, thr, ks = 256, 256, 4
      elif (K == 6656 and N == 19968) or (K == 19968 and N == 6656):
        tn, thr, ks = 256, 256, 4
      elif K == 6656 and N == 1024:
        tn, thr, ks = 128, 128, 9
      elif N % 256 == 0:
        tn, thr, ks = 256, 256, min(K // 128, max(1, 144 // (N // 256)))
      else:
        tn, thr, ks = 128, 128, min(K // 128, max(1, 144 // (N // 128)))
      ksk = find_sk(bits, hk, fp32, tn, thr)
      sm_sk = rmg.exl3_smem_bytes(tn, bits, hk)
      return (va_tr, va_su, va_sv, K, N, m1_cfg, (ksk, N // tn, ks, sm_sk, thr))

    def launch_fast_exl3(fproj, d_A, d_C, M):
      va_tr, va_su, va_sv, K, N, m1_cfg, mN_cfg = fproj
      if M == 1 and m1_cfg is not None:
        kfp, gridx, sm, ks = m1_cfg
        tgt.ctx.launch(kfp, (gridx, 1, 1), (128, 1, 1), sm,
                       struct.pack("<QQQQQQQiii", d_A, va_tr, d_C, va_su, 0, va_sv, d_ws, K, N, ks))
      else:
        ksk, nt, ks, sm, thr = mN_cfg
        tgt.ctx.launch(ksk, (nt, 1, ks), (thr, 1, 1), sm,
                       struct.pack("<QQQiiiIQQQQ", d_A, va_tr, d_C, M, K, N, 0, tgt.d_locks, va_su, 0, va_sv))

    for ld in tgt.layers:
      for pn in list(ld["projs"].keys()):
        ld["projs"][pn] = make_fast_exl3(ld["projs"][pn])
    tgt.lm_head = make_fast_exl3(tgt.lm_head)
    tgt._exl3 = launch_fast_exl3

    df = rmd.MuseDFlash2Runner(tgt, draft_dir=draft_dir)
    self.df = df
    df.fc = make_fast_exl3(df.fc)
    for ld in df.layers:
      for pn in list(ld["projs"].keys()):
        ld["projs"][pn] = make_fast_exl3(ld["projs"][pn])
    df._exl3 = launch_fast_exl3

    k_rot_q = tgt.mod_kv.kernels["paged_h32_rot_q_f16"]
    kv_warp8 = {}
    for kb, vb in [(16, 16), (8, 8), (4, 4), (4, 3), (4, 2), (3, 2), (2, 2)]:
      for nm, k in tgt.mod_kv.kernels.items():
        if "paged_attn_tc_h32_warp8_ind" in nm and f"ILi{kb}ELi{vb}EE" in nm:
          kv_warp8[(kb, vb)] = k

    k_qkr_ind = df.mod_df.kernels["df2_head_rmsnorm_rope_ind_f16"]
    k_lin_tc = df.mod_df.kernels["df2_linear_tc_f16"]
    k_anc_tc_sp = df.mod_df.kernels["df2_attn_noncausal_tc_split_ind_f16"]
    k_anc_tc_rd = df.mod_df.kernels["df2_attn_noncausal_tc_red_f16"]
    k_pack_bar1 = df.mod_df.kernels["df2_pack_bar1"]
    k_fill_mask = df.mod_df.kernels["df2_fill_mask_rows_f32"]
    k_swa_st_ind = tgt.mod_ops.kernels["swa_kv_store_ind_f16"]

    d_q_rot = tgt.ctx.malloc(16 * tgt.NQ * tgt.D * 2)
    d_df_io_va, d_df_io_off = tgt.ctx.mapped_alloc(4096)
    d_df_pack = tgt.ctx.malloc(16384)
    mask1 = (tgt.embed_mm[[df.MASK_ID]].astype(np.uint32) << 16).view(np.float32)
    d_mask_row = tgt.ctx.malloc(mask1.nbytes)
    tgt.ctx.write_vram(d_mask_row, mask1.tobytes())

    draft_graphs, kv_upd_graphs = {}, {}
    df_swa_splits = 4

    def get_draft_graph(M_blk: int):
      if M_blk in draft_graphs:
        return draft_graphs[M_blk]
      rows = M_blk - 1
      t = tgt
      assert not t.ctx.pending
      t.ctx.launch(k_fill_mask, ((rows * df.H + 255) // 256, 1, 1), (256, 1, 1), 0,
                   struct.pack("<QQii", df.d_df_res, d_mask_row, rows, df.H))
      for l in range(df.NL):
        ld = df.layers[l]
        t.ctx.launch(t.k_rmsnorm, (M_blk, 1, 1), (256, 1, 1), 0, struct.pack("<QQQif", df.d_df_res, ld["in_ln"], df.d_df_x16, df.H, df.RMS_EPS))
        t.ctx.launch(k_lin_tc, (1664 // 16, 1, 1), (128, 1, 1), 0, struct.pack("<QQQiii", df.d_df_x16, ld["ac_proj"], df.d_df_dyn, M_blk, df.H, 1664))
        t.ctx.launch(df.k_conv_p, ((df.H + 255) // 256, M_blk, 1), (256, 1, 1), 0, struct.pack("<QQQQiii", df.d_df_x16, df.d_df_dyn, ld["ac_base"], df.d_df_c16, M_blk, df.H, df.CONV_G))
        df._exl3(ld["projs"]["self_attn.q_proj"], df.d_df_c16, df.d_df_q, M_blk)
        df._exl3(ld["projs"]["self_attn.k_proj"], df.d_df_c16, df.d_df_k, M_blk)
        df._exl3(ld["projs"]["self_attn.v_proj"], df.d_df_c16, df.d_df_v, M_blk)
        t.ctx.launch(k_qkr_ind, (df.NQ, M_blk, 1), (64, 1, 1), 0, struct.pack("<QQQiff", df.d_df_q, ld["q_norm"], d_df_io_va, df.NQ, df.RMS_EPS, df.ROPE_TH))
        t.ctx.launch(k_qkr_ind, (df.NKV, M_blk, 1), (64, 1, 1), 0, struct.pack("<QQQiff", df.d_df_k, ld["k_norm"], d_df_io_va, df.NKV, df.RMS_EPS, df.ROPE_TH))
        t.ctx.launch(k_anc_tc_sp, (df.NQ, df_swa_splits, 1), (128, 1, 1), 0,
                     struct.pack("<QQQQQQQQiiiiif", df.d_df_q, df.d_df_k, df.d_df_v, df.d_swa_k[l], df.d_swa_v[l],
                                 t.d_part_o, t.d_part_ml, d_df_io_va, df.NQ, df.NKV, df.SWA_WIN, M_blk, df_swa_splits, df.SM_SCALE))
        t.ctx.launch(k_anc_tc_rd, (df.NQ, M_blk, 1), (32, 1, 1), 0,
                     struct.pack("<QQQii", t.d_part_o, t.d_part_ml, df.d_df_ao, df.NQ, df_swa_splits))
        df._exl3(ld["projs"]["self_attn.o_proj"], df.d_df_ao, df.d_df_s32, M_blk)
        t.ctx.launch(df.k_conv_f, ((df.H + 255) // 256, M_blk, 1), (256, 1, 1), 0, struct.pack("<QQQQiii", df.d_df_s32, df.d_df_dyn, ld["ac_base"], df.d_df_res, M_blk, df.H, df.CONV_G))

        t.ctx.launch(t.k_rmsnorm, (M_blk, 1, 1), (256, 1, 1), 0, struct.pack("<QQQif", df.d_df_res, ld["pa_ln"], df.d_df_x16, df.H, df.RMS_EPS))
        t.ctx.launch(k_lin_tc, (1664 // 16, 1, 1), (128, 1, 1), 0, struct.pack("<QQQiii", df.d_df_x16, ld["mc_proj"], df.d_df_dyn, M_blk, df.H, 1664))
        t.ctx.launch(df.k_conv_p, ((df.H + 255) // 256, M_blk, 1), (256, 1, 1), 0, struct.pack("<QQQQiii", df.d_df_x16, df.d_df_dyn, ld["mc_base"], df.d_df_c16, M_blk, df.H, df.CONV_G))
        df._exl3(ld["projs"]["mlp.gate_proj"], df.d_df_c16, df.d_df_mg, M_blk)
        df._exl3(ld["projs"]["mlp.up_proj"], df.d_df_c16, df.d_df_mu, M_blk)
        t.ctx.launch(t.k_silu, ((M_blk * df.I + 255) // 256, 1, 1), (256, 1, 1), 0, struct.pack("<QQQi", df.d_df_mg, df.d_df_mu, df.d_df_mg, M_blk * df.I))
        df._exl3(ld["projs"]["mlp.down_proj"], df.d_df_mg, df.d_df_s32, M_blk)
        t.ctx.launch(df.k_conv_f, ((df.H + 255) // 256, M_blk, 1), (256, 1, 1), 0, struct.pack("<QQQQiii", df.d_df_s32, df.d_df_dyn, ld["mc_base"], df.d_df_res, M_blk, df.H, df.CONV_G))

      res_tail = df.d_df_res + df.H * 4
      t.ctx.launch(t.k_rmsnorm, (rows, 1, 1), (256, 1, 1), 0, struct.pack("<QQQif", res_tail, df.d_norm, df.d_df_x16, df.H, df.RMS_EPS))
      t.ctx.launch(k_lin_tc, (df.SEL_RANK // 16, 1, 1), (128, 1, 1), 0, struct.pack("<QQQiii", df.d_df_x16, df.d_sel_hproj, df.d_gate, rows, df.H, df.SEL_RANK))
      t._exl3(t.lm_head, df.d_df_x16, df.d_logits16, rows)
      t.ctx.launch(df.k_topk16, (rows, 1, 1), (512, 1, 1), 0, struct.pack("<QQQiif", df.d_logits16, df.d_top_v, df.d_top_i, t.V, t.N_VOCAB_PAD, t.SOFTCAP))
      t.ctx.launch(k_pack_bar1, (1, 1, 1), (256, 1, 1), 0, struct.pack("<QQQQii", df.d_top_v, df.d_top_i, df.d_gate, d_df_pack, rows, df.SEL_RANK))
      recs, t.ctx.pending = t.ctx.pending, []
      sz = sum(t.ctx._rec_size(r) for r in recs)
      va = t.ctx.malloc(sz)
      t.ctx.write_vram(va, t.ctx._layout(recs, va))
      draft_graphs[M_blk] = va
      return va

    def fast_update_draft_kv(n_tok: int, pos0: int):
      t = tgt
      if n_tok not in kv_upd_graphs:
        assert not t.ctx.pending
        df._exl3(df.fc, df.d_taps, df.d_ctx_h, n_tok)
        t.ctx.launch(df.k_rms16, (n_tok, 1, 1), (256, 1, 1), 0, struct.pack("<QQQif", df.d_ctx_h, df.d_hidden_norm, df.d_ctx_h, df.H, df.RMS_EPS))
        tot_kv = n_tok * df.NKV * df.D
        for l in range(df.NL):
          ld = df.layers[l]
          df._exl3(ld["projs"]["self_attn.k_proj"], df.d_ctx_h, df.d_df_k, n_tok)
          df._exl3(ld["projs"]["self_attn.v_proj"], df.d_ctx_h, df.d_df_v, n_tok)
          t.ctx.launch(k_qkr_ind, (df.NKV, n_tok, 1), (64, 1, 1), 0, struct.pack("<QQQiff", df.d_df_k, ld["k_norm"], d_df_io_va, df.NKV, df.RMS_EPS, df.ROPE_TH))
          t.ctx.launch(k_swa_st_ind, ((tot_kv + 255) // 256, 1, 1), (256, 1, 1), 0,
                       struct.pack("<QQQQQiii", df.d_df_k, df.d_df_v, df.d_swa_k[l], df.d_swa_v[l], d_df_io_va, df.NKV, df.SWA_WIN, n_tok))
        recs, t.ctx.pending = t.ctx.pending, []
        sz = sum(t.ctx._rec_size(r) for r in recs)
        va = t.ctx.malloc(sz)
        t.ctx.write_vram(va, t.ctx._layout(recs, va))
        kv_upd_graphs[n_tok] = va
      t.ctx.mapped_mv[d_df_io_off:d_df_io_off + 4] = struct.pack("<i", pos0)
      t.ctx._submit(t.ctx._pushbuf(kv_upd_graphs[n_tok]))
      t.ctx.synchronize()

    def fast_draft_block(anchor_id: int, ctx_len: int):
      M = df.BLK
      rows = M - 1
      t = tgt
      gd = get_draft_graph(M)
      emb0 = (t.embed_mm[[anchor_id]].astype(np.uint32) << 16).view(np.float32)
      t.ctx.mapped_mv[d_df_io_off:d_df_io_off + 4] = struct.pack("<i", ctx_len)
      t.ctx.ace.h2d(df.d_df_res, emb0.tobytes())
      t.ctx._submit(t.ctx._pushbuf(gd))
      t.ctx.synchronize()
      n_top = rows * df.SEL_K * 4
      n_gate = rows * df.SEL_RANK * 2
      raw = t.ctx.read_vram(d_df_pack, 2 * n_top + n_gate)
      unary = np.frombuffer(raw[:n_top], dtype=np.float32).reshape(rows, df.SEL_K)
      cands = np.frombuffer(raw[n_top:2 * n_top], dtype=np.int32).reshape(rows, df.SEL_K)
      gate = np.frombuffer(raw[2 * n_top:], dtype=np.float16).reshape(rows, df.SEL_RANK).astype(np.float32) * (1.0 / t.OUT_MULT)
      path = [anchor_id]
      pred = anchor_id
      for i in range(rows):
        a_emb = (df.pred_cb[pred].astype(np.uint32) << 16).view(np.float32)
        b_emb = (df.succ_cb[cands[i]].astype(np.uint32) << 16).view(np.float32)
        pred = int(cands[i, int(np.argmax(unary[i] + (b_emb @ (a_emb * gate[i]))))])
        path.append(pred)
      return path

    def fast_get_verify_graph(M: int, compute_all_logits: bool, global_splits: int = 27) -> int:
      key = ("warp8", M, compute_all_logits, global_splits, tgt.kv_alloc["kb"], tgt.kv_alloc["vb"])
      if key in df.verify_graphs:
        return df.verify_graphs[key]
      t = tgt
      kv = t.kv_alloc
      kb, vb = kv["kb"], kv["vb"]
      k_st = t.kv_store_ind[(kb, vb)]
      k_at = kv_warp8[(kb, vb)]
      m_blks = (M + 7) // 8
      assert not t.ctx.pending
      t.ctx.launch(t.k_embnorm, (M, 1, 1), (256, 1, 1), 0, struct.pack("<Qif", t.d_resid, t.H, t.RMS_EPS))
      for l in range(t.NL):
        ld = t.layers[l]
        t.ctx.launch(t.k_rmsnorm, (M, 1, 1), (256, 1, 1), 0, struct.pack("<QQQif", t.d_resid, ld["norms"]["input_layernorm.weight"], t.d_x16, t.H, t.RMS_EPS))
        t._exl3(ld["projs"]["self_attn.q_proj"], t.d_x16, t.d_q, M)
        t._exl3(ld["projs"]["self_attn.k_proj"], t.d_x16, t.d_k, M)
        t._exl3(ld["projs"]["self_attn.v_proj"], t.d_x16, t.d_v, M)
        t._exl3(ld["projs"]["self_attn.gate_proj"], t.d_x16, t.d_g, M)
        t.ctx.launch(t.k_qknorm_ind, (t.NQ + t.NKV, M, 1), (64, 1, 1), 0, struct.pack("<QQQiiff", t.d_q, t.d_k, t.d_state, t.NQ, t.NKV, t.RMS_EPS, float(t.layer_rope[l])))
        if t.layer_types[l] == "sliding_attention":
          si = t.swa_idx[l]
          t.ctx.launch(t.k_swa_st_ind, ((M * t.NKV * t.D + 255) // 256, 1, 1), (256, 1, 1), 0, struct.pack("<QQQQQiii", t.d_k, t.d_v, t.d_swa_k[si], t.d_swa_v[si], t.d_state, t.NKV, t.SWA_WIN, M))
          t.ctx.launch(t.k_swa_tc_sp, (t.NKV, t.SWA_SPLITS, M), (128, 1, 1), 0, struct.pack("<QQQQQQiiiif", t.d_q, t.d_swa_k[si], t.d_swa_v[si], t.d_part_o, t.d_part_ml, t.d_state, t.NQ, t.NKV, t.SWA_WIN, t.SWA_SPLITS, t.SM_SCALE))
          t.ctx.launch(t.k_swa_tc_rd, (t.NQ, M, 1), (32, 1, 1), 0, struct.pack("<QQQQii", t.d_part_o, t.d_part_ml, t.d_g, t.d_aout, t.NQ, t.SWA_SPLITS))
        else:
          gi = t.full_idx[l]
          t.ctx.launch(k_st, (t.NKV, M, 1), (32, 1, 1), 0, struct.pack("<QQQQQQQQQiiif", t.d_k, t.d_v, kv["kp"][gi], kv["vp"][gi], kv["ks"][gi], kv["vs"][gi], kv["kr"][gi], kv["vr"][gi], t.d_state, t.NKV, kv["n_sinks"], kv["n_recent"], kv["comp_a"]))
          t.ctx.launch(k_rot_q, (t.NQ, M, 1), (32, 1, 1), 0, struct.pack("<QQif", t.d_q, d_q_rot, t.NQ, t.SM_SCALE))
          t.ctx.launch(k_at, (t.NKV, global_splits, m_blks), (256, 1, 1), 0,
                       struct.pack("<QQQQQQQQQQiiiiiif", d_q_rot, kv["kp"][gi], kv["vp"][gi], kv["ks"][gi], kv["vs"][gi], kv["kr"][gi], kv["vr"][gi], t.d_part_o, t.d_part_ml, t.d_state,
                                   M, t.NQ, t.NKV, kv["n_sinks"], kv["n_recent"], global_splits, kv["comp_a"]))
          t.ctx.launch(t.k_kv_red, (t.NQ, M, 1), (32, 1, 1), 0, struct.pack("<QQQQii", t.d_part_o, t.d_part_ml, t.d_g, t.d_aout, t.NQ, global_splits))
        t._exl3(ld["projs"]["self_attn.o_proj"], t.d_aout, t.d_sub32, M)
        t.ctx.launch(t.k_postadd, (M, 1, 1), (256, 1, 1), 0, struct.pack("<QQQif", t.d_resid, t.d_sub32, ld["norms"]["post_attention_layernorm.weight"], t.H, t.POST_EPS))
        t.ctx.launch(t.k_rmsnorm, (M, 1, 1), (256, 1, 1), 0, struct.pack("<QQQif", t.d_resid, ld["norms"]["pre_feedforward_layernorm.weight"], t.d_x16, t.H, t.RMS_EPS))
        t._exl3(ld["projs"]["mlp.gate_proj"], t.d_x16, t.d_mgate, M)
        t._exl3(ld["projs"]["mlp.up_proj"], t.d_x16, t.d_mup, M)
        t.ctx.launch(t.k_silu, ((M * t.I + 255) // 256, 1, 1), (256, 1, 1), 0, struct.pack("<QQQi", t.d_mgate, t.d_mup, t.d_mgate, M * t.I))
        t._exl3(ld["projs"]["mlp.down_proj"], t.d_mgate, t.d_sub32, M)
        t.ctx.launch(t.k_postadd, (M, 1, 1), (256, 1, 1), 0, struct.pack("<QQQif", t.d_resid, t.d_sub32, ld["norms"]["post_feedforward_layernorm.weight"], t.H, t.POST_EPS))
        if l in df.TAP_MAP:
          t.ctx.launch(df.k_cap_tap, ((M * t.H + 255) // 256, 1, 1), (256, 1, 1), 0, struct.pack("<QQiiii", t.d_resid, df.d_taps, M, t.H, df.TAP_MAP[l], 5))
      if compute_all_logits:
        t.ctx.launch(t.k_rmsnorm, (M, 1, 1), (256, 1, 1), 0, struct.pack("<QQQif", t.d_resid, t.d_final_norm, t.d_x16, t.H, t.RMS_EPS))
        t._exl3(t.lm_head, t.d_x16, df.d_logits16, M)
        t.ctx.launch(t.k_argmax, (M, 1, 1), (512, 1, 1), 0, struct.pack("<QQQiif", df.d_logits16, t.d_out_id, t.d_out_val, t.V, t.N_VOCAB_PAD, t.SOFTCAP))
      else:
        last_r = t.d_resid + (M - 1) * t.H * 4
        t.ctx.launch(t.k_rmsnorm, (1, 1, 1), (256, 1, 1), 0, struct.pack("<QQQif", last_r, t.d_final_norm, t.d_x16, t.H, t.RMS_EPS))
        t._exl3(t.lm_head, t.d_x16, df.d_logits16, 1)
        t.ctx.launch(t.k_argmax, (1, 1, 1), (512, 1, 1), 0, struct.pack("<QQQiif", df.d_logits16, t.d_out_id, t.d_out_val, t.V, t.N_VOCAB_PAD, t.SOFTCAP))
      recs, t.ctx.pending = t.ctx.pending, []
      sz = sum(t.ctx._rec_size(r) for r in recs)
      va = t.ctx.malloc(sz)
      t.ctx.write_vram(va, t.ctx._layout(recs, va))
      df.verify_graphs[key] = va
      return va

    df.update_draft_kv = fast_update_draft_kv
    df.draft_block = fast_draft_block
    df.get_verify_graph = fast_get_verify_graph

    kb, vb = {"q4": (4, 4), "k4v3": (4, 3), "k3v2": (3, 2), "k2v2": (2, 2)}[kv_mode.lower()]
    self.global_splits = 27 if (kb, vb) == (3, 2) else 9
    tgt.alloc_kv(kb, vb, max_ctx, n_sinks=8, n_recent=64, comp_a=0.65)
    df.get_verify_graph(16, True, self.global_splits)
    get_draft_graph(16)

  def generate_chat(self, messages, max_tokens: int = 256):
    parts = []
    for m in messages:
      role = m.get("role", "user")
      content = m.get("content", "")
      if isinstance(content, list):
        content = "\n".join(c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text")
      if role == "system":
        parts.append(f"System: {content}")
      elif role == "assistant":
        parts.append(f"Assistant: {content}")
      else:
        parts.append(content)
    prompt = "\n\n".join(p for p in parts if p)
    with self.lock:
      if self.spec:
        out = self.df.generate_spec(prompt, max_new=max_tokens, global_splits=self.global_splits)
        return out["text"], len(out["gen_ids"]), out["decode_tps"], out.get("prefill_tps", 0.0)
      out = self.tgt.generate(prompt, max_new=max_tokens)
      return out["text"], len(out["gen_ids"]), out["decode_tps"], out.get("prefill_tps", 0.0)


class InklingEngine:
  """V3 Max Inkling-2-Mini (EXL3 3.60bpw) + Grouped MoE + Bundled 3-Layer MTP/DFlare (K=5)."""

  HYBRID_PASS = [(4, 4), (3, 2), (3, 2), (3, 2), (3, 2), (3, 2), (3, 2), (4, 4)]

  def __init__(self, model_dir: Path, kv_mode: str, max_ctx: int, served_name: str, verify_k: int = 5, spec: bool = True):
    import numpy as np
    import tgcu
    import run_inkling2 as ri

    self.np = np
    self.served_name = served_name
    self.verify_k = verify_k
    self.spec = spec
    self.lock = threading.Lock()
    ri.MODEL_DIR = model_dir

    r = ri.Inkling2Runner(model_dir=model_dir)
    self.r = r

    # 2.45 GiB KV arena (fits 200K Q4/K3V2/HybridPass alongside 0.46 GiB bundled MTP!)
    r.ctx.free(r.kv_arena)
    r.ctx.synchronize()
    r.kv_arena_bytes = int(2.45 * 1073741824)
    r.kv_arena = r.ctx.malloc(r.kv_arena_bytes)

    r.ctx.free(r.d_locks)
    r.ctx.synchronize()
    r.d_locks = r.ctx.malloc(24 * 1024 * 1024)
    r.ctx.write_vram(r.d_locks, b"\x00" * (4 * 1024 * 1024))

    mod_sk = tgcu.Module(r.ctx, (CUBINS / "exl3_splitk_sm120.cubin").read_bytes())
    mod_kv = tgcu.Module(r.ctx, (CUBINS / "kv_paged_tc_sm120.cubin").read_bytes())
    mod_mtp = tgcu.Module(r.ctx, (CUBINS / "inkling2_mtp_sm120.cubin").read_bytes())

    def find_sk(bits, hk, fp32, tn, thr):
      tag = f"ILi{bits}E{'Lb1' if hk else 'Lb0'}E{'Lb1' if fp32 else 'Lb0'}ELi2ELi{tn}ELi4E"
      for nm, k in mod_sk.kernels.items():
        if tag in nm and f"ELi{thr}E" in nm:
          return k
      return None

    def make_fast_exl3_raw(bits, hk, fp32, va_tr, va_su, va_sv, K, N):
      if N > 50000:
        tn, thr, ks = 128, 128, 1
      elif N % 256 == 0 and find_sk(bits, hk, fp32, 256, 256) is not None:
        tn, thr = 256, 256
        ks = min(K // 128, max(1, 144 // (N // 256)))
        if N == 3072 and K == 2304:
          ks = 6
        elif N == 2304 and K == 3072:
          ks = 8
        elif N == 9216 and K == 2304:
          ks = 2
        elif N == 2304 and K == 9216:
          ks = 8
      else:
        tn, thr = 128, 128
        ks = min(K // 128, max(1, 144 // (N // 128)))
      ksk = find_sk(bits, hk, fp32, tn, thr)
      assert ksk is not None, f"Missing SplitK kernel {(bits, hk, fp32, tn, thr)}"
      sm_sk = ri.exl3_smem_bytes(tn, bits, hk)
      return (va_tr, va_su, va_sv, K, N, (ksk, N // tn, ks, sm_sk, thr))

    def upgrade_exl3(proj):
      k, va_tr, va_su, va_sv, K, N, *_ = proj
      m = re.search(r"ILi(\d+)ELb([01])ELb([01])ELi2E", k.name)
      bits, hk, fp32 = int(m.group(1)), m.group(2) == "1", m.group(3) == "1"
      return make_fast_exl3_raw(bits, hk, fp32, va_tr, va_su, va_sv, K, N)

    def launch_fast_exl3(fproj, d_A, d_C, M):
      va_tr, va_su, va_sv, K, N, (ksk, nt, ks, sm, thr) = fproj
      r.ctx.launch(ksk, (nt, 1, ks), (thr, 1, 1), sm,
                   struct.pack("<QQQiiiIQQQQ", d_A, va_tr, d_C, M, K, N, 0, r.d_locks, va_su, 0, va_sv))

    for ld in r.layers:
      for pn in ("wq_du", "wk_dv", "wv_dv", "gate_attn", "wr_du", "wo_ud"):
        ld[pn] = upgrade_exl3(ld[pn])
    r.unembed = upgrade_exl3(r.unembed)
    r._exl3 = launch_fast_exl3

    # Upgraded Inkling-2 kernels
    k_swa_tc_sp = r.mod_ink.kernels["inkling_swa_attn_tc_split_rel_ind_f16"]
    k_swa_tc_rd = r.mod_ink.kernels["inkling_swa_attn_tc_reduce_sink_gate_f16"]
    k_ar_prep = r.mod_ink.kernels["inkling_ar_prep_msg_f32"]
    k_msg_down = r.mod_ink.kernels["inkling_msg_down_f32"]
    k_msg_up = r.mod_ink.kernels["inkling_msg_up_gate_f32"]
    k_role_rms = r.mod_ink.kernels["inkling_role_rmsnorm_f16"]
    k_rt_p1 = r.mod_ink.kernels["inkling_router_dots_p1"]
    k_rt_p2 = r.mod_ink.kernels["inkling_router_top8_p2"]
    k_cc_hist16 = r.mod_ink.kernels["inkling_causal_conv_hist_f16"]
    k_cc_hist32 = r.mod_ink.kernels["inkling_causal_conv_apply_hist_f32"]
    k_cc_commit = r.mod_ink.kernels["inkling_conv_tails_commit"]
    k_cap_stack = r.mod_ink.kernels["inkling_capture_tap_stack_f16"]
    k_cap_f16 = r.mod_ink.kernels["inkling_capture_tap_f16"]
    k_fnorm_mul = r.mod_ink.kernels["inkling_final_collapse_norm_multi_f16"]

    k_moe_grp_sl = r.mod_moe.kernels["inkling_moe_group_slots"]
    k_gmoe_f16 = [k for nm, k in r.mod_moe.kernels.items() if "exl3_moe_grouped_splitk_kernelILi3ELb1ELb0E" in nm][0]
    k_gmoe_f32 = [k for nm, k in r.mod_moe.kernels.items() if "exl3_moe_grouped_splitk_kernelILi3ELb1ELb1E" in nm][0]
    d_grp_meta = r.ctx.malloc(512 * 4)

    def launch_gmoe_exl3(moe_proj, k_gmoe, d_A, d_C, M, a_per_slot):
      va_tr, va_su, va_sv, K, N, stride_u16 = moe_proj
      smem = ri.exl3_smem_bytes(128, 3, True)
      ntiles = N // 128
      max_grps = M * r.TOPK
      params = struct.pack("<QQQQiiiiQQQQ", d_A, va_tr, d_C, d_grp_meta, r.TOPK, a_per_slot, K, N, stride_u16, r.d_locks, va_su, va_sv)
      r.ctx.launch(k_gmoe, (ntiles * max_grps, 1, 1), (128, 1, 1), smem, params)

    kv_rel_b8 = {}
    for kb, vb in [(16, 16), (8, 8), (4, 4), (4, 3), (4, 2), (3, 2), (2, 2)]:
      for nm, k in r.mod_ink.kernels.items():
        if "inkling_paged_attn_tc_h32_rel_b8_ind" in nm and f"ILi{kb}ELi{vb}EE" in nm:
          kv_rel_b8[(kb, vb)] = k

    swa_splits = 4
    d_mg_yr = r.ctx.malloc(3 * r.MAX_M * r.H * 4)
    d_mg_msg = r.ctx.malloc(3 * r.MAX_M * r.H * 4)
    d_mg_cat = r.ctx.malloc(3 * r.MAX_M * 2 * r.H * 2)
    d_mg_d = r.ctx.malloc(3 * r.MAX_M * 64 * 4)
    d_rt_sig = r.ctx.malloc(r.MAX_M * 128 * 4)
    d_rt_key = r.ctx.malloc(r.MAX_M * 128 * 4)
    d_fnorm_m = r.ctx.malloc(r.MAX_M * r.H * 2)
    d_logits_m = r.ctx.malloc(8 * r.N_VOCAB_PAD * 4)
    d_taps = r.ctx.malloc(r.MAX_M * 4 * r.H * 2)

    # Contiguous CausalConv tail & history slabs for <10us rollback/commit
    r.ctx.free(r.d_tails)
    r.ctx.synchronize()
    n_eff = len(r.schedule)
    c16, c32 = r.NKV * r.D, r.H
    n_f16, n_f32 = 2 * n_eff, 2 * n_eff
    d_tails_f16 = r.ctx.malloc(n_f16 * 3 * c16 * 2)
    d_hist_f16 = r.ctx.malloc(n_f16 * 11 * c16 * 2)
    d_tails_f32 = r.ctx.malloc(n_f32 * 3 * c32 * 4)
    d_hist_f32 = r.ctx.malloc(n_f32 * 11 * c32 * 4)
    r.tail_ptrs, hist_ptrs = [], []
    for i in range(n_eff):
      r.tail_ptrs.append((
        d_tails_f16 + (2 * i) * 3 * c16 * 2,
        d_tails_f16 + (2 * i + 1) * 3 * c16 * 2,
        d_tails_f32 + (2 * i) * 3 * c32 * 4,
        d_tails_f32 + (2 * i + 1) * 3 * c32 * 4,
      ))
      hist_ptrs.append((
        d_hist_f16 + (2 * i) * 11 * c16 * 2,
        d_hist_f16 + (2 * i + 1) * 11 * c16 * 2,
        d_hist_f32 + (2 * i) * 11 * c32 * 4,
        d_hist_f32 + (2 * i + 1) * 11 * c32 * 4,
      ))

    def reset_tails_v3():
      r.ctx.write_vram(d_tails_f16, bytes(n_f16 * 3 * c16 * 2))
      r.ctx.write_vram(d_tails_f32, bytes(n_f32 * 3 * c32 * 4))

    r.reset_tails = reset_tails_v3
    r.reset_tails()

    def alloc_kv_mixed(layer_bits, max_seq, n_sinks=8, n_recent=64, comp_a=0.65):
      r._free_graphs()
      num_pages = (max_seq + 31) // 32
      k_p, v_p, k_s, v_s, k_r, v_r, kb_l, vb_l, ca_l, ns_l, nr_l = ([] for _ in range(11))
      b = r.kv_arena
      for kb, vb in layer_bits:
        ca = 0.0 if (kb >= 8 and vb >= 8) else comp_a
        ns = 0 if (kb == 16 and vb == 16) else n_sinks
        nr = 0 if (kb == 16 and vb == 16) else n_recent
        kp_b = ri.align256(num_pages * r.NKV * ri.pg_bytes(kb))
        vp_b = ri.align256(num_pages * r.NKV * ri.pg_bytes(vb))
        ks_b = ri.align256(max(1, ns) * r.NKV * r.D * 2) if ns > 0 else 0
        kr_b = ri.align256(max(1, nr) * r.NKV * r.D * 2) if nr > 0 else 0
        k_p.append(b); b += kp_b
        v_p.append(b); b += vp_b
        if ns > 0:
          k_s.append(b); b += ks_b
          v_s.append(b); b += ks_b
        else:
          k_s.append(0); v_s.append(0)
        if nr > 0:
          k_r.append(b); b += kr_b
          v_r.append(b); b += kr_b
        else:
          k_r.append(0); v_r.append(0)
        kb_l.append(kb); vb_l.append(vb); ca_l.append(ca); ns_l.append(ns); nr_l.append(nr)
      total = b - r.kv_arena
      assert total <= r.kv_arena_bytes, f"KV {total / 1073741824:.2f} GiB > arena"
      r.kv_alloc = {
        "mixed": True, "layer_bits": layer_bits, "max_seq": max_seq, "total_bytes": total,
        "kp": k_p, "vp": v_p, "ks": k_s, "vs": v_s, "kr": k_r, "vr": v_r,
        "kb_l": kb_l, "vb_l": vb_l, "ca_l": ca_l, "ns_l": ns_l, "nr_l": nr_l,
      }
      return total

    def record_forward_v3(M: int, compute_mode: str = "last", capture_taps: bool = False, hist_conv: bool = False, glob_splits: int = 18):
      assert not r.ctx.pending
      kv = r.kv_alloc
      use_par = (M <= 8)
      r.ctx.launch(r.k_expand, (M, 1, 1), (256, 1, 1), 0,
                   struct.pack("<QQQiif", r.d_emb, r.d_embed_norm, r.d_stack, r.H, r.SLOTS, r.RMS_EPS))
      for (l, p_idx, eff_i, is_swa, slot_i) in r.schedule:
        ld = r.layers[l]
        later_pass = 1 if (ld["in_loop"] and p_idx > 0) else 0
        t_kc, t_vc, t_ac, t_mc = r.tail_ptrs[eff_i]
        h_kc, h_vc, h_ac, h_mc = hist_ptrs[eff_i]
        if l == r.CORE_START and later_pass:
          r.ctx.launch(r.k_restart, (M, 1, 1), (256, 1, 1), 0, struct.pack("<Qii", r.d_stack, r.H, r.SLOTS))

        attn_nb = (l + r.BS - 1) // r.BS
        n_q0 = 1 if is_swa else 3
        n_w = 1 if is_swa else 3
        n_roles = 3 if (not is_swa or later_pass) else 1
        if later_pass and use_par:
          r.ctx.launch(k_ar_prep, (M, n_roles, 1), (256, 1, 1), 0,
                       struct.pack("<QQQQQQiiiiif", r.d_stack, ld["aq"], ld["attn_msgq"], d_mg_yr, d_mg_msg, d_mg_cat,
                                   M, r.SLOTS, r.H, attn_nb, n_q0, r.RMS_EPS))
          r.ctx.launch(k_msg_down, (64, n_roles, 1), (128, 1, 1), 0, struct.pack("<QQQii", d_mg_cat, ld["attn_gdown"], d_mg_d, M, r.H))
          r.ctx.launch(k_msg_up, (72, n_roles, 1), (128, 1, 1), 0, struct.pack("<QQQQQii", d_mg_yr, d_mg_msg, d_mg_d, ld["attn_gforget"], ld["attn_ggain"], M, r.H))
          r.ctx.launch(k_role_rms, (M, n_roles, 1), (256, 1, 1), 0, struct.pack("<QQQiiif", d_mg_yr, ld["attn_nw"], r.d_roles, M, r.H, n_w, r.RMS_EPS))
        else:
          r.ctx.launch(r.k_ar_mix, (M, n_roles, 1), (256, 1, 1), 0,
                       struct.pack("<QQQQQQQQiiiiiiif", r.d_stack, ld["aq"], ld["attn_msgq"] if later_pass else 0, ld["attn_nw"],
                                   ld["attn_gdown"] if later_pass else 0, ld["attn_gforget"] if later_pass else 0, ld["attn_ggain"] if later_pass else 0,
                                   r.d_roles, M, r.SLOTS, r.H, attn_nb, n_q0, n_w, later_pass, r.RMS_EPS))

        x_q = r.d_roles
        x_k = r.d_roles + (M * r.H * 2 if n_roles == 3 else 0)
        x_v = r.d_roles + (2 * M * r.H * 2 if n_roles == 3 else 0)
        r._exl3(ld["wq_du"], x_q, r.d_q, M)
        r._exl3(ld["wk_dv"], x_k, r.d_k_raw, M)
        r._exl3(ld["wv_dv"], x_v, r.d_v_raw, M)
        r._exl3(ld["gate_attn"], x_q, r.d_g, M)
        r._exl3(ld["wr_du"], x_q, r.d_r, M)

        if is_swa:
          if hist_conv:
            r.ctx.launch(k_cc_hist16, (4, 1, 1), (256, 1, 1), 0, struct.pack("<QQQQQQiii", r.d_k_raw, t_kc, h_kc, ld["k_sconv_w"], 0, r.d_k, M, 1024, 128))
            r.ctx.launch(k_cc_hist16, (4, 1, 1), (256, 1, 1), 0, struct.pack("<QQQQQQiii", r.d_v_raw, t_vc, h_vc, ld["v_sconv_w"], 0, r.d_v, M, 1024, 128))
          else:
            r.ctx.launch(r.k_cconv_f16, (4, 1, 1), (256, 1, 1), 0, struct.pack("<QQQQQiii", r.d_k_raw, t_kc, ld["k_sconv_w"], 0, r.d_k, M, 1024, 128))
            r.ctx.launch(r.k_cconv_f16, (4, 1, 1), (256, 1, 1), 0, struct.pack("<QQQQQiii", r.d_v_raw, t_vc, ld["v_sconv_w"], 0, r.d_v, M, 1024, 128))
        else:
          r.ctx.launch(r.k_dyn_taps, (32, M, 1), (256, 1, 1), 0, struct.pack("<QQQi", x_k, ld["k_sconv_dp"], r.d_dtaps, r.H))
          if hist_conv:
            r.ctx.launch(k_cc_hist16, (4, 1, 1), (256, 1, 1), 0, struct.pack("<QQQQQQiii", r.d_k_raw, t_kc, h_kc, ld["k_sconv_w"], r.d_dtaps, r.d_k, M, 1024, 128))
          else:
            r.ctx.launch(r.k_cconv_f16, (4, 1, 1), (256, 1, 1), 0, struct.pack("<QQQQQiii", r.d_k_raw, t_kc, ld["k_sconv_w"], r.d_dtaps, r.d_k, M, 1024, 128))
          r.ctx.launch(r.k_dyn_taps, (32, M, 1), (256, 1, 1), 0, struct.pack("<QQQi", x_v, ld["v_sconv_dp"], r.d_dtaps, r.H))
          if hist_conv:
            r.ctx.launch(k_cc_hist16, (4, 1, 1), (256, 1, 1), 0, struct.pack("<QQQQQQiii", r.d_v_raw, t_vc, h_vc, ld["v_sconv_w"], r.d_dtaps, r.d_v, M, 1024, 128))
          else:
            r.ctx.launch(r.k_cconv_f16, (4, 1, 1), (256, 1, 1), 0, struct.pack("<QQQQQiii", r.d_v_raw, t_vc, ld["v_sconv_w"], r.d_dtaps, r.d_v, M, 1024, 128))

        r.ctx.launch(r.k_vnorm, (r.NKV, M, 1), (128, 1, 1), 0, struct.pack("<Qif", r.d_v, r.NKV, r.RMS_EPS))
        la = 0.0 if is_swa else r.LOG_ALPHA
        lf = r.LOG_FLOOR
        r.ctx.launch(r.k_hclip, (r.NQ, M, 1), (128, 1, 1), 0, struct.pack("<QQQiifff", r.d_q, ld["q_clip_sc"], r.d_state, r.NQ, r.D, r.QK_CLIP, la, lf))
        r.ctx.launch(r.k_hclip, (r.NKV, M, 1), (128, 1, 1), 0, struct.pack("<QQQiifff", r.d_k, 0, r.d_state, r.NKV, r.D, r.QK_CLIP, 0.0, lf))
        r.ctx.launch(r.k_hclip, (r.NQ, M, 1), (128, 1, 1), 0, struct.pack("<QQQiifff", r.d_r, ld["rel_clip_sc"], r.d_state, r.NQ, r.D_REL, r.REL_CLIP, la, lf))
        r.ctx.launch(r.k_sink_proj, (r.NQ, M, 1), (256, 1, 1), 0, struct.pack("<QQQi", x_q, ld["sink_w"], r.d_sinks, r.H))
        r.ctx.launch(r.k_rel_eval, (r.NQ, M, 1), (256, 1, 1), 0, struct.pack("<QQQii", r.d_r, ld["rel_bank"], r.d_reltb, r.NQ, r.REL_EXT))

        if is_swa:
          tot_kv = M * r.NKV * r.D
          r.ctx.launch(r.k_swa_st, ((tot_kv + 255) // 256, 1, 1), (256, 1, 1), 0,
                       struct.pack("<QQQQQiii", r.d_k, r.d_v, r.d_swa_k[slot_i], r.d_swa_v[slot_i], r.d_state, r.NKV, r.SWA_WIN, M))
          r.ctx.launch(k_swa_tc_sp, (r.NKV, swa_splits, M), (128, 1, 1), 0,
                       struct.pack("<QQQQQQQiiiif", r.d_q, r.d_swa_k[slot_i], r.d_swa_v[slot_i], r.d_reltb, r.d_part_o, r.d_part_ml, r.d_state,
                                   r.NQ, r.NKV, r.SWA_WIN, swa_splits, r.SM_SCALE))
          r.ctx.launch(k_swa_tc_rd, (r.NQ, M, 1), (32, 1, 1), 0,
                       struct.pack("<QQQQQii", r.d_part_o, r.d_part_ml, r.d_sinks, r.d_g, r.d_aout, r.NQ, swa_splits))
        else:
          kb, vb = kv["kb_l"][slot_i], kv["vb_l"][slot_i]
          ca, ns_i, nr_i = kv["ca_l"][slot_i], kv["ns_l"][slot_i], kv["nr_l"][slot_i]
          r.ctx.launch(r.kv_store_ind[(kb, vb)], (r.NKV, M, 1), (32, 1, 1), 0,
                       struct.pack("<QQQQQQQQQiiif", r.d_k, r.d_v, kv["kp"][slot_i], kv["vp"][slot_i],
                                   kv["ks"][slot_i], kv["vs"][slot_i], kv["kr"][slot_i], kv["vr"][slot_i], r.d_state, r.NKV, ns_i, nr_i, ca))
          if M > 1:
            m_blks = (M + 7) // 8
            r.ctx.launch(kv_rel_b8[(kb, vb)], (r.NKV, glob_splits, m_blks), (256, 1, 1), 0,
                         struct.pack("<QQQQQQQQQQQiiiiiiiff", r.d_q, kv["kp"][slot_i], kv["vp"][slot_i],
                                     kv["ks"][slot_i], kv["vs"][slot_i], kv["kr"][slot_i], kv["vr"][slot_i],
                                     r.d_reltb, r.d_part_o, r.d_part_ml, r.d_state, M, r.NQ, r.NKV, r.REL_EXT, ns_i, nr_i, glob_splits, r.SM_SCALE, ca))
          else:
            r.ctx.launch(r.kv_attn_ind[(kb, vb)], (r.NKV, glob_splits, 1), (128, 1, 1), 0,
                         struct.pack("<QQQQQQQQQQQiiiiiiff", r.d_q, kv["kp"][slot_i], kv["vp"][slot_i],
                                     kv["ks"][slot_i], kv["vs"][slot_i], kv["kr"][slot_i], kv["vr"][slot_i],
                                     r.d_reltb, r.d_part_o, r.d_part_ml, r.d_state, r.NQ, r.NKV, r.REL_EXT, ns_i, nr_i, glob_splits, r.SM_SCALE, ca))
          r.ctx.launch(r.k_glob_red, (r.NQ, M, 1), (32, 1, 1), 0,
                       struct.pack("<QQQQQii", r.d_part_o, r.d_part_ml, r.d_sinks, r.d_g, r.d_aout, r.NQ, glob_splits))

        r._exl3(ld["wo_ud"], r.d_aout, r.d_sub32, M)
        push_slot = (1 + attn_nb) if (l % r.BS == 0) else -1
        if hist_conv:
          r.ctx.launch(k_cc_hist32, (r.H // 256, 1, 1), (256, 1, 1), 0,
                       struct.pack("<QQQQQiiii", r.d_sub32, t_ac, h_ac, ld["attn_sconv_w"], r.d_stack, M, r.H, r.SLOTS, push_slot))
        else:
          r.ctx.launch(r.k_cconv_app, (r.H // 256, 1, 1), (256, 1, 1), 0,
                       struct.pack("<QQQQiiii", r.d_sub32, t_ac, ld["attn_sconv_w"], r.d_stack, M, r.H, r.SLOTS, push_slot))

        mlp_nb = l // r.BS + 1
        if later_pass and use_par:
          r.ctx.launch(k_ar_prep, (M, 1, 1), (256, 1, 1), 0,
                       struct.pack("<QQQQQQiiiiif", r.d_stack, ld["mq"], ld["mlp_msgq"], d_mg_yr, d_mg_msg, d_mg_cat,
                                   M, r.SLOTS, r.H, mlp_nb, 1, r.RMS_EPS))
          r.ctx.launch(k_msg_down, (64, 1, 1), (128, 1, 1), 0, struct.pack("<QQQii", d_mg_cat, ld["mlp_gdown"], d_mg_d, M, r.H))
          r.ctx.launch(k_msg_up, (72, 1, 1), (128, 1, 1), 0, struct.pack("<QQQQQii", d_mg_yr, d_mg_msg, d_mg_d, ld["mlp_gforget"], ld["mlp_ggain"], M, r.H))
          r.ctx.launch(k_role_rms, (M, 1, 1), (256, 1, 1), 0, struct.pack("<QQQiiif", d_mg_yr, ld["mlp_nw"], r.d_roles, M, r.H, 1, r.RMS_EPS))
        else:
          r.ctx.launch(r.k_ar_mix, (M, 1, 1), (256, 1, 1), 0,
                       struct.pack("<QQQQQQQQiiiiiiif", r.d_stack, ld["mq"], ld["mlp_msgq"] if later_pass else 0, ld["mlp_nw"],
                                   ld["mlp_gdown"] if later_pass else 0, ld["mlp_gforget"] if later_pass else 0, ld["mlp_ggain"] if later_pass else 0,
                                   r.d_roles, M, r.SLOTS, r.H, mlp_nb, 1, 1, later_pass, r.RMS_EPS))

        if use_par:
          r.ctx.launch(k_rt_p1, (32, 1, 1), (128, 1, 1), 0, struct.pack("<QQQQQii", r.d_roles, ld["router_w"], ld["router_b"], d_rt_sig, d_rt_key, M, r.H))
          r.ctx.launch(k_rt_p2, (M, 1, 1), (128, 1, 1), 0, struct.pack("<QQQQf", d_rt_sig, d_rt_key, r.d_topk_ids, r.d_topk_w, r.ROUTE_SCALE))
        else:
          r.ctx.launch(r.k_router, (M, 1, 1), (128, 1, 1), 0, struct.pack("<QQQQQif", r.d_roles, ld["router_w"], ld["router_b"], r.d_topk_ids, r.d_topk_w, r.H, r.ROUTE_SCALE))

        if M > 1:
          r.ctx.launch(k_moe_grp_sl, (1, 1, 1), (128, 1, 1), 0, struct.pack("<QQi", r.d_topk_ids, d_grp_meta, M * r.TOPK))
          launch_gmoe_exl3(ld["moe_gate_proj"], k_gmoe_f16, r.d_roles, r.d_mgate, M, 0)
          launch_gmoe_exl3(ld["moe_up_proj"], k_gmoe_f16, r.d_roles, r.d_mup, M, 0)
          n_m = M * r.TOPK * r.I
          r.ctx.launch(r.k_softcap_sw, ((n_m + 255) // 256, 1, 1), (256, 1, 1), 0, struct.pack("<QQQiff", r.d_mgate, r.d_mup, r.d_mgate, n_m, r.GATE_SC, r.UP_SC))
          launch_gmoe_exl3(ld["moe_down_proj"], k_gmoe_f32, r.d_mgate, r.d_mout, M, 1)
        else:
          r._moe_exl3(ld["moe_gate_proj"], r.k_moe_f16, r.d_roles, r.d_mgate, M, 0)
          r._moe_exl3(ld["moe_up_proj"], r.k_moe_f16, r.d_roles, r.d_mup, M, 0)
          n_m = M * r.TOPK * r.I
          r.ctx.launch(r.k_softcap_sw, ((n_m + 255) // 256, 1, 1), (256, 1, 1), 0, struct.pack("<QQQiff", r.d_mgate, r.d_mup, r.d_mgate, n_m, r.GATE_SC, r.UP_SC))
          r._moe_exl3(ld["moe_down_proj"], r.k_moe_f32, r.d_mgate, r.d_mout, M, 1)
        r.ctx.launch(r.k_moe_sum, (r.H // 256, M, 1), (256, 1, 1), 0, struct.pack("<QQQi", r.d_mout, r.d_topk_w, r.d_sub32, r.H))
        if hist_conv:
          r.ctx.launch(k_cc_hist32, (r.H // 256, 1, 1), (256, 1, 1), 0,
                       struct.pack("<QQQQQiiii", r.d_sub32, t_mc, h_mc, ld["mlp_sconv_w"], r.d_stack, M, r.H, r.SLOTS, -1))
        else:
          r.ctx.launch(r.k_cconv_app, (r.H // 256, 1, 1), (256, 1, 1), 0,
                       struct.pack("<QQQQiiii", r.d_sub32, t_mc, ld["mlp_sconv_w"], r.d_stack, M, r.H, r.SLOTS, -1))

        if capture_taps and eff_i in (4, 22, 40):
          tap_i = {4: 0, 22: 1, 40: 2}[eff_i]
          r.ctx.launch(k_cap_stack, ((M * r.H + 255) // 256, 1, 1), (256, 1, 1), 0,
                       struct.pack("<QQiiii", r.d_stack, d_taps, M, r.SLOTS, r.H, tap_i))

      if capture_taps or compute_mode == "all":
        r.ctx.launch(k_fnorm_mul, (M, 1, 1), (256, 1, 1), 0,
                     struct.pack("<QQQQiif", r.d_stack, r.d_out_query, r.d_final_norm, d_fnorm_m, r.SLOTS, r.H, r.RMS_EPS))
        if capture_taps:
          r.ctx.launch(k_cap_f16, ((M * r.H + 255) // 256, 1, 1), (256, 1, 1), 0,
                       struct.pack("<QQiii", d_fnorm_m, d_taps, M, r.H, 3))
        if compute_mode == "all":
          r._exl3(r.unembed, d_fnorm_m, d_logits_m, M)
          r.ctx.launch(r.k_argmax, (M, 1, 1), (512, 1, 1), 0,
                       struct.pack("<QQQiif", d_logits_m, r.d_out_id, r.d_out_val, r.V, r.N_VOCAB_PAD, r.SOFTCAP))
        elif compute_mode == "last":
          r._exl3(r.unembed, d_fnorm_m + (M - 1) * r.H * 2, r.d_logits, 1)
          r.ctx.launch(r.k_argmax, (1, 1, 1), (512, 1, 1), 0,
                       struct.pack("<QQQiif", r.d_logits, r.d_out_id, r.d_out_val, r.V, r.N_VOCAB_PAD, r.SOFTCAP))
      elif compute_mode == "last":
        r.ctx.launch(r.k_final_norm, (1, 1, 1), (256, 1, 1), 0,
                     struct.pack("<QQQQiiif", r.d_stack, r.d_out_query, r.d_final_norm, r.d_fnorm_x, M - 1, r.SLOTS, r.H, r.RMS_EPS))
        r._exl3(r.unembed, r.d_fnorm_x, r.d_logits, 1)
        r.ctx.launch(r.k_argmax, (1, 1, 1), (512, 1, 1), 0,
                     struct.pack("<QQQiif", r.d_logits, r.d_out_id, r.d_out_val, r.V, r.N_VOCAB_PAD, r.SOFTCAP))

    def get_graph_v3(M: int, compute_mode: str = "last", capture_taps: bool = False, hist_conv: bool = False, glob_splits: int = 18):
      key = ("v3", M, compute_mode, capture_taps, hist_conv, glob_splits, tuple(r.kv_alloc["layer_bits"]))
      if key not in r.graphs:
        record_forward_v3(M, compute_mode, capture_taps, hist_conv, glob_splits)
        recs, r.ctx.pending = r.ctx.pending, []
        sz = sum(r.ctx._rec_size(x) for x in recs)
        va = r.ctx.malloc(sz)
        r.ctx.write_vram(va, r.ctx._layout(recs, va))
        r.graphs[key] = va
      return r.graphs[key]

    self.get_graph_v3 = get_graph_v3
    r.get_graph = lambda M, cl: get_graph_v3(M, "last" if cl else "none", False, False, 18)

    # Load bundled 3-layer MTP/DFlare + MarkovHead
    root_cfg = json.loads((r.model_dir / "config.json").read_text())
    mc = root_cfg["mtp_config"]
    self.mH, self.mI, self.mNL = mc["hidden_size"], mc["intermediate_size"], mc["num_hidden_layers"]
    self.mNQ, self.mNKV, self.mD = mc["num_attention_heads"], mc["num_key_value_heads"], mc["head_dim"]
    self.mBLK, self.mRANK, self.mSWA = mc["block_size"], mc["markov_rank"], mc["sliding_window_size"]
    self.mLOCAL = set(mc["local_layer_ids"])
    self.mEPS, self.mROPE = float(mc["rms_norm_eps"]), float(mc["rope_theta"])
    self.mSCALE = 1.0 / math.sqrt(self.mD)

    self.k_fuse_taps = mod_mtp.kernels["mtp_fuse_taps_rmsnorm_f16"]
    self.k_fuse_head = mod_mtp.kernels["mtp_fuse_committed_head_f32"]
    self.k_build_in = mod_mtp.kernels["mtp_build_block_in_f32"]
    self.k_rms16 = mod_mtp.kernels["mtp_rmsnorm_f32_to_f16"]
    self.k_fnorm_t = mod_mtp.kernels["mtp_final_norm_tail_f32"]
    self.k_add32 = mod_mtp.kernels["mtp_add_f32"]
    self.k_silu = mod_mtp.kernels["mtp_silu_mul_f16"]
    self.k_qkr_ind = mod_mtp.kernels["mtp_head_rmsnorm_rope_ind_f16"]
    self.k_swa_nc = mod_mtp.kernels["mtp_swa_attn_noncausal_ind_f16"]
    self.k_glob_mrg = mod_mtp.kernels["mtp_global_reduce_with_block_f16"]
    self.k_mk_terms = mod_mtp.kernels["mtp_markov_block_terms_f32"]
    self.k_mk_z = mod_mtp.kernels["mtp_markov_z_step_f32"]
    self.k_mk_y = mod_mtp.kernels["mtp_markov_y_step_f16"]
    self.k_argmax_st = mod_mtp.kernels["mtp_argmax_store_i32"]
    self.k_rot_q = mod_kv.kernels["paged_h32_rot_q_f16"]
    self.k_cc_commit = k_cc_commit
    self.d_taps = d_taps
    self.d_tails_f16, self.d_hist_f16, self.n_f16, self.c16 = d_tails_f16, d_hist_f16, n_f16, c16
    self.d_tails_f32, self.d_hist_f32, self.n_f32, self.c32 = d_tails_f32, d_hist_f32, n_f32, c32
    self.launch_fast_exl3 = launch_fast_exl3

    self.kv_st_ind, self.kv_w8_ind = {}, {}
    for kb, vb in [(4, 4), (3, 2), (2, 2)]:
      for nm, k in mod_kv.kernels.items():
        if "paged_kv_store_h32_ind" in nm and f"ILi{kb}ELi{vb}EE" in nm:
          self.kv_st_ind[(kb, vb)] = k
        if "paged_attn_tc_h32_warp8_ind" in nm and f"ILi{kb}ELi{vb}EE" in nm:
          self.kv_w8_ind[(kb, vb)] = k

    parts = []
    def put(raw: bytes):
      off = sum(len(x) for x in parts)
      pad = ri.align256(len(raw)) - len(raw)
      parts.append(raw + bytes(pad))
      return off

    fw = ri.bf16_to_f32(r.st.read_bytes("fuse_weight")[0]).reshape(4, 4)
    fw_e = np.exp(fw - fw.max(axis=-1, keepdims=True))
    alpha = (fw_e / fw_e.sum(axis=-1, keepdims=True)).astype(np.float32)
    off_alpha = put(alpha.tobytes())
    off_mask = put(ri.bf16_to_f32(r.st.read_bytes("mask_embed")[0]).tobytes())
    off_norm = put(ri.bf16_to_f32(r.st.read_bytes("norm.weight")[0]).tobytes())

    lay_specs = []
    for l in range(self.mNL):
      lk = f"layers.{l}"
      sp = {"local": l in self.mLOCAL}
      for nk, sk in [
        ("df_n", f"{lk}.dflare_norm.weight"), ("in_n", f"{lk}.input_layernorm.weight"),
        ("pa_n", f"{lk}.post_attention_layernorm.weight"), ("q_n", f"{lk}.self_attn.q_norm.weight"),
        ("k_n", f"{lk}.self_attn.k_norm.weight"), ("kc_n", f"{lk}.self_attn.k_norm_ctx.weight"),
      ]:
        sp[nk] = put(ri.bf16_to_f32(r.st.read_bytes(sk)[0]).tobytes())
      sp["projs"] = {}
      for pn, fp32 in [
        ("self_attn.q_proj", False), ("self_attn.k_proj", False), ("self_attn.v_proj", False),
        ("self_attn.k_proj_ctx", False), ("self_attn.v_proj_ctx", False), ("self_attn.o_proj", True),
        ("mlp.gate_proj", False), ("mlp.up_proj", False), ("mlp.down_proj", True),
      ]:
        tr_b, _, tr_sh = r.st.read_bytes(f"{lk}.{pn}.trellis")
        su_b, _, _ = r.st.read_bytes(f"{lk}.{pn}.suh")
        sv_b, _, _ = r.st.read_bytes(f"{lk}.{pn}.svh")
        K, N, w16 = tr_sh[0] * 16, tr_sh[1] * 16, tr_sh[2]
        bits, hk = w16 // 16, (w16 % 16) == 8
        sp["projs"][pn] = (bits, hk, fp32, put(tr_b), put(su_b), put(sv_b), K, N)
      lay_specs.append(sp)

    off_mk_dfn = put(ri.bf16_to_f32(r.st.read_bytes("markov_head.dflare_norm.weight")[0]).tobytes())
    off_mk_w1 = put(r.st.read_bytes("markov_head.markov_w1.weight")[0])
    rnn_b, _, rnn_sh = r.st.read_bytes("markov_head.rnn_proj.weight")
    rnn_f32 = ri.f16_to_f32(rnn_b).reshape(rnn_sh)
    off_mk_wstep = put(np.ascontiguousarray(rnn_f32[:, :2 * self.mRANK], dtype=np.float32).tobytes())
    off_mk_wblock = put(np.ascontiguousarray(rnn_f32[:, 2 * self.mRANK:], dtype=np.float32).tobytes())
    off_mk_brnn = put(ri.f16_to_f32(r.st.read_bytes("markov_head.rnn_proj.bias")[0]).tobytes())
    off_mk_wout = put(ri.f16_to_f32(r.st.read_bytes("markov_head.hidden_out.weight")[0]).tobytes())
    off_mk_bout = put(ri.f16_to_f32(r.st.read_bytes("markov_head.hidden_out.bias")[0]).tobytes())

    blob = b"".join(parts)
    self.d_mtp_slab = r.ctx.malloc(len(blob))
    for pos in range(0, len(blob), 32 * 1024 * 1024):
      r.ctx.write_vram(self.d_mtp_slab + pos, blob[pos:pos + 32 * 1024 * 1024])
    B = self.d_mtp_slab
    self.d_alpha = [B + off_alpha + i * 16 for i in range(4)]
    self.d_mask, self.d_norm = B + off_mask, B + off_norm
    self.d_mk_dfn, self.d_mk_w1 = B + off_mk_dfn, B + off_mk_w1
    self.d_mk_wstep, self.d_mk_wblock = B + off_mk_wstep, B + off_mk_wblock
    self.d_mk_brnn, self.d_mk_wout, self.d_mk_bout = B + off_mk_brnn, B + off_mk_wout, B + off_mk_bout
    self.mtp_layers = []
    for sp in lay_specs:
      ld = {"local": sp["local"]}
      for nk in ("df_n", "in_n", "pa_n", "q_n", "k_n", "kc_n"):
        ld[nk] = B + sp[nk]
      ld["projs"] = {
        pn: make_fast_exl3_raw(bits, hk, fp32, B + otr, B + osu, B + osv, K, N)
        for pn, (bits, hk, fp32, otr, osu, osv, K, N) in sp["projs"].items()
      }
      self.mtp_layers.append(ld)

    swa_b = self.mSWA * self.mNKV * self.mD * 2
    self.d_mswa_slab = r.ctx.malloc(4 * swa_b)
    self.d_mswa_k = {0: self.d_mswa_slab, 2: self.d_mswa_slab + 2 * swa_b}
    self.d_mswa_v = {0: self.d_mswa_slab + swa_b, 2: self.d_mswa_slab + 3 * swa_b}

    self.upd_graphs, self.draft_graphs = {}, {}
    num_pages = (max_ctx + 31) // 32
    kp_b = ri.align256(num_pages * self.mNKV * ri.pg_bytes(3))
    vp_b = ri.align256(num_pages * self.mNKV * ri.pg_bytes(2))
    ks_b = ri.align256(8 * self.mNKV * self.mD * 2)
    kr_b = ri.align256(64 * self.mNKV * self.mD * 2)
    gkv_tot = kp_b + vp_b + 2 * ks_b + 2 * kr_b
    b = r.ctx.malloc(gkv_tot)
    self.d_gkv_arena = b
    self.gkv = {
      "kb": 3, "vb": 2, "ns": 8, "nr": 64, "ca": 0.65,
      "kp": b, "vp": b + kp_b, "ks": b + kp_b + vp_b, "vs": b + kp_b + vp_b + ks_b,
      "kr": b + kp_b + vp_b + 2 * ks_b, "vr": b + kp_b + vp_b + 2 * ks_b + kr_b,
    }

    self.d_anchor_emb = r.ctx.malloc(self.mH * 4)
    self.d_res = r.ctx.malloc(self.mBLK * self.mH * 4)
    self.d_x16 = r.ctx.malloc(r.MAX_M * self.mH * 2)
    self.d_q = r.ctx.malloc(self.mBLK * self.mNQ * self.mD * 2)
    self.d_qrot = r.ctx.malloc(self.mBLK * self.mNQ * self.mD * 2)
    self.d_k = r.ctx.malloc(r.MAX_M * self.mNKV * self.mD * 2)
    self.d_v = r.ctx.malloc(r.MAX_M * self.mNKV * self.mD * 2)
    self.d_ao = r.ctx.malloc(self.mBLK * self.mNQ * self.mD * 2)
    self.d_sub32 = r.ctx.malloc(self.mBLK * self.mH * 4)
    self.d_mg = r.ctx.malloc(self.mBLK * self.mI * 2)
    self.d_mu = r.ctx.malloc(self.mBLK * self.mI * 2)
    self.d_hid = r.ctx.malloc((self.mBLK - 1) * self.mH * 4)
    self.d_comm = r.ctx.malloc(self.mH * 4)
    self.d_terms = r.ctx.malloc((self.mBLK - 1) * 3 * self.mRANK * 4)
    self.d_mstate = r.ctx.malloc(self.mRANK * 4)
    self.d_mz = r.ctx.malloc(3 * self.mRANK * 4)
    self.d_my16 = r.ctx.malloc(self.mH * 2)
    self.d_io_va, self.d_io_off = r.ctx.mapped_alloc(4096)
    self.d_state = self.d_io_va
    self.d_draft_ids = self.d_io_va + 64

    lbits_map = {
      "q4": [(4, 4)] * 8,
      "k3v2": [(3, 2)] * 8,
      "k2v2": [(2, 2)] * 8,
      "hybrid": self.HYBRID_PASS,
    }
    alloc_kv_mixed(lbits_map[kv_mode.lower()], max_ctx)
    self.glob_splits = 18
    get_graph_v3(verify_k, "all", True, True, self.glob_splits)
    self._get_draft_graph(self.glob_splits, verify_k)
    for k in range(1, verify_k + 1):
      self._get_commit_upd_graph(k, True)

  def _get_commit_upd_graph(self, n_tok: int, do_conv_commit: bool):
    key = (n_tok, do_conv_commit)
    if key in self.upd_graphs:
      return self.upd_graphs[key]
    r, g = self.r, self.gkv
    assert not r.ctx.pending
    if do_conv_commit:
      r.ctx.launch(self.k_cc_commit, ((max(self.n_f16 * self.c16, self.n_f32 * self.c32) + 255) // 256, 1, 1), (256, 1, 1), 0,
                   struct.pack("<QQiiQQiii", self.d_tails_f16, self.d_hist_f16, self.n_f16, self.c16,
                               self.d_tails_f32, self.d_hist_f32, self.n_f32, self.c32, n_tok))
    r.ctx.launch(self.k_fuse_head, (1, 1, 1), (256, 1, 1), 0,
                 struct.pack("<QQQQiif", self.d_taps, self.d_alpha[3], self.d_mk_dfn, self.d_comm, n_tok - 1, self.mH, self.mEPS))
    tot_kv = n_tok * self.mNKV * self.mD
    for l in range(self.mNL):
      ld = self.mtp_layers[l]
      r.ctx.launch(self.k_fuse_taps, (n_tok, 1, 1), (256, 1, 1), 0,
                   struct.pack("<QQQQif", self.d_taps, self.d_alpha[l], ld["df_n"], self.d_x16, self.mH, self.mEPS))
      self.launch_fast_exl3(ld["projs"]["self_attn.k_proj_ctx"], self.d_x16, self.d_k, n_tok)
      self.launch_fast_exl3(ld["projs"]["self_attn.v_proj_ctx"], self.d_x16, self.d_v, n_tok)
      r.ctx.launch(self.k_qkr_ind, (self.mNKV, n_tok, 1), (64, 1, 1), 0,
                   struct.pack("<QQQiff", self.d_k, ld["kc_n"], self.d_state, self.mNKV, self.mEPS, self.mROPE))
      if ld["local"]:
        r.ctx.launch(r.k_swa_st, ((tot_kv + 255) // 256, 1, 1), (256, 1, 1), 0,
                     struct.pack("<QQQQQiii", self.d_k, self.d_v, self.d_mswa_k[l], self.d_mswa_v[l], self.d_state, self.mNKV, self.mSWA, n_tok))
      else:
        r.ctx.launch(self.kv_st_ind[(g["kb"], g["vb"])], (self.mNKV, n_tok, 1), (32, 1, 1), 0,
                     struct.pack("<QQQQQQQQQiiif", self.d_k, self.d_v, g["kp"], g["vp"], g["ks"], g["vs"], g["kr"], g["vr"],
                                 self.d_state, self.mNKV, g["ns"], g["nr"], g["ca"]))
    recs, r.ctx.pending = r.ctx.pending, []
    sz = sum(r.ctx._rec_size(x) for x in recs)
    va = r.ctx.malloc(sz)
    r.ctx.write_vram(va, r.ctx._layout(recs, va))
    self.upd_graphs[key] = va
    return va

  def _commit_and_update_kv(self, n_tok: int, pos0: int, do_conv_commit: bool):
    r = self.r
    gva = self._get_commit_upd_graph(n_tok, do_conv_commit)
    r.ctx.mapped_mv[self.d_io_off:self.d_io_off + 16] = struct.pack("<iiii", pos0, pos0 + n_tok, 0, 0)
    r.ctx._submit(r.ctx._pushbuf(gva))
    r.ctx.synchronize()

  def _get_draft_graph(self, g_splits: int, verify_k: int):
    key = (g_splits, verify_k)
    if key in self.draft_graphs:
      return self.draft_graphs[key]
    r, g = self.r, self.gkv
    assert not r.ctx.pending
    M = self.mBLK
    steps = verify_k - 1
    r.ctx.launch(self.k_build_in, (M, 1, 1), (256, 1, 1), 0,
                 struct.pack("<QQQQif", self.d_anchor_emb, r.d_embed_norm, self.d_mask, self.d_res, self.mH, r.RMS_EPS))
    for l in range(self.mNL):
      ld = self.mtp_layers[l]
      r.ctx.launch(self.k_rms16, (M, 1, 1), (256, 1, 1), 0, struct.pack("<QQQif", self.d_res, ld["in_n"], self.d_x16, self.mH, self.mEPS))
      self.launch_fast_exl3(ld["projs"]["self_attn.q_proj"], self.d_x16, self.d_q, M)
      self.launch_fast_exl3(ld["projs"]["self_attn.k_proj"], self.d_x16, self.d_k, M)
      self.launch_fast_exl3(ld["projs"]["self_attn.v_proj"], self.d_x16, self.d_v, M)
      r.ctx.launch(self.k_qkr_ind, (self.mNQ, M, 1), (64, 1, 1), 0, struct.pack("<QQQiff", self.d_q, ld["q_n"], self.d_state, self.mNQ, self.mEPS, self.mROPE))
      r.ctx.launch(self.k_qkr_ind, (self.mNKV, M, 1), (64, 1, 1), 0, struct.pack("<QQQiff", self.d_k, ld["k_n"], self.d_state, self.mNKV, self.mEPS, self.mROPE))
      if ld["local"]:
        r.ctx.launch(self.k_swa_nc, (self.mNQ, M, 1), (128, 1, 1), 0,
                     struct.pack("<QQQQQQQiiiif", self.d_q, self.d_k, self.d_v, self.d_mswa_k[l], self.d_mswa_v[l], self.d_ao,
                                 self.d_state, self.mNQ, self.mNKV, self.mSWA, M, self.mSCALE))
      else:
        r.ctx.launch(self.k_rot_q, (self.mNQ, M, 1), (32, 1, 1), 0, struct.pack("<QQif", self.d_q, self.d_qrot, self.mNQ, self.mSCALE))
        r.ctx.launch(self.kv_w8_ind[(g["kb"], g["vb"])], (self.mNKV, g_splits, 1), (256, 1, 1), 0,
                     struct.pack("<QQQQQQQQQQiiiiiif", self.d_qrot, g["kp"], g["vp"], g["ks"], g["vs"], g["kr"], g["vr"],
                                 r.d_part_o, r.d_part_ml, self.d_state, M, self.mNQ, self.mNKV, g["ns"], g["nr"], g_splits, g["ca"]))
        r.ctx.launch(self.k_glob_mrg, (self.mNQ, M, 1), (32, 1, 1), 0,
                     struct.pack("<QQQQQQiiiif", r.d_part_o, r.d_part_ml, self.d_q, self.d_k, self.d_v, self.d_ao,
                                 self.mNQ, self.mNKV, g_splits, M, self.mSCALE))
      self.launch_fast_exl3(ld["projs"]["self_attn.o_proj"], self.d_ao, self.d_sub32, M)
      r.ctx.launch(self.k_add32, ((M * self.mH + 255) // 256, 1, 1), (256, 1, 1), 0, struct.pack("<QQi", self.d_res, self.d_sub32, M * self.mH))

      r.ctx.launch(self.k_rms16, (M, 1, 1), (256, 1, 1), 0, struct.pack("<QQQif", self.d_res, ld["pa_n"], self.d_x16, self.mH, self.mEPS))
      self.launch_fast_exl3(ld["projs"]["mlp.gate_proj"], self.d_x16, self.d_mg, M)
      self.launch_fast_exl3(ld["projs"]["mlp.up_proj"], self.d_x16, self.d_mu, M)
      r.ctx.launch(self.k_silu, ((M * self.mI + 255) // 256, 1, 1), (256, 1, 1), 0, struct.pack("<QQQi", self.d_mg, self.d_mu, self.d_mg, M * self.mI))
      self.launch_fast_exl3(ld["projs"]["mlp.down_proj"], self.d_mg, self.d_sub32, M)
      r.ctx.launch(self.k_add32, ((M * self.mH + 255) // 256, 1, 1), (256, 1, 1), 0, struct.pack("<QQi", self.d_res, self.d_sub32, M * self.mH))

    r.ctx.launch(self.k_fnorm_t, (steps, 1, 1), (256, 1, 1), 0, struct.pack("<QQQif", self.d_res, self.d_norm, self.d_hid, self.mH, self.mEPS))
    r.ctx.launch(self.k_mk_terms, (3 * self.mRANK // 4, 1, 1), (128, 1, 1), 0,
                 struct.pack("<QQQQQiii", self.d_hid, self.d_comm, self.d_mk_wblock, self.d_mk_brnn, self.d_terms, steps, self.mH, 3 * self.mRANK))
    for st in range(steps):
      r.ctx.launch(self.k_mk_z, (3 * self.mRANK // 4, 1, 1), (128, 1, 1), 0,
                   struct.pack("<QQQQQQii", self.d_mstate, self.d_draft_ids, self.d_terms, self.d_mk_w1, self.d_mk_wstep, self.d_mz, st, self.mRANK))
      r.ctx.launch(self.k_mk_y, ((self.mH + 7) // 8, 1, 1), (256, 1, 1), 0,
                   struct.pack("<QQQQQQiii", self.d_mstate, self.d_mz, self.d_hid, self.d_mk_wout, self.d_mk_bout, self.d_my16, st, self.mRANK, self.mH))
      self.launch_fast_exl3(r.unembed, self.d_my16, r.d_logits, 1)
      r.ctx.launch(self.k_argmax_st, (1, 1, 1), (512, 1, 1), 0, struct.pack("<QQii", r.d_logits, self.d_draft_ids, st, r.V))

    recs, r.ctx.pending = r.ctx.pending, []
    sz = sum(r.ctx._rec_size(x) for x in recs)
    va = r.ctx.malloc(sz)
    r.ctx.write_vram(va, r.ctx._layout(recs, va))
    self.draft_graphs[key] = va
    return va

  def _draft_block(self, anchor_id: int, ctx_len: int):
    r = self.r
    gva = self._get_draft_graph(self.glob_splits, self.verify_k)
    emb0 = r.lookup_embed([anchor_id])
    r.ctx.mapped_mv[self.d_io_off:self.d_io_off + 16] = struct.pack("<iiii", ctx_len, ctx_len, 1, 0)
    r.ctx.mapped_mv[self.d_io_off + 64:self.d_io_off + 68] = struct.pack("<i", anchor_id)
    r.ctx.ace.h2d(self.d_anchor_emb, emb0.tobytes())
    r.ctx._submit(r.ctx._pushbuf(gva))
    r.ctx.synchronize()
    return list(struct.unpack(f"<{self.verify_k}i", bytes(r.ctx.mapped_mv[self.d_io_off + 64:self.d_io_off + 64 + 4 * self.verify_k])))

  def _format_messages(self, messages, effort: str = "0.2"):
    segs = []
    has_sys = False
    for m in messages:
      role = m.get("role", "user")
      content = m.get("content", "")
      if isinstance(content, list):
        content = "\n".join(c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text")
      if role == "system":
        has_sys = True
        segs.append(f"<|message_system|><|content_text|>Thinking effort level: {effort}\n{content}<|end_message|>")
      elif role == "assistant":
        segs.append(f"<|message_assistant|><|content_text|>{content}<|end_message|>")
      else:
        segs.append(f"<|message_user|><|content_text|>{content}<|end_message|>")
    if not has_sys:
      segs.insert(0, f"<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|>")
    return self.r.tok.encode("".join(segs), add_special_tokens=False).ids

  def generate_chat(self, messages, max_tokens: int = 256):
    r = self.r
    prompt_ids = self._format_messages(messages)
    with self.lock:
      r.reset_tails()
      vk = self.verify_k
      t_pf0 = time.perf_counter()
      n = len(prompt_ids)
      for off in range(0, n, 8):
        chunk = prompt_ids[off:off + 8]
        m = len(chunk)
        is_last = (off + m == n)
        gva = self.get_graph_v3(m, "last" if is_last else "none", self.spec, False, self.glob_splits)
        emb = r.lookup_embed(chunk)
        r.ctx.mapped_mv[r.d_io_off:r.d_io_off + 16] = struct.pack("<iiii", off, off + m, 0, 0)
        r.ctx.ace.h2d(r.d_emb, emb.tobytes())
        r.ctx._submit(r.ctx._pushbuf(gva))
        r.ctx.synchronize()
        if self.spec:
          self._commit_and_update_kv(m, off, do_conv_commit=False)
      t_pf = max(1e-6, time.perf_counter() - t_pf0)
      anchor = struct.unpack("<i", bytes(r.ctx.mapped_mv[r.d_io_off + 64:r.d_io_off + 68]))[0]
      gen = [anchor]
      ctx_len = n
      t_dec0 = time.perf_counter()
      if self.spec:
        g_ver = self.get_graph_v3(vk, "all", True, True, self.glob_splits)
        while len(gen) < max_tokens and anchor not in r.EOS_IDS:
          draft = self._draft_block(anchor, ctx_len)
          emb = r.lookup_embed(draft)
          r.ctx.mapped_mv[r.d_io_off:r.d_io_off + 16] = struct.pack("<iiii", ctx_len, ctx_len + vk, 0, 0)
          r.ctx.ace.h2d(r.d_emb, emb.tobytes())
          r.ctx._submit(r.ctx._pushbuf(g_ver))
          r.ctx.synchronize()
          preds = list(struct.unpack(f"<{vk}i", bytes(r.ctx.mapped_mv[r.d_io_off + 64:r.d_io_off + 64 + 4 * vk])))
          n_acc = 1
          while n_acc < vk and preds[n_acc - 1] == draft[n_acc]:
            n_acc += 1
          nxt_tok = preds[n_acc - 1]
          self._commit_and_update_kv(n_acc, ctx_len, do_conv_commit=True)
          for i in range(1, n_acc):
            if len(gen) < max_tokens:
              gen.append(draft[i])
          if len(gen) < max_tokens:
            gen.append(nxt_tok)
          ctx_len += n_acc
          anchor = nxt_tok
      else:
        while len(gen) < max_tokens and anchor not in r.EOS_IDS:
          anchor = r.step(anchor, ctx_len)
          ctx_len += 1
          gen.append(anchor)
      t_dec = max(1e-6, time.perf_counter() - t_dec0)
      text = r.tok.decode(gen, skip_special_tokens=True)
      return text, len(gen), max(1, len(gen) - 1) / t_dec, n / t_pf


def main():
  ap = argparse.ArgumentParser(description="RTX 5060 Ti 16GB USB4 EXL3 V3 Max OpenAI-compatible server")
  ap.add_argument("--model", required=True, choices=["muse-glimmer", "inkling-2-mini"])
  ap.add_argument("--model-dir", required=True, type=Path)
  ap.add_argument("--draft-dir", type=Path, default=None)
  ap.add_argument("--served-name", default=None)
  ap.add_argument("--kv", default="k3v2", choices=["q4", "k4v3", "k3v2", "k2v2", "hybrid"])
  ap.add_argument("--max-ctx", type=int, default=204800)
  ap.add_argument("--verify-k", type=int, default=5, help="Inkling-2-Mini MTP verify width (optimal=5)")
  ap.add_argument("--no-spec", action="store_true", help="Disable speculative decoding")
  ap.add_argument("--host", default="127.0.0.1")
  ap.add_argument("--port", type=int, default=8080)
  args = ap.parse_args()

  _patch_cubin_paths(CUBINS)

  served = args.served_name or args.model
  if args.model == "muse-glimmer":
    assert args.draft_dir is not None, "--draft-dir is required for muse-glimmer DFlash-2"
    engine = MuseEngine(args.model_dir, args.draft_dir, args.kv, args.max_ctx, served, spec=not args.no_spec)
  else:
    engine = InklingEngine(args.model_dir, args.kv, args.max_ctx, served, verify_k=args.verify_k, spec=not args.no_spec)

  class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
      body = json.dumps(obj).encode()
      self.send_response(code)
      self.send_header("Content-Type", "application/json")
      self.send_header("Content-Length", str(len(body)))
      self.end_headers()
      self.wfile.write(body)

    def do_GET(self):
      if self.path in ("/health", "/v1/health"):
        return self._send(200, {"status": "ok", "model": served})
      if self.path == "/v1/models":
        return self._send(200, {"object": "list", "data": [{"id": served, "object": "model"}]})
      self._send(404, {"error": "not found"})

    def do_POST(self):
      if self.path != "/v1/chat/completions":
        return self._send(404, {"error": "not found"})
      n = int(self.headers.get("Content-Length", "0"))
      req = json.loads(self.rfile.read(n).decode())
      max_tok = int(req.get("max_tokens") or req.get("max_completion_tokens") or 256)
      text, n_tok, dec_tps, pf_tps = engine.generate_chat(req.get("messages", []), max_tok)
      cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
      now = int(time.time())
      if req.get("stream"):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        chunk = {
          "id": cid, "object": "chat.completion.chunk", "created": now, "model": served,
          "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        }
        self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())
        return
      self._send(200, {
        "id": cid, "object": "chat.completion", "created": now, "model": served,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"completion_tokens": n_tok, "decode_tps": round(dec_tps, 2), "prefill_tps": round(pf_tps, 1)},
      })

  srv = ThreadingHTTPServer((args.host, args.port), Handler)
  print(f"[rtx5060ti-exl3-usb] Serving {served} on http://{args.host}:{args.port}/v1 (ctx={args.max_ctx}, kv={args.kv}, spec={not args.no_spec})", flush=True)
  srv.serve_forever()


if __name__ == "__main__":
  main()
