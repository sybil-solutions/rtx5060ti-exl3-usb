import json, math, struct, time
import numpy as np
import tgcu
from run_muse_glimmer import MuseGlimmerRunner, exl3_smem_bytes
from run_muse_dflash2 import MuseDFlash2Runner

tgt = MuseGlimmerRunner()
# Use 2.8 GiB KV arena (fits 1M K3V2 = 2.33 GiB + 200k Q4 = 0.70 GiB alongside 9.75 GiB target + 1.05 GiB DFlash-2!)
tgt.ctx.free(tgt.kv_arena); tgt.ctx.synchronize()
tgt.kv_arena_bytes = int(2.75 * 1073741824)
tgt.kv_arena = tgt.ctx.malloc(tgt.kv_arena_bytes)

# Upgrade d_locks to 24 MiB zeroed + allocate 16 MiB zeroed GEMV workspace!
tgt.ctx.free(tgt.d_locks); tgt.ctx.synchronize()
tgt.d_locks = tgt.ctx.malloc(24 * 1024 * 1024)
tgt.ctx.write_vram(tgt.d_locks, b"\x00" * (4 * 1024 * 1024))
d_ws = tgt.ctx.malloc(16 * 1024 * 1024)
tgt.ctx.write_vram(d_ws, b"\x00" * (256 * 1024))

# Load supercharged EXL3 cubins!
mod_sk   = tgcu.Module(tgt.ctx, open("/Users/sero/b5060/exl3_splitk_sm120.cubin", "rb").read())
mod_fp32 = tgcu.Module(tgt.ctx, open("/Users/sero/b5060/exl3_gemv_fp32_sm120.cubin", "rb").read())
mod_i8   = tgcu.Module(tgt.ctx, open("/Users/sero/b5060/exl3_gemv_int8_sq_sm120.cubin", "rb").read())

def find_sk(bits, hk, fp32, tn, thr):
  tag = f"ILi{bits}E{'Lb1' if hk else 'Lb0'}E{'Lb1' if fp32 else 'Lb0'}ELi2ELi{tn}ELi4E"
  for nm, k in mod_sk.kernels.items():
    if tag in nm and f"ELi{thr}E" in nm: return k
  raise KeyError((bits, hk, fp32, tn, thr))

def find_fp32(bits, fp32):
  tag = f"21exl3_gemv_fp32_kernelILi{bits}E{'Lb1' if fp32 else 'Lb0'}E"
  for nm, k in mod_fp32.kernels.items():
    if tag in nm: return k
  raise KeyError((bits, fp32))

def find_i8(bits, hk, M, fp32, res=True):
  tag = f"ILi{bits}ELi{M}E{'Lb1' if fp32 else 'Lb0'}E{'Lb1' if res else 'Lb0'}E{'Lb1' if hk else 'Lb0'}E"
  for nm, k in mod_i8.kernels.items():
    if tag in nm: return k
  raise KeyError((bits, hk, M, fp32, res))

# Build tuned EXL3 launcher for Muse-Glimmer & DFlash-2 (handles M=1 GEMV + M>1 optimal SplitK!)
def parse_proj_meta(proj):
  k, va_tr, va_su, va_sv, K, N, ntiles, ksplit, smem, threads = proj
  nm = k.name
  import re
  m = re.search(r"ILi(\d+)ELb([01])ELb([01])ELi2E", nm)
  bits, hk, fp32 = int(m.group(1)), m.group(2) == "1", m.group(3) == "1"
  return bits, hk, fp32, va_tr, va_su, va_sv, K, N

def make_fast_exl3(proj):
  bits, hk, fp32, va_tr, va_su, va_sv, K, N = parse_proj_meta(proj)
  # M=1 config (proven cold-VRAM winners from sweep!)
  m1_cfg = None
  if N <= 50000:
    if not hk and bits <= 8:
      kfp = find_fp32(bits, fp32)
      nb128, kc = N // 128, K // 128
      # Pick proven ks for each Muse shape
      if K == 6656 and N == 4096: ks = 18
      elif K == 6656 and N == 256: ks = 8
      elif K == 4096 and N == 6656: ks = 9
      elif K == 6656 and N == 1024: ks = 9
      else: ks = max(1, min(kc, 144 // max(1, nb128)))
      mkc = (kc + ks - 1) // ks
      sm = mkc * 128 * 4 + (256 * 4 if bits <= 4 else 4 * 4 * (2 * 8 * bits) * 4)
      m1_cfg = ("fp32", kfp, nb128 * ks, sm, ks)
    elif hk and N % 256 == 0 and bits <= 6:
      ki8 = find_i8(bits, hk, 1, fp32, True)
      nb256, rt = N // 256, K // 16
      rmax = min(512, ((80 * 1024) // (32 + 64 * 2)) & ~7)
      sb = 8 * 4 * 8 * (2 * bits + 1) * 4
      g = 288 if N == 19968 else 108
      kmax = max(1, g // nb256); r = (rt + kmax - 1) // kmax
      rp = min(max(((max(r, min(2 * r, 32)) + 7) & ~7), 16), rmax, (rt + 7) & ~7)
      sm = rp * 16 * 2 + rp * 16 * 4 * 2 + sb + 2 * 128 * 4
      m1_cfg = ("i8", ki8, g, sm, 0)
  # M>1 (verify/draft) optimal SplitK config!
  if N > 50000:
    tn, thr, ks = 128, 128, 1
  elif K == 6656 and N == 4096:
    tn, thr, ks = 256, 256, 2
  elif K == 6656 and N == 256:
    tn, thr, ks = 128, 128, 18
  elif K == 4096 and N == 6656:
    tn, thr, ks = 256, 256, 4
  elif K == 6656 and N == 19968:
    tn, thr, ks = 256, 256, 4
  elif K == 19968 and N == 6656:
    tn, thr, ks = 256, 256, 4
  elif K == 6656 and N == 1024:
    tn, thr, ks = 128, 128, 9
  elif N % 256 == 0:
    tn, thr, ks = 256, 256, min(K // 128, max(1, 144 // (N // 256)))
  else:
    tn, thr, ks = 128, 128, min(K // 128, max(1, 144 // (N // 128)))
  ksk = find_sk(bits, hk, fp32, tn, thr)
  sm_sk = exl3_smem_bytes(tn, bits, hk)
  mN_cfg = (ksk, N // tn, ks, sm_sk, thr)
  return (va_tr, va_su, va_sv, K, N, m1_cfg, mN_cfg)

def launch_fast_exl3(ctx, fproj, d_A, d_C, M):
  va_tr, va_su, va_sv, K, N, m1_cfg, mN_cfg = fproj
  if M == 1 and m1_cfg is not None and N <= 1024:
    kind, k, gridx, sm, ks = m1_cfg
    if kind == "fp32":
      ctx.launch(k, (gridx, 1, 1), (128, 1, 1), sm,
                 struct.pack("<QQQQQQQiii", d_A, va_tr, d_C, va_su, 0, va_sv, d_ws, K, N, ks))
    else:
      ctx.launch(k, (gridx, 1, 1), (256, 1, 1), sm,
                 struct.pack("<QQQiiiIQQQQ", d_A, va_tr, d_C, 1, K, N, 0, d_ws, va_su, 0, va_sv))
  else:
    ksk, nt, ks, sm, thr = mN_cfg
    ctx.launch(ksk, (nt, 1, ks), (thr, 1, 1), sm,
               struct.pack("<QQQiiiIQQQQ", d_A, va_tr, d_C, M, K, N, 0, tgt.d_locks, va_su, 0, va_sv))

# Convert all Muse-Glimmer projs to fast projs!
for ld in tgt.layers:
  for pn in list(ld["projs"].keys()):
    ld["projs"][pn] = make_fast_exl3(ld["projs"][pn])
tgt.lm_head = make_fast_exl3(tgt.lm_head)
tgt._exl3 = lambda fproj, d_A, d_C, M: launch_fast_exl3(tgt.ctx, fproj, d_A, d_C, M)

df = MuseDFlash2Runner(tgt)
# Convert all DFlash-2 projs too!
df.fc = make_fast_exl3(df.fc)
for ld in df.layers:
  for pn in list(ld["projs"].keys()):
    ld["projs"][pn] = make_fast_exl3(ld["projs"][pn])
df._exl3 = lambda fproj, d_A, d_C, M: launch_fast_exl3(tgt.ctx, fproj, d_A, d_C, M)

# Reload upgraded kv & dflash2 modules!
k_rot_q = tgt.mod_kv.kernels["paged_h32_rot_q_f16"]
kv_warp8, kv_bmz8 = {}, {}
for kb, vb in [(16,16),(8,8),(4,4),(4,3),(4,2),(3,2),(2,2)]:
  for nm, k in tgt.mod_kv.kernels.items():
    if "paged_attn_tc_h32_warp8_ind" in nm and f"ILi{kb}ELi{vb}EE" in nm: kv_warp8[(kb, vb)] = k
    if "paged_attn_tc_h32_bmz_ind" in nm and f"ILi{kb}ELi{vb}ELi8EE" in nm: kv_bmz8[(kb, vb)] = k
print(f"Loaded zero-spill KV warp8={len(kv_warp8)} bmz8={len(kv_bmz8)}", flush=True)

k_qkr_ind   = df.mod_df.kernels["df2_head_rmsnorm_rope_ind_f16"]
k_lin_tc    = df.mod_df.kernels["df2_linear_tc_f16"]
k_anc_tc_sp = df.mod_df.kernels["df2_attn_noncausal_tc_split_ind_f16"]
k_anc_tc_rd = df.mod_df.kernels["df2_attn_noncausal_tc_red_f16"]
k_pack_bar1 = df.mod_df.kernels["df2_pack_bar1"]
k_fill_mask = df.mod_df.kernels["df2_fill_mask_rows_f32"]

# Unit-test df2_linear_tc_f16 vs df2_linear_f16!
rng = np.random.default_rng(123)
A_t = (rng.standard_normal((16, df.H)) * 0.1).astype(np.float16)
tgt.ctx.write_vram(df.d_df_x16, A_t.tobytes())
d_chk = tgt.ctx.malloc(16 * 1664 * 2)
tgt.ctx.launch(df.k_lin16, (1664 // 4, 1, 1), (128, 1, 1), 0, struct.pack("<QQQiii", df.d_df_x16, df.layers[0]["ac_proj"], df.d_df_dyn, 16, df.H, 1664))
tgt.ctx.launch(k_lin_tc, (1664 // 16, 1, 1), (128, 1, 1), 0, struct.pack("<QQQiii", df.d_df_x16, df.layers[0]["ac_proj"], d_chk, 16, df.H, 1664))
tgt.ctx.flush(); tgt.ctx.synchronize()
ref_lin = np.frombuffer(tgt.ctx.read_vram(df.d_df_dyn, 16*1664*2), dtype=np.float16).astype(np.float32)
tc_lin  = np.frombuffer(tgt.ctx.read_vram(d_chk, 16*1664*2), dtype=np.float16).astype(np.float32)
print(f"Unit check df2_linear_tc_f16: maxerr={np.max(np.abs(tc_lin - ref_lin)):.4e}", flush=True)
tgt.ctx.free(d_chk)

d_q_rot = tgt.ctx.malloc(16 * tgt.NQ * tgt.D * 2)
d_df_io_va, d_df_io_off = tgt.ctx.mapped_alloc(4096)
d_df_pack = tgt.ctx.malloc(16384)
_mask1 = (tgt.embed_mm[[df.MASK_ID]].astype(np.uint32) << 16).view(np.float32)
d_mask_row = tgt.ctx.malloc(_mask1.nbytes)
tgt.ctx.write_vram(d_mask_row, _mask1.tobytes())
DF_SWA_SPLITS = 4

# Build CUDA graph for DFlash-2 draft_block(M_blk) (supports BLK=16 AND BLK=8!)
draft_graphs = {}
def get_draft_graph(M_blk: int):
  if M_blk in draft_graphs: return draft_graphs[M_blk]
  rows = M_blk - 1; t = tgt
  assert not t.ctx.pending
  t.ctx.launch(k_fill_mask, ((rows * df.H + 255)//256, 1, 1), (256, 1, 1), 0, struct.pack("<QQii", df.d_df_res, d_mask_row, rows, df.H))
  for l in range(df.NL):
    ld = df.layers[l]
    t.ctx.launch(t.k_rmsnorm, (M_blk, 1, 1), (256, 1, 1), 0, struct.pack("<QQQif", df.d_df_res, ld["in_ln"], df.d_df_x16, df.H, df.RMS_EPS))
    t.ctx.launch(k_lin_tc, (1664 // 16, 1, 1), (128, 1, 1), 0, struct.pack("<QQQiii", df.d_df_x16, ld["ac_proj"], df.d_df_dyn, M_blk, df.H, 1664))
    t.ctx.launch(df.k_conv_p, ((df.H + 255)//256, M_blk, 1), (256, 1, 1), 0, struct.pack("<QQQQiii", df.d_df_x16, df.d_df_dyn, ld["ac_base"], df.d_df_c16, M_blk, df.H, df.CONV_G))
    df._exl3(ld["projs"]["self_attn.q_proj"], df.d_df_c16, df.d_df_q, M_blk)
    df._exl3(ld["projs"]["self_attn.k_proj"], df.d_df_c16, df.d_df_k, M_blk)
    df._exl3(ld["projs"]["self_attn.v_proj"], df.d_df_c16, df.d_df_v, M_blk)
    t.ctx.launch(k_qkr_ind, (df.NQ, M_blk, 1), (64, 1, 1), 0, struct.pack("<QQQiff", df.d_df_q, ld["q_norm"], d_df_io_va, df.NQ, df.RMS_EPS, df.ROPE_TH))
    t.ctx.launch(k_qkr_ind, (df.NKV, M_blk, 1), (64, 1, 1), 0, struct.pack("<QQQiff", df.d_df_k, ld["k_norm"], d_df_io_va, df.NKV, df.RMS_EPS, df.ROPE_TH))
    t.ctx.launch(k_anc_tc_sp, (df.NQ, DF_SWA_SPLITS, 1), (128, 1, 1), 0,
                 struct.pack("<QQQQQQQQiiiiif", df.d_df_q, df.d_df_k, df.d_df_v, df.d_swa_k[l], df.d_swa_v[l],
                             t.d_part_o, t.d_part_ml, d_df_io_va, df.NQ, df.NKV, df.SWA_WIN, M_blk, DF_SWA_SPLITS, df.SM_SCALE))
    t.ctx.launch(k_anc_tc_rd, (df.NQ, M_blk, 1), (32, 1, 1), 0,
                 struct.pack("<QQQii", t.d_part_o, t.d_part_ml, df.d_df_ao, df.NQ, DF_SWA_SPLITS))
    df._exl3(ld["projs"]["self_attn.o_proj"], df.d_df_ao, df.d_df_s32, M_blk)
    t.ctx.launch(df.k_conv_f, ((df.H + 255)//256, M_blk, 1), (256, 1, 1), 0, struct.pack("<QQQQiii", df.d_df_s32, df.d_df_dyn, ld["ac_base"], df.d_df_res, M_blk, df.H, df.CONV_G))

    t.ctx.launch(t.k_rmsnorm, (M_blk, 1, 1), (256, 1, 1), 0, struct.pack("<QQQif", df.d_df_res, ld["pa_ln"], df.d_df_x16, df.H, df.RMS_EPS))
    t.ctx.launch(k_lin_tc, (1664 // 16, 1, 1), (128, 1, 1), 0, struct.pack("<QQQiii", df.d_df_x16, ld["mc_proj"], df.d_df_dyn, M_blk, df.H, 1664))
    t.ctx.launch(df.k_conv_p, ((df.H + 255)//256, M_blk, 1), (256, 1, 1), 0, struct.pack("<QQQQiii", df.d_df_x16, df.d_df_dyn, ld["mc_base"], df.d_df_c16, M_blk, df.H, df.CONV_G))
    df._exl3(ld["projs"]["mlp.gate_proj"], df.d_df_c16, df.d_df_mg, M_blk)
    df._exl3(ld["projs"]["mlp.up_proj"],   df.d_df_c16, df.d_df_mu, M_blk)
    t.ctx.launch(t.k_silu, ((M_blk * df.I + 255)//256, 1, 1), (256, 1, 1), 0, struct.pack("<QQQi", df.d_df_mg, df.d_df_mu, df.d_df_mg, M_blk * df.I))
    df._exl3(ld["projs"]["mlp.down_proj"], df.d_df_mg, df.d_df_s32, M_blk)
    t.ctx.launch(df.k_conv_f, ((df.H + 255)//256, M_blk, 1), (256, 1, 1), 0, struct.pack("<QQQQiii", df.d_df_s32, df.d_df_dyn, ld["mc_base"], df.d_df_res, M_blk, df.H, df.CONV_G))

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

# Graph-cached update_draft_kv(n_tok, pos0) using BAR1 d_df_io_va!
k_swa_st_ind = tgt.mod_ops.kernels["swa_kv_store_ind_f16"]
kv_upd_graphs = {}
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
      t.ctx.launch(k_swa_st_ind, ((tot_kv + 255)//256, 1, 1), (256, 1, 1), 0,
                   struct.pack("<QQQQQiii", df.d_df_k, df.d_df_v, df.d_swa_k[l], df.d_swa_v[l], d_df_io_va, df.NKV, df.SWA_WIN, n_tok))
    recs, t.ctx.pending = t.ctx.pending, []
    sz = sum(t.ctx._rec_size(r) for r in recs)
    va = t.ctx.malloc(sz)
    t.ctx.write_vram(va, t.ctx._layout(recs, va))
    kv_upd_graphs[n_tok] = va
  t.ctx.mapped_mv[d_df_io_off:d_df_io_off + 4] = struct.pack("<i", pos0)
  t.ctx._submit(t.ctx._pushbuf(kv_upd_graphs[n_tok]))
  t.ctx.synchronize()
df.update_draft_kv = fast_update_draft_kv

_df_prof = [0.0, 0.0, 0.0, 0.0, 0]
def fast_draft_block(anchor_id: int, ctx_len: int):
  M = df.BLK; rows = M - 1; t = tgt
  gd = get_draft_graph(M)
  t0 = time.perf_counter()
  emb0 = (t.embed_mm[[anchor_id]].astype(np.uint32) << 16).view(np.float32)
  t.ctx.mapped_mv[d_df_io_off:d_df_io_off + 4] = struct.pack("<i", ctx_len)
  t.ctx.ace.h2d(df.d_df_res, emb0.tobytes())
  t1 = time.perf_counter()
  t.ctx._submit(t.ctx._pushbuf(gd))
  t.ctx.synchronize()
  t2 = time.perf_counter()
  n_top = rows * df.SEL_K * 4
  n_gate = rows * df.SEL_RANK * 2
  raw = t.ctx.read_vram(d_df_pack, 2 * n_top + n_gate)
  t3 = time.perf_counter()
  unary = np.frombuffer(raw[:n_top], dtype=np.float32).reshape(rows, df.SEL_K)
  cands = np.frombuffer(raw[n_top:2*n_top], dtype=np.int32).reshape(rows, df.SEL_K)
  gate  = np.frombuffer(raw[2*n_top:], dtype=np.float16).reshape(rows, df.SEL_RANK).astype(np.float32) * (1.0 / t.OUT_MULT)
  path = [anchor_id]; pred = anchor_id
  for i in range(rows):
    a_emb = (df.pred_cb[pred].astype(np.uint32) << 16).view(np.float32)
    b_emb = (df.succ_cb[cands[i]].astype(np.uint32) << 16).view(np.float32)
    pred = int(cands[i, int(np.argmax(unary[i] + (b_emb @ (a_emb * gate[i]))))])
    path.append(pred)
  t4 = time.perf_counter()
  _df_prof[0] += t1-t0; _df_prof[1] += t2-t1; _df_prof[2] += t3-t2; _df_prof[3] += t4-t3; _df_prof[4] += 1
  return path
df.draft_block = fast_draft_block

# Zero-spill bmz8 (or bmz4) verify graph!
def fast_get_verify_graph(M: int, compute_all_logits: bool, global_splits: int = 18, mode: str = "warp8") -> int:
  key = (mode, M, compute_all_logits, global_splits, tgt.kv_alloc["kb"], tgt.kv_alloc["vb"])
  if key in df.verify_graphs: return df.verify_graphs[key]
  t = tgt; kv = t.kv_alloc; kb, vb = kv["kb"], kv["vb"]
  k_st = t.kv_store_ind[(kb, vb)]
  k_at = kv_warp8[(kb, vb)] if mode == "warp8" else kv_bmz8[(kb, vb)]
  m_blks = (M + 7) // 8
  thr = 256 if mode == "warp8" else 1024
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
      t.ctx.launch(t.k_swa_st_ind, ((M * t.NKV * t.D + 255)//256, 1, 1), (256, 1, 1), 0, struct.pack("<QQQQQiii", t.d_k, t.d_v, t.d_swa_k[si], t.d_swa_v[si], t.d_state, t.NKV, t.SWA_WIN, M))
      t.ctx.launch(t.k_swa_tc_sp, (t.NKV, t.SWA_SPLITS, M), (128, 1, 1), 0, struct.pack("<QQQQQQiiiif", t.d_q, t.d_swa_k[si], t.d_swa_v[si], t.d_part_o, t.d_part_ml, t.d_state, t.NQ, t.NKV, t.SWA_WIN, t.SWA_SPLITS, t.SM_SCALE))
      t.ctx.launch(t.k_swa_tc_rd, (t.NQ, M, 1), (32, 1, 1), 0, struct.pack("<QQQQii", t.d_part_o, t.d_part_ml, t.d_g, t.d_aout, t.NQ, t.SWA_SPLITS))
    else:
      gi = t.full_idx[l]
      t.ctx.launch(k_st, (t.NKV, M, 1), (32, 1, 1), 0, struct.pack("<QQQQQQQQQiiif", t.d_k, t.d_v, kv["kp"][gi], kv["vp"][gi], kv["ks"][gi], kv["vs"][gi], kv["kr"][gi], kv["vr"][gi], t.d_state, t.NKV, kv["n_sinks"], kv["n_recent"], kv["comp_a"]))
      t.ctx.launch(k_rot_q, (t.NQ, M, 1), (32, 1, 1), 0, struct.pack("<QQif", t.d_q, d_q_rot, t.NQ, t.SM_SCALE))
      t.ctx.launch(k_at, (t.NKV, global_splits, m_blks), (thr, 1, 1), 0,
                   struct.pack("<QQQQQQQQQQiiiiiif", d_q_rot, kv["kp"][gi], kv["vp"][gi], kv["ks"][gi], kv["vs"][gi], kv["kr"][gi], kv["vr"][gi], t.d_part_o, t.d_part_ml, t.d_state,
                               M, t.NQ, t.NKV, kv["n_sinks"], kv["n_recent"], global_splits, kv["comp_a"]))
      t.ctx.launch(t.k_kv_red, (t.NQ, M, 1), (32, 1, 1), 0, struct.pack("<QQQQii", t.d_part_o, t.d_part_ml, t.d_g, t.d_aout, t.NQ, global_splits))
    t._exl3(ld["projs"]["self_attn.o_proj"], t.d_aout, t.d_sub32, M)
    t.ctx.launch(t.k_postadd, (M, 1, 1), (256, 1, 1), 0, struct.pack("<QQQif", t.d_resid, t.d_sub32, ld["norms"]["post_attention_layernorm.weight"], t.H, t.POST_EPS))
    t.ctx.launch(t.k_rmsnorm, (M, 1, 1), (256, 1, 1), 0, struct.pack("<QQQif", t.d_resid, ld["norms"]["pre_feedforward_layernorm.weight"], t.d_x16, t.H, t.RMS_EPS))
    t._exl3(ld["projs"]["mlp.gate_proj"], t.d_x16, t.d_mgate, M)
    t._exl3(ld["projs"]["mlp.up_proj"],   t.d_x16, t.d_mup, M)
    t.ctx.launch(t.k_silu, ((M * t.I + 255)//256, 1, 1), (256, 1, 1), 0, struct.pack("<QQQi", t.d_mgate, t.d_mup, t.d_mgate, M * t.I))
    t._exl3(ld["projs"]["mlp.down_proj"], t.d_mgate, t.d_sub32, M)
    t.ctx.launch(t.k_postadd, (M, 1, 1), (256, 1, 1), 0, struct.pack("<QQQif", t.d_resid, t.d_sub32, ld["norms"]["post_feedforward_layernorm.weight"], t.H, t.POST_EPS))
    if l in df.TAP_MAP:
      t.ctx.launch(df.k_cap_tap, ((M * t.H + 255)//256, 1, 1), (256, 1, 1), 0, struct.pack("<QQiiii", t.d_resid, df.d_taps, M, t.H, df.TAP_MAP[l], 5))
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
df.get_verify_graph = fast_get_verify_graph

tgt.alloc_kv(4, 4, 200000, n_sinks=8, n_recent=64, comp_a=0.65)
tgt.get_graph(1, True, 72)

p_code  = "Write a concise Python function to compute the nth Fibonacci number using matrix exponentiation, with a brief explanation."
p_math  = "Prove step by step that the sum of the first n odd integers equals n squared, and illustrate with n=5."
p_prose = "Explain in clear paragraphs how GPU memory bandwidth, FlashDecoding, and Hadamard KV cache quantization interact during long-context LLM inference."

# 1. Verify 128/128 lossless exact match!
base = tgt.generate(p_code, max_new=128)
spec = df.generate_spec(p_code, max_new=128, global_splits=18)
match = sum(1 for a, b in zip(base["gen_ids"], spec["gen_ids"]) if a == b)
print(f"\n=== V3 MAXED-OUT MUSE-GLIMMER-1.5-30B + DFLASH-2 ===", flush=True)
print(f"  Lossless check: {match}/{len(base['gen_ids'])} EXACT MATCH | base_v3={base['decode_tps']:.2f} tok/s (was 21.0!) -> spec_v3={spec['decode_tps']:.2f} tok/s ({spec['decode_tps']/base['decode_tps']:.2f}x over V3 base, {spec['decode_tps']/21.0:.2f}x over V1!)", flush=True)
n_p = max(1, _df_prof[4]); print(f"  Draft sub-ms  : h2d={_df_prof[0]*1e3/n_p:.2f}ms | gpu={_df_prof[1]*1e3/n_p:.2f}ms | dma_rd={_df_prof[2]*1e3/n_p:.2f}ms | cpu_sel={_df_prof[3]*1e3/n_p:.2f}ms", flush=True)
print(f"  Round @ short : draft={spec['draft_ms']:.2f}ms (was 17.8ms!) | verify16={spec['verify_ms']:.2f}ms (was 58.2ms!) | kv_upd={spec['kv_upd_ms']:.2f}ms (was 2.9ms!) | avg_acc={spec['avg_accept']:.2f}", flush=True)

res = {
  "base_v3_tps": round(base["decode_tps"], 2),
  "lossless_match": f"{match}/{len(base['gen_ids'])}",
  "draft_vram_gib": round((df.weight_bytes + df.swa_bytes)/1073741824, 3),
  "workloads": {},
  "long_ctx": {},
}
for wname, pr in [("Code", p_code), ("Math", p_math), ("Prose", p_prose)]:
  s = df.generate_spec(pr, max_new=160, global_splits=18)
  print(f"  [{wname:5s} @ short] {s['decode_tps']:6.2f} tok/s | avg_acc={s['avg_accept']:.2f} | draft={s['draft_ms']:.2f}ms ver16={s['verify_ms']:.2f}ms kv_upd={s['kv_upd_ms']:.2f}ms", flush=True)
  res["workloads"][wname] = {"tps": round(s["decode_tps"], 2), "avg_accept": round(s["avg_accept"], 2), "draft_ms": round(s["draft_ms"], 2), "verify_ms": round(s["verify_ms"], 2), "kv_upd_ms": round(s["kv_upd_ms"], 2)}

# 2. Measure 200k live verify (bmz4 vs bmz8, M=16 & M=8) + 200k M=1 base decode + 1M K3V2 verify16!
for label, kname, kb, vb, ctx_len in [
  ("200k_Q4",   "Q4",   4, 4, 200000),
  ("200k_K3V2", "K3V2", 3, 2, 200000),
  ("1M_K3V2",   "K3V2", 3, 2, 1000000),
]:
  tgt.alloc_kv(kb, vb, ctx_len, n_sinks=8, n_recent=64, comp_a=0.65)
  # M=1 base decode @ ctx_len
  g1 = tgt.get_graph(1, True, 72)
  emb1 = (tgt.embed_mm[[100]].astype(np.uint32) << 16).view(np.float32)
  for _ in range(2):
    tgt.ctx.mapped_mv[tgt.d_io_off:tgt.d_io_off + 16] = struct.pack("<iiii", 32, ctx_len, 1, 0)
    tgt.ctx.ace.h2d(tgt.d_resid, emb1.tobytes())
    tgt.ctx._submit(tgt.ctx._pushbuf(g1)); tgt.ctx.synchronize()
  t0 = time.perf_counter()
  for _ in range(10):
    tgt.ctx.mapped_mv[tgt.d_io_off:tgt.d_io_off + 16] = struct.pack("<iiii", 32, ctx_len, 1, 0)
    tgt.ctx.ace.h2d(tgt.d_resid, emb1.tobytes())
    tgt.ctx._submit(tgt.ctx._pushbuf(g1)); tgt.ctx.synchronize()
  m1_ms = (time.perf_counter() - t0) * 1000.0 / 10.0

  # Verify16 with bmz8 (splits=18) vs bmz4 (splits=18)
  emb16 = (tgt.embed_mm[[100]*16].astype(np.uint32) << 16).view(np.float32)
  best_v16, best_mode, best_sp = 1e9, "warp8", 18
  for mode, sp in [("warp8", 9), ("warp8", 18), ("warp8", 27)]:
    gv = fast_get_verify_graph(16, True, sp, mode)
    for _ in range(2):
      tgt.ctx.mapped_mv[tgt.d_io_off:tgt.d_io_off + 16] = struct.pack("<iiii", 32, ctx_len, 1, 0)
      tgt.ctx.ace.h2d(tgt.d_resid, emb16.tobytes())
      tgt.ctx._submit(tgt.ctx._pushbuf(gv)); tgt.ctx.synchronize()
    t0 = time.perf_counter()
    for _ in range(8):
      tgt.ctx.mapped_mv[tgt.d_io_off:tgt.d_io_off + 16] = struct.pack("<iiii", 32, ctx_len, 1, 0)
      tgt.ctx.ace.h2d(tgt.d_resid, emb16.tobytes())
      tgt.ctx._submit(tgt.ctx._pushbuf(gv)); tgt.ctx.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / 8.0
    print(f"    [{label}] verify16 {mode} sp={sp:2d}: {ms:.2f} ms", flush=True)
    if ms < best_v16: best_v16, best_mode, best_sp = ms, mode, sp

  # Prefill16 @ ctx_len (no all_logits)
  gp = fast_get_verify_graph(16, False, best_sp, best_mode)
  t0 = time.perf_counter()
  for _ in range(8):
    tgt.ctx.mapped_mv[tgt.d_io_off:tgt.d_io_off + 16] = struct.pack("<iiii", 32, ctx_len, 1, 0)
    tgt.ctx.ace.h2d(tgt.d_resid, emb16.tobytes())
    tgt.ctx._submit(tgt.ctx._pushbuf(gp)); tgt.ctx.synchronize()
  pf16_ms = (time.perf_counter() - t0) * 1000.0 / 8.0

  rnd_math = res["workloads"]["Math"]["draft_ms"] + best_v16 + res["workloads"]["Math"]["kv_upd_ms"]
  rnd_code = res["workloads"]["Code"]["draft_ms"] + best_v16 + res["workloads"]["Code"]["kv_upd_ms"]
  rnd_pros = res["workloads"]["Prose"]["draft_ms"] + best_v16 + res["workloads"]["Prose"]["kv_upd_ms"]
  math_tps = res["workloads"]["Math"]["avg_accept"] / (rnd_math / 1000.0)
  code_tps = res["workloads"]["Code"]["avg_accept"] / (rnd_code / 1000.0)
  pros_tps = res["workloads"]["Prose"]["avg_accept"] / (rnd_pros / 1000.0)
  tot_gib = (tgt.weight_bytes + tgt.swa_total_bytes + df.weight_bytes + df.swa_bytes + tgt.kv_alloc["total_bytes"]) / 1073741824 + 0.15
  print(f"  [{label:9s}] M=1={1000/m1_ms:5.2f} tok/s | ver16={best_v16:5.1f}ms ({best_mode}/sp{best_sp}) | pf16={16000/pf16_ms:5.1f} tok/s | Math={math_tps:5.1f} Code={code_tps:5.1f} Prose={pros_tps:5.1f} tok/s | VRAM={tot_gib:.2f} GiB", flush=True)
  res["long_ctx"][label] = {
    "base_m1_tps": round(1000/m1_ms, 2), "verify16_ms": round(best_v16, 2),
    "best_mode": best_mode, "best_splits": best_sp, "prefill16_tps": round(16000/pf16_ms, 1),
    "math_tps": round(math_tps, 2), "code_tps": round(code_tps, 2), "prose_tps": round(pros_tps, 2),
    "total_vram_gib": round(tot_gib, 2),
  }

open("/Users/sero/b5060/muse_v3_max_results.json", "w").write(json.dumps(res, indent=2))
print("Saved /Users/sero/b5060/muse_v3_max_results.json!", flush=True)
