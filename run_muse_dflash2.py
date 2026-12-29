import json, math, os, struct, sys, time
from pathlib import Path
import numpy as np
from run_muse_glimmer import MuseGlimmerRunner, align256, bf16_to_f32, exl3_smem_bytes, pg_bytes
import tgcu

DRAFT_DIR = Path.home() / "models/muse-glimmer-1.5-30b-assistant-exl3-2.8bpw"

class MuseDFlash2Runner:
  def __init__(self, target: MuseGlimmerRunner, draft_dir: Path = DRAFT_DIR):
    t0 = time.perf_counter()
    self.tgt = target
    self.ctx = target.ctx
    self.cfg = json.loads((draft_dir / "config.json").read_text())
    dc = self.cfg["dflash_config"]
    self.NL = self.cfg["num_hidden_layers"]     # 5
    self.H = self.cfg["hidden_size"]            # 6656
    self.I = self.cfg["intermediate_size"]      # 19968
    self.NQ = self.cfg["num_attention_heads"]   # 32
    self.NKV = self.cfg["num_key_value_heads"]  # 8
    self.D = self.cfg["head_dim"]               # 128
    self.SWA_WIN = self.cfg["sliding_window"]   # 2048
    self.RMS_EPS = float(self.cfg["rms_norm_eps"])
    self.ROPE_TH = float(self.cfg["rope_parameters"]["rope_theta"])
    self.SM_SCALE = 1.0 / math.sqrt(self.D)
    self.BLK = int(dc["block_size"])            # 16
    self.MASK_ID = int(dc["mask_token_id"])     # 201818
    self.TAPS = list(dc["target_layer_ids"])    # [1, 13, 25, 37, 49]
    self.TAP_MAP = {l: i for i, l in enumerate(self.TAPS)}
    self.CONV_G = int(dc["conv_group_size"])    # 16
    self.SEL_RANK = int(dc["selector_rank"])    # 256
    self.SEL_K = int(dc["selector_top_k"])      # 16

    self.mod_df = tgcu.Module(self.ctx, open("/Users/sero/b5060/dflash2_ops_sm120.cubin", "rb").read())
    self.k_cap_tap  = self.mod_df.kernels["df2_capture_tap_f32_to_f16"]
    self.k_rms16    = self.mod_df.kernels["df2_rmsnorm_f16_to_f16"]
    self.k_lin16    = self.mod_df.kernels["df2_linear_f16"]
    self.k_conv_p   = self.mod_df.kernels["df2_dynconv_prep_f16"]
    self.k_conv_f   = self.mod_df.kernels["df2_dynconv_fin_add_f32"]
    self.k_qkr      = self.mod_df.kernels["df2_head_rmsnorm_rope_f16"]
    self.k_attn_nc  = self.mod_df.kernels["df2_attn_noncausal_gqa4_f16"]
    self.k_topk16   = self.mod_df.kernels["df2_topk16_f32"]

    # Open single safetensors file; mmap selector codebooks in Mac mini RAM (saves 207 MiB VRAM!)
    sf = draft_dir / "model.safetensors"
    self.sf_f = open(sf, "rb")
    n = struct.unpack("<Q", self.sf_f.read(8))[0]
    self.hdr = json.loads(self.sf_f.read(n))
    self.data_off = 8 + n

    def mmap_cb(k):
      m = self.hdr[k]
      return np.memmap(sf, dtype=np.uint16, mode="r", offset=self.data_off + m["data_offsets"][0], shape=tuple(m["shape"]))
    self.pred_cb = mmap_cb("candidate_selector.predecessor_codebook") # BF16 [202048, 256]
    self.succ_cb = mmap_cb("candidate_selector.successor_codebook")   # BF16 [202048, 256]

    self._load_weights()
    self._alloc_scratch()
    self.verify_graphs = {}
    print(f"[DFlash2] Ready in {time.perf_counter()-t0:.1f}s | draft_weights={self.weight_bytes/1073741824:.3f} GiB VRAM | SWA={self.swa_bytes/1048576:.1f} MiB | codebooks mmap'd in Mac RAM", flush=True)

  def _read(self, k):
    m = self.hdr[k]
    s, e = m["data_offsets"]
    self.sf_f.seek(self.data_off + s)
    return self.sf_f.read(e - s), m["dtype"], m["shape"]

  def _load_weights(self):
    total, layout = 0, {}
    def res(tag, nb):
      nonlocal total
      off = total; total += align256(nb); layout[tag] = (off, nb); return off

    for suf in (".trellis", ".suh", ".svh"):
      m = self.hdr["fc" + suf]; res("fc" + suf, m["data_offsets"][1] - m["data_offsets"][0])
    res("hidden_norm", self.H * 4)
    res("norm", self.H * 4)
    res("sel_hproj", self.SEL_RANK * self.H * 2)

    projs = [
      ("self_attn.q_proj", False), ("self_attn.k_proj", False), ("self_attn.v_proj", False),
      ("self_attn.o_proj", True),
      ("mlp.gate_proj", False), ("mlp.up_proj", False), ("mlp.down_proj", True),
    ]
    self.layers = []
    for l in range(self.NL):
      res(f"L{l}.in_ln", self.H * 4)
      res(f"L{l}.pa_ln", self.H * 4)
      res(f"L{l}.q_norm", self.D * 4)
      res(f"L{l}.k_norm", self.D * 4)
      res(f"L{l}.ac_base", 2 * 2 * self.H * 4)
      res(f"L{l}.ac_proj", 1664 * self.H * 2)
      res(f"L{l}.mc_base", 2 * 2 * self.H * 4)
      res(f"L{l}.mc_proj", 1664 * self.H * 2)
      for pn, _ in projs:
        for suf in (".trellis", ".suh", ".svh"):
          m = self.hdr[f"layers.{l}.{pn}{suf}"]
          res(f"L{l}.{pn}{suf}", m["data_offsets"][1] - m["data_offsets"][0])
      self.layers.append({"projs": {}})

    self.weight_bytes = total
    self.d_weights = self.ctx.malloc(total)
    STAGE_MAX = 32 * 1024 * 1024
    stage, stage_base = bytearray(), 0
    def flush():
      nonlocal stage, stage_base
      if stage: self.ctx.write_vram(self.d_weights + stage_base, bytes(stage)); stage_base += len(stage); stage = bytearray()
    def emit(tag, raw: bytes):
      nonlocal stage, stage_base
      off, nb = layout[tag]
      assert len(raw) == nb and off == stage_base + len(stage)
      pad = align256(nb) - nb
      if len(stage) + nb + pad > STAGE_MAX and stage: flush()
      if nb + pad > STAGE_MAX:
        flush()
        for p in range(0, nb, STAGE_MAX): self.ctx.write_vram(self.d_weights + off + p, raw[p:p+STAGE_MAX])
        if pad: self.ctx.write_vram(self.d_weights + off + nb, bytes(pad))
        stage_base = off + nb + pad
      else:
        stage.extend(raw)
        if pad: stage.extend(bytes(pad))
      return self.d_weights + off

    def emit_exl3(tag_p, key_p, fp32):
      tr_b, _, tr_sh = self._read(key_p + ".trellis")
      su_b, _, _     = self._read(key_p + ".suh")
      sv_b, _, _     = self._read(key_p + ".svh")
      K, N, w16 = tr_sh[0]*16, tr_sh[1]*16, tr_sh[2]
      bits, hk = w16 // 16, (w16 % 16) == 8
      tn = 256 if (N % 256 == 0 and N >= 19968 and bits <= 4) else 128
      th = 256 if tn == 256 else 128
      k = self.tgt.exl3_k[(bits, hk, fp32, tn)]
      smem = exl3_smem_bytes(tn, bits, hk)
      nt = N // tn
      ks = min(K // 128, 4) if nt <= 12 else (min(K // 128, 2) if nt <= 60 else 1)
      va_tr = emit(tag_p + ".trellis", tr_b)
      va_su = emit(tag_p + ".suh", su_b)
      va_sv = emit(tag_p + ".svh", sv_b)
      return (k, va_tr, va_su, va_sv, K, N, nt, ks, smem, th)

    self.fc = emit_exl3("fc", "fc", False)
    self.d_hidden_norm = emit("hidden_norm", bf16_to_f32(self._read("hidden_norm.weight")[0]).tobytes())
    # Fold target's output_multiplier into draft's final norm weight so target's lm_head matches exact scale!
    self.d_norm = emit("norm", (bf16_to_f32(self._read("norm.weight")[0]) * self.tgt.OUT_MULT).tobytes())
    self.d_sel_hproj = emit("sel_hproj", self._read("candidate_selector.hidden_projection.weight")[0])

    for l in range(self.NL):
      ld = self.layers[l]
      ld["in_ln"]   = emit(f"L{l}.in_ln",   bf16_to_f32(self._read(f"layers.{l}.input_layernorm.weight")[0]).tobytes())
      ld["pa_ln"]   = emit(f"L{l}.pa_ln",   bf16_to_f32(self._read(f"layers.{l}.post_attention_layernorm.weight")[0]).tobytes())
      ld["q_norm"]  = emit(f"L{l}.q_norm",  bf16_to_f32(self._read(f"layers.{l}.self_attn.q_norm.weight")[0]).tobytes())
      ld["k_norm"]  = emit(f"L{l}.k_norm",  bf16_to_f32(self._read(f"layers.{l}.self_attn.k_norm.weight")[0]).tobytes())
      ld["ac_base"] = emit(f"L{l}.ac_base", bf16_to_f32(self._read(f"layers.{l}.attention_conv.base_kernel")[0]).tobytes())
      ld["ac_proj"] = emit(f"L{l}.ac_proj", self._read(f"layers.{l}.attention_conv.kernel_projection.weight")[0])
      ld["mc_base"] = emit(f"L{l}.mc_base", bf16_to_f32(self._read(f"layers.{l}.mlp_conv.base_kernel")[0]).tobytes())
      ld["mc_proj"] = emit(f"L{l}.mc_proj", self._read(f"layers.{l}.mlp_conv.kernel_projection.weight")[0])
      for pn, fp32 in projs:
        ld["projs"][pn] = emit_exl3(f"L{l}.{pn}", f"layers.{l}.{pn}", fp32)
    flush()

  def _alloc_scratch(self):
    self.d_taps   = self.ctx.malloc(self.BLK * 5 * self.H * 2)      # [16, 33280] f16
    self.d_ctx_h  = self.ctx.malloc(self.BLK * self.H * 2)          # [16, 6656] f16
    self.d_df_res = self.ctx.malloc(self.BLK * self.H * 4)          # [16, 6656] f32
    self.d_df_x16 = self.ctx.malloc(self.BLK * self.H * 2)          # [16, 6656] f16
    self.d_df_c16 = self.ctx.malloc(self.BLK * self.H * 2)          # [16, 6656] f16
    self.d_df_dyn = self.ctx.malloc(self.BLK * 1664 * 2)            # [16, 1664] f16
    self.d_df_q   = self.ctx.malloc(self.BLK * self.NQ * self.D * 2)
    self.d_df_k   = self.ctx.malloc(self.BLK * self.NKV * self.D * 2)
    self.d_df_v   = self.ctx.malloc(self.BLK * self.NKV * self.D * 2)
    self.d_df_ao  = self.ctx.malloc(self.BLK * self.NQ * self.D * 2)
    self.d_df_s32 = self.ctx.malloc(self.BLK * self.H * 4)
    self.d_df_mg  = self.ctx.malloc(self.BLK * self.I * 2)
    self.d_df_mu  = self.ctx.malloc(self.BLK * self.I * 2)
    self.d_logits16 = self.ctx.malloc(self.BLK * self.tgt.N_VOCAB_PAD * 4) # 12.3 MiB for M=16 verify & draft!
    self.d_top_v  = self.ctx.malloc(self.BLK * self.SEL_K * 4)
    self.d_top_i  = self.ctx.malloc(self.BLK * self.SEL_K * 4)
    self.d_gate   = self.ctx.malloc(self.BLK * self.SEL_RANK * 2)
    # 5-layer SWA ring (2048 window, 8 KV heads -> 40 MiB total!)
    lbytes = self.SWA_WIN * self.NKV * self.D * 2
    self.swa_bytes = self.NL * 2 * lbytes
    self.d_swa = self.ctx.malloc(self.swa_bytes)
    self.d_swa_k = [self.d_swa + (2*i)*lbytes for i in range(self.NL)]
    self.d_swa_v = [self.d_swa + (2*i+1)*lbytes for i in range(self.NL)]

  def _exl3(self, proj, d_A, d_C, M):
    k, va_tr, va_su, va_sv, K, N, nt, ks, smem, th = proj
    self.ctx.launch(k, (nt, 1, ks), (th, 1, 1), smem,
                    struct.pack("<QQQiiiIQQQQ", d_A, va_tr, d_C, M, K, N, 0, self.tgt.d_locks, va_su, 0, va_sv))

  def get_verify_graph(self, M: int, compute_all_logits: bool, global_splits: int = 72) -> int:
    key = (M, compute_all_logits, global_splits, self.tgt.kv_alloc["kb"], self.tgt.kv_alloc["vb"])
    if key in self.verify_graphs: return self.verify_graphs[key]
    t = self.tgt
    kv = t.kv_alloc
    kb, vb = kv["kb"], kv["vb"]
    k_st = t.kv_store_ind[(kb, vb)]
    k_at = t.kv_attn_ind[(kb, vb)]
    assert not self.ctx.pending

    self.ctx.launch(t.k_embnorm, (M, 1, 1), (256, 1, 1), 0, struct.pack("<Qif", t.d_resid, t.H, t.RMS_EPS))
    for l in range(t.NL):
      ld = t.layers[l]
      self.ctx.launch(t.k_rmsnorm, (M, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQif", t.d_resid, ld["norms"]["input_layernorm.weight"], t.d_x16, t.H, t.RMS_EPS))
      t._exl3(ld["projs"]["self_attn.q_proj"], t.d_x16, t.d_q, M)
      t._exl3(ld["projs"]["self_attn.k_proj"], t.d_x16, t.d_k, M)
      t._exl3(ld["projs"]["self_attn.v_proj"], t.d_x16, t.d_v, M)
      t._exl3(ld["projs"]["self_attn.gate_proj"], t.d_x16, t.d_g, M)
      rope_th = float(t.layer_rope[l])
      self.ctx.launch(t.k_qknorm_ind, (t.NQ + t.NKV, M, 1), (64, 1, 1), 0,
                      struct.pack("<QQQiiff", t.d_q, t.d_k, t.d_state, t.NQ, t.NKV, t.RMS_EPS, rope_th))
      if t.layer_types[l] == "sliding_attention":
        si = t.swa_idx[l]
        self.ctx.launch(t.k_swa_st_ind, ((M * t.NKV * t.D + 255)//256, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQQQiii", t.d_k, t.d_v, t.d_swa_k[si], t.d_swa_v[si], t.d_state, t.NKV, t.SWA_WIN, M))
        self.ctx.launch(t.k_swa_tc_sp, (t.NKV, t.SWA_SPLITS, M), (128, 1, 1), 0,
                        struct.pack("<QQQQQQiiiif", t.d_q, t.d_swa_k[si], t.d_swa_v[si], t.d_part_o, t.d_part_ml, t.d_state,
                                    t.NQ, t.NKV, t.SWA_WIN, t.SWA_SPLITS, t.SM_SCALE))
        self.ctx.launch(t.k_swa_tc_rd, (t.NQ, M, 1), (32, 1, 1), 0,
                        struct.pack("<QQQQii", t.d_part_o, t.d_part_ml, t.d_g, t.d_aout, t.NQ, t.SWA_SPLITS))
      else:
        gi = t.full_idx[l]
        self.ctx.launch(k_st, (t.NKV, M, 1), (32, 1, 1), 0,
                        struct.pack("<QQQQQQQQQiiif", t.d_k, t.d_v, kv["kp"][gi], kv["vp"][gi],
                                    kv["ks"][gi], kv["vs"][gi], kv["kr"][gi], kv["vr"][gi],
                                    t.d_state, t.NKV, kv["n_sinks"], kv["n_recent"], kv["comp_a"]))
        self.ctx.launch(k_at, (t.NKV, global_splits, M), (128, 1, 1), 0,
                        struct.pack("<QQQQQQQQQQiiiiiff", t.d_q, kv["kp"][gi], kv["vp"][gi],
                                    kv["ks"][gi], kv["vs"][gi], kv["kr"][gi], kv["vr"][gi],
                                    t.d_part_o, t.d_part_ml, t.d_state,
                                    t.NQ, t.NKV, kv["n_sinks"], kv["n_recent"], global_splits, t.SM_SCALE, kv["comp_a"]))
        self.ctx.launch(t.k_kv_red, (t.NQ, M, 1), (32, 1, 1), 0,
                        struct.pack("<QQQQii", t.d_part_o, t.d_part_ml, t.d_g, t.d_aout, t.NQ, global_splits))

      t._exl3(ld["projs"]["self_attn.o_proj"], t.d_aout, t.d_sub32, M)
      self.ctx.launch(t.k_postadd, (M, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQif", t.d_resid, t.d_sub32, ld["norms"]["post_attention_layernorm.weight"], t.H, t.POST_EPS))
      self.ctx.launch(t.k_rmsnorm, (M, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQif", t.d_resid, ld["norms"]["pre_feedforward_layernorm.weight"], t.d_x16, t.H, t.RMS_EPS))
      t._exl3(ld["projs"]["mlp.gate_proj"], t.d_x16, t.d_mgate, M)
      t._exl3(ld["projs"]["mlp.up_proj"],   t.d_x16, t.d_mup, M)
      self.ctx.launch(t.k_silu, ((M * t.I + 255)//256, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQi", t.d_mgate, t.d_mup, t.d_mgate, M * t.I))
      t._exl3(ld["projs"]["mlp.down_proj"], t.d_mgate, t.d_sub32, M)
      self.ctx.launch(t.k_postadd, (M, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQif", t.d_resid, t.d_sub32, ld["norms"]["post_feedforward_layernorm.weight"], t.H, t.POST_EPS))
      # Capture target layer tap for DFlash-2!
      if l in self.TAP_MAP:
        self.ctx.launch(self.k_cap_tap, ((M * t.H + 255)//256, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQiiii", t.d_resid, self.d_taps, M, t.H, self.TAP_MAP[l], 5))

    if compute_all_logits:
      self.ctx.launch(t.k_rmsnorm, (M, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQif", t.d_resid, t.d_final_norm, t.d_x16, t.H, t.RMS_EPS))
      t._exl3(t.lm_head, t.d_x16, self.d_logits16, M)
      self.ctx.launch(t.k_argmax, (M, 1, 1), (512, 1, 1), 0,
                      struct.pack("<QQQiif", self.d_logits16, t.d_out_id, t.d_out_val, t.V, t.N_VOCAB_PAD, t.SOFTCAP))
    else:
      last_r = t.d_resid + (M - 1) * t.H * 4
      self.ctx.launch(t.k_rmsnorm, (1, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQif", last_r, t.d_final_norm, t.d_x16, t.H, t.RMS_EPS))
      t._exl3(t.lm_head, t.d_x16, self.d_logits16, 1)
      self.ctx.launch(t.k_argmax, (1, 1, 1), (512, 1, 1), 0,
                      struct.pack("<QQQiif", self.d_logits16, t.d_out_id, t.d_out_val, t.V, t.N_VOCAB_PAD, t.SOFTCAP))

    recs, self.ctx.pending = self.ctx.pending, []
    sz = sum(self.ctx._rec_size(r) for r in recs)
    va = self.ctx.malloc(sz)
    self.ctx.write_vram(va, self.ctx._layout(recs, va))
    self.verify_graphs[key] = va
    return va

  def update_draft_kv(self, n_tok: int, pos0: int):
    # Project captured target taps d_taps[0..n_tok-1] -> fc -> hidden_norm -> 5 draft layers' K/V SWA rings!
    self._exl3(self.fc, self.d_taps, self.d_ctx_h, n_tok)
    self.ctx.launch(self.k_rms16, (n_tok, 1, 1), (256, 1, 1), 0,
                    struct.pack("<QQQif", self.d_ctx_h, self.d_hidden_norm, self.d_ctx_h, self.H, self.RMS_EPS))
    tot_kv = n_tok * self.NKV * self.D
    for l in range(self.NL):
      ld = self.layers[l]
      self._exl3(ld["projs"]["self_attn.k_proj"], self.d_ctx_h, self.d_df_k, n_tok)
      self._exl3(ld["projs"]["self_attn.v_proj"], self.d_ctx_h, self.d_df_v, n_tok)
      self.ctx.launch(self.k_qkr, (self.NKV, n_tok, 1), (64, 1, 1), 0,
                      struct.pack("<QQiiff", self.d_df_k, ld["k_norm"], self.NKV, pos0, self.RMS_EPS, self.ROPE_TH))
      self.ctx.launch(self.tgt.mod_ops.kernels["swa_kv_store_f16"], ((tot_kv + 255)//256, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQiiii", self.d_df_k, self.d_df_v, self.d_swa_k[l], self.d_swa_v[l], self.NKV, self.SWA_WIN, pos0, n_tok))
    self.ctx.flush()

  def draft_block(self, anchor_id: int, ctx_len: int):
    # Input = [anchor_id, MASK_ID x 15] -> raw embed_tokens (NO embed_norm!)
    M = self.BLK
    blk_ids = [anchor_id] + [self.MASK_ID] * (M - 1)
    emb = (self.tgt.embed_mm[blk_ids].astype(np.uint32) << 16).view(np.float32)
    self.ctx.synchronize()
    self.ctx.ace.h2d(self.d_df_res, emb.tobytes())

    t = self.tgt
    for l in range(self.NL):
      ld = self.layers[l]
      # Attention sublayer with DFlash2DynConv
      self.ctx.launch(t.k_rmsnorm, (M, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQif", self.d_df_res, ld["in_ln"], self.d_df_x16, self.H, self.RMS_EPS))
      self.ctx.launch(self.k_lin16, (1664 // 4, M, 1), (128, 1, 1), 0,
                      struct.pack("<QQQii", self.d_df_x16, ld["ac_proj"], self.d_df_dyn, self.H, 1664))
      self.ctx.launch(self.k_conv_p, ((self.H + 255)//256, M, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQiii", self.d_df_x16, self.d_df_dyn, ld["ac_base"], self.d_df_c16, M, self.H, self.CONV_G))
      self._exl3(ld["projs"]["self_attn.q_proj"], self.d_df_c16, self.d_df_q, M)
      self._exl3(ld["projs"]["self_attn.k_proj"], self.d_df_c16, self.d_df_k, M)
      self._exl3(ld["projs"]["self_attn.v_proj"], self.d_df_c16, self.d_df_v, M)
      self.ctx.launch(self.k_qkr, (self.NQ, M, 1), (64, 1, 1), 0,
                      struct.pack("<QQiiff", self.d_df_q, ld["q_norm"], self.NQ, ctx_len, self.RMS_EPS, self.ROPE_TH))
      self.ctx.launch(self.k_qkr, (self.NKV, M, 1), (64, 1, 1), 0,
                      struct.pack("<QQiiff", self.d_df_k, ld["k_norm"], self.NKV, ctx_len, self.RMS_EPS, self.ROPE_TH))
      self.ctx.launch(self.k_attn_nc, (self.NQ, M, 1), (128, 1, 1), 0,
                      struct.pack("<QQQQQQiiiiif", self.d_df_q, self.d_df_k, self.d_df_v, self.d_swa_k[l], self.d_swa_v[l],
                                  self.d_df_ao, self.NQ, self.NKV, self.SWA_WIN, ctx_len, M, self.SM_SCALE))
      self._exl3(ld["projs"]["self_attn.o_proj"], self.d_df_ao, self.d_df_s32, M)
      self.ctx.launch(self.k_conv_f, ((self.H + 255)//256, M, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQiii", self.d_df_s32, self.d_df_dyn, ld["ac_base"], self.d_df_res, M, self.H, self.CONV_G))

      # MLP sublayer with DFlash2DynConv
      self.ctx.launch(t.k_rmsnorm, (M, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQif", self.d_df_res, ld["pa_ln"], self.d_df_x16, self.H, self.RMS_EPS))
      self.ctx.launch(self.k_lin16, (1664 // 4, M, 1), (128, 1, 1), 0,
                      struct.pack("<QQQii", self.d_df_x16, ld["mc_proj"], self.d_df_dyn, self.H, 1664))
      self.ctx.launch(self.k_conv_p, ((self.H + 255)//256, M, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQiii", self.d_df_x16, self.d_df_dyn, ld["mc_base"], self.d_df_c16, M, self.H, self.CONV_G))
      self._exl3(ld["projs"]["mlp.gate_proj"], self.d_df_c16, self.d_df_mg, M)
      self._exl3(ld["projs"]["mlp.up_proj"],   self.d_df_c16, self.d_df_mu, M)
      self.ctx.launch(t.k_silu, ((M * self.I + 255)//256, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQi", self.d_df_mg, self.d_df_mu, self.d_df_mg, M * self.I))
      self._exl3(ld["projs"]["mlp.down_proj"], self.d_df_mg, self.d_df_s32, M)
      self.ctx.launch(self.k_conv_f, ((self.H + 255)//256, M, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQiii", self.d_df_s32, self.d_df_dyn, ld["mc_base"], self.d_df_res, M, self.H, self.CONV_G))

    # Final norm on rows 1..15 (15 rows!) -> target lm_head -> top-16 + selector gate!
    rows = M - 1
    res_tail = self.d_df_res + self.H * 4
    self.ctx.launch(t.k_rmsnorm, (rows, 1, 1), (256, 1, 1), 0,
                    struct.pack("<QQQif", res_tail, self.d_norm, self.d_df_x16, self.H, self.RMS_EPS))
    # Gate projection uses PRE-OUT_MULT norm output? Wait: hidden_projection sees draft's post-norm state!
    # Unscale gate by 1/OUT_MULT or compute gate on raw norm? Let's compute gate directly on unscaled norm:
    # Actually norm was scaled by OUT_MULT, so multiplying gate by (1/OUT_MULT) on CPU is exact and zero extra kernel!
    self.ctx.launch(self.k_lin16, (self.SEL_RANK // 4, rows, 1), (128, 1, 1), 0,
                    struct.pack("<QQQii", self.d_df_x16, self.d_sel_hproj, self.d_gate, self.H, self.SEL_RANK))
    t._exl3(t.lm_head, self.d_df_x16, self.d_logits16, rows)
    self.ctx.launch(self.k_topk16, (rows, 1, 1), (512, 1, 1), 0,
                    struct.pack("<QQQiif", self.d_logits16, self.d_top_v, self.d_top_i, t.V, t.N_VOCAB_PAD, t.SOFTCAP))
    self.ctx.flush(); self.ctx.synchronize()

    unary = np.frombuffer(self.ctx.read_vram(self.d_top_v, rows * self.SEL_K * 4, ordered=False), dtype=np.float32).reshape(rows, self.SEL_K)
    cands = np.frombuffer(self.ctx.read_vram(self.d_top_i, rows * self.SEL_K * 4, ordered=False), dtype=np.int32).reshape(rows, self.SEL_K)
    gate  = np.frombuffer(self.ctx.read_vram(self.d_gate, rows * self.SEL_RANK * 2, ordered=False), dtype=np.float16).reshape(rows, self.SEL_RANK).astype(np.float32) * (1.0 / t.OUT_MULT)

    # Selector walk on Mac mini RAM (<0.1 ms!)
    path = [anchor_id]
    pred = anchor_id
    for i in range(rows):
      a_emb = (self.pred_cb[pred].astype(np.uint32) << 16).view(np.float32)
      b_emb = (self.succ_cb[cands[i]].astype(np.uint32) << 16).view(np.float32)
      scores = unary[i] + (b_emb @ (a_emb * gate[i]))
      best = int(np.argmax(scores))
      pred = int(cands[i, best])
      path.append(pred)
    return path

  def generate_spec(self, prompt: str, max_new: int = 128, global_splits: int = 72, override_seqlen: int = 0):
    t = self.tgt
    p = f"<|begin_of_text|><|start|>user<|message|>{prompt}<|eot|><|start|>assistant"
    ids = t.tok.encode(p, add_special_tokens=False).ids
    n = len(ids)

    # Prefill prompt in chunks of 16 while capturing taps and updating DFlash2 KV cache!
    t_pf0 = time.perf_counter()
    for off in range(0, n, self.BLK):
      chunk = ids[off:off + self.BLK]
      m = len(chunk)
      gva = self.get_verify_graph(m, False, global_splits)
      emb = (t.embed_mm[chunk].astype(np.uint32) << 16).view(np.float32)
      self.ctx.synchronize()
      self.ctx.mapped_mv[t.d_io_off:t.d_io_off + 16] = struct.pack("<iiii", off, off + m, 0, 0)
      self.ctx.ace.h2d(t.d_resid, emb.tobytes())
      self.ctx._submit(self.ctx._pushbuf(gva))
      self.ctx.synchronize()
      self.update_draft_kv(m, off)
    self.ctx.synchronize()
    t_pf = time.perf_counter() - t_pf0
    anchor = struct.unpack("<i", bytes(self.ctx.mapped_mv[t.d_io_off + 64:t.d_io_off + 68]))[0]

    # Ensure M=16 verify graph is compiled before timing speculative decode!
    g_ver16 = self.get_verify_graph(self.BLK, True, global_splits)

    gen = [anchor]
    pos = n
    rounds = 0
    total_acc = 0
    t_draft_s, t_ver_s, t_kv_s = 0.0, 0.0, 0.0
    t_dec0 = time.perf_counter()

    while len(gen) < max_new and anchor not in t.EOS_IDS:
      td0 = time.perf_counter()
      draft_ids = self.draft_block(anchor, pos)
      t_draft_s += time.perf_counter() - td0

      # Verify ALL 16 draft tokens in ONE M=16 target CUDA-graph launch!
      tv0 = time.perf_counter()
      emb = (t.embed_mm[draft_ids].astype(np.uint32) << 16).view(np.float32)
      tot_seq = override_seqlen if override_seqlen > 0 else (pos + self.BLK)
      ov = 1 if override_seqlen > 0 else 0
      self.ctx.mapped_mv[t.d_io_off:t.d_io_off + 16] = struct.pack("<iiii", pos, tot_seq, ov, 0)
      self.ctx.ace.h2d(t.d_resid, emb.tobytes())
      self.ctx._submit(self.ctx._pushbuf(g_ver16))
      self.ctx.synchronize()
      preds = struct.unpack("<16i", bytes(self.ctx.mapped_mv[t.d_io_off + 64:t.d_io_off + 128]))
      t_ver_s += time.perf_counter() - tv0

      # Lossless accept-while-match + bonus token!
      n_acc = 1
      for i in range(self.BLK - 1):
        if preds[i] == draft_ids[i + 1]:
          n_acc += 1
        else:
          break
      accepted = draft_ids[1:n_acc] + [preds[n_acc - 1]]

      tk0 = time.perf_counter()
      self.update_draft_kv(n_acc, pos)
      self.ctx.synchronize()
      t_kv_s += time.perf_counter() - tk0

      pos += n_acc
      rounds += 1
      total_acc += n_acc
      for tok in accepted:
        gen.append(tok)
        if tok in t.EOS_IDS or len(gen) >= max_new: break
      anchor = accepted[-1]

    t_dec = time.perf_counter() - t_dec0
    dec_toks = max(1, len(gen) - 1)
    return {
      "prompt_toks": n, "gen_toks": len(gen), "gen_ids": gen,
      "rounds": rounds, "avg_accept": total_acc / max(1, rounds),
      "decode_tps": dec_toks / t_dec, "decode_s": t_dec,
      "draft_ms": t_draft_s * 1000 / max(1, rounds),
      "verify_ms": t_ver_s * 1000 / max(1, rounds),
      "kv_upd_ms": t_kv_s * 1000 / max(1, rounds),
      "text": t.tok.decode(gen, skip_special_tokens=False),
    }

if __name__ == "__main__":
  tgt = MuseGlimmerRunner()
  # Free giant 3.85G arena so 1.04G DFlash2 + 200k Q4/K3V2 fits with tons of room!
  tgt.ctx.free(tgt.kv_arena)
  tgt.ctx.synchronize()
  tgt.kv_arena_bytes = int(1.60 * 1073741824)
  tgt.kv_arena = tgt.ctx.malloc(tgt.kv_arena_bytes)

  df = MuseDFlash2Runner(tgt)
  tgt.alloc_kv(4, 4, 200000, n_sinks=8, n_recent=64, comp_a=0.65)
  tgt.get_graph(1, True, 72)

  # 1. Exact lossless verification vs baseline target decode!
  p_test = "Write a concise Python function to compute the nth Fibonacci number using matrix exponentiation, with a brief explanation."
  base = tgt.generate(p_test, max_new=128)
  spec = df.generate_spec(p_test, max_new=128)
  exact_match = sum(1 for a, b in zip(base["gen_ids"], spec["gen_ids"]) if a == b)
  print(f"\n=== LOSSLESS CHECK (Q4 200k-alloc) ===")
  print(f"  Baseline: {base['decode_tps']:6.2f} tok/s ({base['gen_toks']} tok)")
  print(f"  DFlash-2: {spec['decode_tps']:6.2f} tok/s ({spec['gen_toks']} tok, {spec['rounds']} rounds, avg_accept={spec['avg_accept']:.2f} tok/round!)")
  print(f"  Breakdown/round: draft={spec['draft_ms']:.1f}ms | verify16={spec['verify_ms']:.1f}ms | kv_upd={spec['kv_upd_ms']:.1f}ms")
  print(f"  Exact token match: {exact_match}/{min(len(base['gen_ids']), len(spec['gen_ids']))} (speedup={spec['decode_tps']/base['decode_tps']:.2f}x!)")
  print(f"  Sample: {spec['text'][:180]!r}", flush=True)

  # 2. Benchmark across 3 workloads (Code, Math, Prose) + 200k KV active!
  workloads = [
    ("Code",  p_test),
    ("Math",  "Prove step by step that the sum of the first n odd integers equals n squared, and illustrate with n=5."),
    ("Prose", "Explain in clear paragraphs how GPU memory bandwidth, FlashDecoding, and Hadamard KV cache quantization interact during long-context LLM inference."),
  ]
  out = {
    "baseline_tps": round(base["decode_tps"], 2),
    "draft_vram_gib": round((df.weight_bytes + df.swa_bytes) / 1073741824, 3),
    "workloads": {},
    "kv_200k": {},
  }
  for wname, pr in workloads:
    s = df.generate_spec(pr, max_new=160)
    print(f"  [{wname:5s} @ short] {s['decode_tps']:6.2f} tok/s | avg_accept={s['avg_accept']:.2f} tok/rnd | draft={s['draft_ms']:.1f}ms ver16={s['verify_ms']:.1f}ms", flush=True)
    out["workloads"][wname] = {
      "tps": round(s["decode_tps"], 2), "avg_accept": round(s["avg_accept"], 2),
      "draft_ms": round(s["draft_ms"], 2), "verify_ms": round(s["verify_ms"], 2), "kv_upd_ms": round(s["kv_upd_ms"], 2),
    }

  # 3. Live 200,000-token KV cache + DFlash-2! (Q4 & K3V2)
  for kname, kb, vb in [("Q4", 4, 4), ("K3V2", 3, 2)]:
    tgt.alloc_kv(kb, vb, 200000, n_sinks=8, n_recent=64, comp_a=0.65)
    s200 = df.generate_spec(p_test, max_new=128, override_seqlen=200000)
    tot_gib = (tgt.weight_bytes + tgt.swa_total_bytes + df.weight_bytes + df.swa_bytes + tgt.kv_alloc["total_bytes"]) / 1073741824 + 0.15
    print(f"  [Code @ 200k {kname:4s}] {s200['decode_tps']:6.2f} tok/s | avg_accept={s200['avg_accept']:.2f} | draft={s200['draft_ms']:.1f}ms ver16={s200['verify_ms']:.1f}ms | TOTAL_VRAM={tot_gib:.2f} GiB", flush=True)
    out["kv_200k"][kname] = {
      "tps": round(s200["decode_tps"], 2), "avg_accept": round(s200["avg_accept"], 2),
      "verify_ms": round(s200["verify_ms"], 2), "total_vram_gib": round(tot_gib, 2),
    }

  open("/Users/sero/b5060/muse_dflash2_results.json", "w").write(json.dumps(out, indent=2))
  print("Saved /Users/sero/b5060/muse_dflash2_results.json!", flush=True)
