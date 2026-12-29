import json, math, os, struct, sys, time
from pathlib import Path
import numpy as np
import tokenizers
import tgcu

MODEL_DIR = Path.home() / "models/inkling-2-mini-exl3-3.60bpw"

def align256(n): return (n + 255) & ~255
def pg_bytes(b): return (32 * 128 * 2) if b == 16 else (32 * 4 * b * 4 + 32 * 4 * 2)

def bf16_to_f32(raw_bytes):
  u16 = np.frombuffer(raw_bytes, dtype=np.uint16)
  return (u16.astype(np.uint32) << 16).view(np.float32)

def f16_to_f32(raw_bytes):
  return np.frombuffer(raw_bytes, dtype=np.float16).astype(np.float32)

def exl3_smem_bytes(tn, bits, half_k):
  stages = 3 if (tn == 128 or bits <= 4) else 2
  tile_u16 = 16 * bits + (8 if half_k else 0)
  sh_a = 2 * 16 * 128 * 2
  sh_b = stages * 4 * (tn // 16) * (tile_u16 // 8) * 16
  epi = 16 * tn * 4
  return max(sh_a + sh_b, epi)

def build_mul1_codebook():
  s = np.arange(65536, dtype=np.uint64)
  prod = (s * np.uint64(0x83DCD12D)) & np.uint64(0xFFFFFFFF)
  bsum = (prod & 255) + ((prod >> 8) & 255) + ((prod >> 16) & 255) + ((prod >> 24) & 255)
  h = (1024.0 + bsum.astype(np.float32))
  k_inv = np.array([0x1eee], dtype=np.uint16).view(np.float16).astype(np.float32)[0]
  k_bias = np.array([0xc931], dtype=np.uint16).view(np.float16).astype(np.float32)[0]
  return (h * k_inv + k_bias).astype(np.float16).astype(np.float32)

def hadamard_256(x):
  # x: (..., 256) float32
  sh = x.shape
  y = x.reshape(-1, 256).copy()
  h = 1
  while h < 256:
    y = y.reshape(-1, 256 // (2 * h), 2, h)
    a, b = y[:, :, 0, :], y[:, :, 1, :]
    y = np.stack((a + b, a - b), axis=2)
    h <<= 1
  return y.reshape(sh) * (256.0 ** -0.5)

class SafetensorStore:
  def __init__(self, model_dir: Path):
    self.model_dir = model_dir
    self.weight_map = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    self.files, self.headers, self.data_off = {}, {}, {}
    for fn in set(self.weight_map.values()):
      f = open(model_dir / fn, "rb")
      n = struct.unpack("<Q", f.read(8))[0]
      hdr = json.loads(f.read(n))
      self.files[fn], self.headers[fn], self.data_off[fn] = f, hdr, 8 + n

  def info(self, key):
    fn = self.weight_map[key]
    return fn, self.headers[fn][key]

  def read_bytes(self, key):
    fn, meta = self.info(key)
    f = self.files[fn]
    s, e = meta["data_offsets"]
    f.seek(self.data_off[fn] + s)
    return f.read(e - s), meta["dtype"], meta["shape"]

  def mmap_i16(self, key):
    fn, meta = self.info(key)
    s, e = meta["data_offsets"]
    off = self.data_off[fn] + s
    return np.memmap(self.model_dir / fn, dtype=np.int16, mode="r", offset=off, shape=tuple(meta["shape"]))

class Inkling2Runner:
  def __init__(self, model_dir: Path = MODEL_DIR):
    t0 = time.perf_counter()
    self.model_dir = model_dir
    root_cfg = json.loads((model_dir / "config.json").read_text())
    self.cfg = root_cfg["text_config"]
    self.tok = tokenizers.Tokenizer.from_file(str(model_dir / "tokenizer.json")).compile()
    self.st = SafetensorStore(model_dir)

    # Quantized embedding table stays in Mac mini RAM (zero-copy mmap, 335 MiB!)
    self.embed_mm = self.st.mmap_i16("model.llm.embed.trellis") # [201024, 873]
    signs_b, _, _ = self.st.read_bytes("model.llm.embed.signs")
    self.embed_signs = np.frombuffer(signs_b, dtype=np.float16).reshape(9, 256).astype(np.float32)
    self.mul1_cb = build_mul1_codebook()
    self._bit_idx = np.arange(256, dtype=np.int64) * 6

    self.H = self.cfg["hidden_size"]              # 2304
    self.I = self.cfg["intermediate_size"]        # 1152
    self.NL = self.cfg["num_hidden_layers"]       # 24
    self.NQ = self.cfg["num_attention_heads"]     # 24
    self.NKV = self.cfg["num_key_value_heads"]    # 8
    self.D = self.cfg["head_dim"]                 # 128
    self.D_REL = self.cfg["d_rel"]                # 16
    self.REL_EXT = self.cfg["rel_extent"]         # 1024
    self.SWA_WIN = self.cfg["sliding_window_size"]# 1024
    self.V = self.cfg["unpadded_vocab_size"]      # 200058 (valid vocab)
    self.RMS_EPS = float(self.cfg["rms_norm_eps"])# 1e-6
    self.SM_SCALE = 1.0 / math.sqrt(self.D)
    self.QK_CLIP = float(self.cfg["qk_l2_clip_threshold"])
    self.REL_CLIP = float(self.cfg["rel_l2_clip_threshold"])
    self.LOG_ALPHA = float(self.cfg["log_scaling_alpha"])
    self.LOG_FLOOR = float(self.cfg["log_scaling_n_floor"])
    self.SOFTCAP = float(self.cfg["final_logit_softcapping"])
    self.GATE_SC = float(self.cfg["mlp_gate_softcap"])
    self.UP_SC = float(self.cfg["mlp_up_softcap"])
    self.ROUTE_SCALE = float(self.cfg["route_scale"])
    self.NE = self.cfg["n_routed_experts"]        # 128
    self.TOPK = self.cfg["num_experts_per_tok"]   # 8
    self.BS = self.cfg["n_layers_per_attn_res_block"] # 6
    self.MAX_BLOCKS = self.NL // self.BS          # 4
    self.SLOTS = 1 + self.MAX_BLOCKS + 2          # 7
    self.LOCAL_IDS = set(self.cfg["local_layer_ids"])
    self.CORE_START = self.cfg["loop_config"]["core_start"] # 6
    self.CORE_END = self.cfg["loop_config"]["core_end"]     # 18
    self.NUM_PASSES = self.cfg["loop_config"]["num_passes"] # 3
    self.EOS_IDS = {200006, 200010} # <|content_model_end_sampling|>, <|end_message|>

    # Build 48-step execution schedule: (layer_idx, pass_idx, eff_idx, is_swa, swa_or_glob_slot)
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
    self.NUM_SWA_EFF = swa_c   # 40
    self.NUM_GLOB_EFF = glob_c # 8

    self.ctx = tgcu.Context()
    self.mod_exl3 = tgcu.Module(self.ctx, open("/Users/sero/b5060/exl3_splitk_sm120.cubin", "rb").read())
    self.mod_moe  = tgcu.Module(self.ctx, open("/Users/sero/b5060/exl3_moe_splitk_sm120.cubin", "rb").read())
    self.mod_ops  = tgcu.Module(self.ctx, open("/Users/sero/b5060/muse_ops_kv_sm120.cubin", "rb").read())
    self.mod_kv   = tgcu.Module(self.ctx, open("/Users/sero/b5060/kv_paged_tc_sm120.cubin", "rb").read())
    self.mod_ink  = tgcu.Module(self.ctx, open("/Users/sero/b5060/inkling2_ops_sm120.cubin", "rb").read())

    # Cache dense EXL3 kernels (TN=128)
    self.exl3_k = {}
    for bits in (2, 3, 4, 5, 6, 7, 8):
      for hk in (False, True):
        if bits in (4, 5, 6, 7, 8) and hk: continue
        for fp32 in (False, True):
          pat = f"Li{bits}E{'Lb1E' if hk else 'Lb0E'}{'Lb1E' if fp32 else 'Lb0E'}Li2ELi128E"
          for nm, k in self.mod_exl3.kernels.items():
            if pat in nm: self.exl3_k[(bits, hk, fp32)] = k; break

    # Cache MoE EXL3 3.5bpw kernels (FP16 for gate/up, FP32 for down)
    for nm, k in self.mod_moe.kernels.items():
      if "Li3ELb1ELb0ELi2ELi128E" in nm: self.k_moe_f16 = k
      if "Li3ELb1ELb1ELi2ELi128E" in nm: self.k_moe_f32 = k

    self.k_expand     = self.mod_ink.kernels["inkling_expand_embed_f32"]
    self.k_restart    = self.mod_ink.kernels["inkling_loop_restart_f32"]
    self.k_ar_mix     = self.mod_ink.kernels["inkling_attn_res_mix_f16"]
    self.k_final_norm = self.mod_ink.kernels["inkling_final_collapse_norm_f16"]
    self.k_dyn_taps   = self.mod_ink.kernels["inkling_dyn_taps_f32"]
    self.k_cconv_f16  = self.mod_ink.kernels["inkling_causal_conv_f16"]
    self.k_cconv_app  = self.mod_ink.kernels["inkling_causal_conv_apply_f32"]
    self.k_hclip      = self.mod_ink.kernels["inkling_head_clip_ind_f16"]
    self.k_vnorm      = self.mod_ink.kernels["inkling_v_rmsnorm_f16"]
    self.k_sink_proj  = self.mod_ink.kernels["inkling_sink_proj_f32"]
    self.k_rel_eval   = self.mod_ink.kernels["inkling_rel_bias_eval_f16"]
    self.k_router     = self.mod_ink.kernels["inkling_router_dots_top8"]
    self.k_softcap_sw = self.mod_ink.kernels["inkling_softcap_swiglu_f16"]
    self.k_moe_sum    = self.mod_ink.kernels["inkling_moe_weighted_sum_f32"]
    self.k_swa_attn   = self.mod_ink.kernels["inkling_swa_attn_rel_sink_ind_f16"]
    self.k_glob_red   = self.mod_ink.kernels["inkling_paged_attn_reduce_h32_sink_gate_f16"]
    self.k_swa_st     = self.mod_ops.kernels["swa_kv_store_ind_f16"]
    self.k_argmax     = self.mod_ops.kernels["softcap_argmax_f32"]

    self.kv_store_ind, self.kv_attn_ind = {}, {}
    for kb, vb in [(16,16),(8,8),(4,4),(4,3),(4,2),(3,2),(2,2)]:
      pat = f"ILi{kb}ELi{vb}EE"
      for nm, k in self.mod_kv.kernels.items():
        if "paged_kv_store_h32_ind" in nm and pat in nm: self.kv_store_ind[(kb, vb)] = k
      for nm, k in self.mod_ink.kernels.items():
        if "inkling_paged_attn_tc_h32_rel_ind" in nm and pat in nm: self.kv_attn_ind[(kb, vb)] = k

    self._load_weights()
    self._alloc_scratch()
    self.kv_alloc = None
    self.kv_arena_bytes = int(3.75 * 1073741824)
    self.kv_arena = self.ctx.malloc(self.kv_arena_bytes)
    self.graphs = {}
    print(f"[Inkling2] Ready in {time.perf_counter()-t0:.1f}s | weights={self.weight_bytes/1073741824:.3f} GiB VRAM | 40-SWA={self.swa_total_bytes/1048576:.1f} MiB | 8-Glob arena=3.75 GiB", flush=True)

  def lookup_embed(self, token_ids):
    rows = np.asarray(self.embed_mm[token_ids], dtype=np.int16) # (M, 873)
    M = rows.shape[0]
    rings = rows.reshape(M * 9, 97)
    scales = rings[:, 0].view(np.float16).astype(np.float32) # (M*9,)
    stream = rings[:, 1:].view(np.uint16).astype(np.int64)   # (M*9, 96)
    b = self._bit_idx
    w_idx = b >> 4
    w_nxt = (w_idx + 1) % 96
    win = stream[:, w_idx] | (stream[:, w_nxt] << 16)
    syms = (win >> (b & 15)) & 63
    states = syms | (np.roll(syms, 1, axis=1) << 6) | (np.roll(syms, 2, axis=1) << 12)
    states &= 0xFFFF
    vals = self.mul1_cb[states] * scales[:, None]
    out = hadamard_256(vals).reshape(M, 9, 256) * self.embed_signs[None, :, :]
    return out.reshape(M, self.H).astype(np.float32)

  def _load_weights(self):
    # Pre-calculate exact contiguous slab layout for ALL model.llm weights!
    total, layout = 0, {}
    def reserve(tag, nbytes):
      nonlocal total
      off = total; total += align256(nbytes); layout[tag] = (off, nbytes); return off

    reserve("embed_norm", self.H * 4)
    reserve("final_norm", self.H * 4)
    reserve("output_query", self.H * 4)
    for suf in (".trellis", ".suh", ".svh"):
      _, meta = self.st.info(f"model.llm.unembed{suf}")
      s, e = meta["data_offsets"]
      reserve(f"unembed{suf}", e - s)

    # Global message queries for loop layers 6..17 (packed per layer!)
    self.layers = []
    for l in range(self.NL):
      is_swa = l in self.LOCAL_IDS
      in_loop = self.CORE_START <= l < self.CORE_END
      lk = f"model.llm.layers.{l}"
      ld = {"is_swa": is_swa, "in_loop": in_loop}
      if l > 0:
        _, m = self.st.info(f"model.llm.attn_res.attn_queries.{l-1}")
        s, e = m["data_offsets"]; reserve(f"L{l}.aq", e - s)
      reserve(f"L{l}.mq", self.H * 4)
      if is_swa:
        reserve(f"L{l}.attn_nw", self.H * 4)
      else:
        reserve(f"L{l}.attn_nw", 3 * self.H * 4)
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

      # Dense attention EXL3 projections
      for pn in ("wq_du", "wk_dv", "wv_dv", "gate_attn", "wr_du", "wo_ud"):
        for suf in (".trellis", ".suh", ".svh"):
          _, meta = self.st.info(f"{lk}.attn.{pn}{suf}")
          s, e = meta["data_offsets"]; reserve(f"L{l}.{pn}{suf}", e - s)

      # HeadClip scales, rel bank, sink_proj, causal convs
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

      # MoE router + 128 experts contiguously stacked per projection!
      reserve(f"L{l}.router_w", self.NE * self.H * 2)
      reserve(f"L{l}.router_b", self.NE * 2)
      for mp in ("gate_proj", "up_proj", "down_proj"):
        _, mt = self.st.info(f"{lk}.mlp.experts.0.{mp}.trellis")
        _, msu = self.st.info(f"{lk}.mlp.experts.0.{mp}.suh")
        _, msv = self.st.info(f"{lk}.mlp.experts.0.{mp}.svh")
        t_sz = mt["data_offsets"][1] - mt["data_offsets"][0]
        su_sz = msu["data_offsets"][1] - msu["data_offsets"][0]
        sv_sz = msv["data_offsets"][1] - msv["data_offsets"][0]
        assert t_sz % 256 == 0 and su_sz % 256 == 0 and sv_sz % 256 == 0
        reserve(f"L{l}.moe.{mp}.trellis", self.NE * t_sz)
        reserve(f"L{l}.moe.{mp}.suh", self.NE * su_sz)
        reserve(f"L{l}.moe.{mp}.svh", self.NE * sv_sz)
      self.layers.append(ld)

    self.weight_bytes = total
    print(f"[Inkling2] Allocating single {total/1073741824:.3f} GiB VRAM weight slab...", flush=True)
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
      assert len(raw) == nbytes, f"{tag}: got {len(raw)} expected {nbytes}"
      assert off == stage_base + len(stage), f"order mismatch {tag}: off={off} vs {stage_base+len(stage)}"
      pad = align256(nbytes) - nbytes
      if len(stage) + nbytes + pad > STAGE_MAX and stage: flush_stage()
      if nbytes + pad > STAGE_MAX:
        flush_stage()
        for pos in range(0, nbytes, STAGE_MAX):
          self.ctx.write_vram(self.d_weights + off + pos, raw[pos:pos + STAGE_MAX])
        if pad: self.ctx.write_vram(self.d_weights + off + nbytes, bytes(pad))
        stage_base = off + nbytes + pad
      else:
        stage.extend(raw)
        if pad: stage.extend(bytes(pad))
      return self.d_weights + off

    def emit_exl3(tag_pref, key_pref, fp32):
      tr_b, _, tr_sh = self.st.read_bytes(key_pref + ".trellis")
      su_b, _, _     = self.st.read_bytes(key_pref + ".suh")
      sv_b, _, _     = self.st.read_bytes(key_pref + ".svh")
      K, N, w16 = tr_sh[0] * 16, tr_sh[1] * 16, tr_sh[2]
      bits, half_k = w16 // 16, (w16 % 16) == 8
      k = self.exl3_k[(bits, half_k, fp32)]
      smem = exl3_smem_bytes(128, bits, half_k)
      ntiles = N // 128
      if ntiles <= 4:    ksplit = min(K // 128, 12)
      elif ntiles <= 12: ksplit = min(K // 128, 4)
      elif ntiles <= 24: ksplit = min(K // 128, 2)
      else:              ksplit = 1
      va_tr = emit(tag_pref + ".trellis", tr_b)
      va_su = emit(tag_pref + ".suh", su_b)
      va_sv = emit(tag_pref + ".svh", sv_b)
      return (k, va_tr, va_su, va_sv, K, N, ntiles, ksplit, smem)

    # Top-level tensors
    self.d_embed_norm = emit("embed_norm", bf16_to_f32(self.st.read_bytes("model.llm.embed_norm.weight")[0]).tobytes())
    self.d_final_norm = emit("final_norm", bf16_to_f32(self.st.read_bytes("model.llm.norm.weight")[0]).tobytes())
    self.d_out_query  = emit("output_query", self.st.read_bytes("model.llm.attn_res.output_query")[0])
    self.unembed = emit_exl3("unembed", "model.llm.unembed", True)

    # Cross-pass message query banks (F32 [24, 2304])
    cp_q   = np.frombuffer(self.st.read_bytes("model.llm.middle_cycle_cross_pass_queries")[0], dtype=np.float32).reshape(24, self.H)
    cp_kvq = np.frombuffer(self.st.read_bytes("model.llm.middle_cycle_cross_pass_kv_queries")[0], dtype=np.float32).reshape(24, self.H)

    s_stat = 5.0 ** -0.5
    s_dyn  = 9.0 ** -0.5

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
        ld["attn_msgq"] = emit(f"L{l}.attn_msgq", amq.tobytes())
        ld["mlp_msgq"]  = emit(f"L{l}.mlp_msgq", cp_q[2 * j + 1].tobytes())
        ld["attn_gdown"]   = emit(f"L{l}.attn_gdown",   b"".join(self.st.read_bytes(f"{lk}.controllers.{c}.down_weight")[0] for c in ("attn","k","v")))
        ld["attn_gforget"] = emit(f"L{l}.attn_gforget", b"".join(self.st.read_bytes(f"{lk}.controllers.{c}.forget_weight")[0] for c in ("attn","k","v")))
        ld["attn_ggain"]   = emit(f"L{l}.attn_ggain",   b"".join(self.st.read_bytes(f"{lk}.controllers.{c}.gain_weight")[0] for c in ("attn","k","v")))
        ld["mlp_gdown"]    = emit(f"L{l}.mlp_gdown",    self.st.read_bytes(f"{lk}.controllers.mlp.down_weight")[0])
        ld["mlp_gforget"]  = emit(f"L{l}.mlp_gforget",  self.st.read_bytes(f"{lk}.controllers.mlp.forget_weight")[0])
        ld["mlp_ggain"]    = emit(f"L{l}.mlp_ggain",    self.st.read_bytes(f"{lk}.controllers.mlp.gain_weight")[0])

      for pn, fp32 in (("wq_du",False),("wk_dv",False),("wv_dv",False),("gate_attn",False),("wr_du",False),("wo_ud",True)):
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
        # Emit all 128 experts contiguously!
        off_tr, _ = layout[f"L{l}.moe.{mp}.trellis"]
        off_su, _ = layout[f"L{l}.moe.{mp}.suh"]
        off_sv, _ = layout[f"L{l}.moe.{mp}.svh"]
        tr_buf = bytearray()
        for e in range(self.NE): tr_buf.extend(self.st.read_bytes(f"{lk}.mlp.experts.{e}.{mp}.trellis")[0])
        va_tr = emit(f"L{l}.moe.{mp}.trellis", bytes(tr_buf))
        su_buf = bytearray()
        for e in range(self.NE): su_buf.extend(self.st.read_bytes(f"{lk}.mlp.experts.{e}.{mp}.suh")[0])
        va_su = emit(f"L{l}.moe.{mp}.suh", bytes(su_buf))
        sv_buf = bytearray()
        for e in range(self.NE): sv_buf.extend(self.st.read_bytes(f"{lk}.mlp.experts.{e}.{mp}.svh")[0])
        va_sv = emit(f"L{l}.moe.{mp}.svh", bytes(sv_buf))
        _, mt = self.st.info(f"{lk}.mlp.experts.0.{mp}.trellis")
        sh = mt["shape"]
        K, N = sh[0] * 16, sh[1] * 16
        stride_u16 = sh[0] * sh[1] * sh[2]
        ld[f"moe_{mp}"] = (va_tr, va_su, va_sv, K, N, stride_u16)

      if (l + 1) % 6 == 0:
        print(f"  uploaded {l+1}/{self.NL} layers ({time.perf_counter()-t_up:.1f}s)...", flush=True)

    flush_stage()
    dt = time.perf_counter() - t_up
    print(f"  weights uploaded: {total/1048576:.1f} MiB in {dt:.1f}s ({total/1048576/dt:.1f} MiB/s)", flush=True)

  def _alloc_scratch(self):
    self.MAX_M = 16
    self.MAX_SPLITS = 18  # 8 KV heads * 18 splits = 144 blocks = 4.00 exact waves on 36 SMs!
    self.d_locks = self.ctx.malloc((1050692 + 1024 * 1024) * 4)
    self.ctx.write_vram(self.d_locks, bytes((1050692 + 1024 * 1024) * 4))
    self.d_emb   = self.ctx.malloc(self.MAX_M * self.H * 4)
    self.d_stack = self.ctx.malloc(self.MAX_M * self.SLOTS * self.H * 4)
    self.d_roles = self.ctx.malloc(3 * self.MAX_M * self.H * 2) # up to 3 roles [r, M, H]
    self.d_q     = self.ctx.malloc(self.MAX_M * self.NQ * self.D * 2)
    self.d_k_raw = self.ctx.malloc(self.MAX_M * self.NKV * self.D * 2)
    self.d_v_raw = self.ctx.malloc(self.MAX_M * self.NKV * self.D * 2)
    self.d_k     = self.ctx.malloc(self.MAX_M * self.NKV * self.D * 2)
    self.d_v     = self.ctx.malloc(self.MAX_M * self.NKV * self.D * 2)
    self.d_g     = self.ctx.malloc(self.MAX_M * self.NQ * self.D * 2)
    self.d_r     = self.ctx.malloc(self.MAX_M * self.NQ * self.D_REL * 2)
    self.d_reltb = self.ctx.malloc(self.MAX_M * self.NQ * self.REL_EXT * 2)
    self.d_sinks = self.ctx.malloc(self.MAX_M * self.NQ * 4)
    self.d_dtaps = self.ctx.malloc(self.MAX_M * 32 * 4)
    self.d_aout  = self.ctx.malloc(self.MAX_M * self.NQ * self.D * 2)
    self.d_sub32 = self.ctx.malloc(self.MAX_M * self.H * 4)
    self.d_topk_ids = self.ctx.malloc(self.MAX_M * self.TOPK * 4)
    self.d_topk_w   = self.ctx.malloc(self.MAX_M * self.TOPK * 4)
    self.d_mgate    = self.ctx.malloc(self.MAX_M * self.TOPK * self.I * 2)
    self.d_mup      = self.ctx.malloc(self.MAX_M * self.TOPK * self.I * 2)
    self.d_mout     = self.ctx.malloc(self.MAX_M * self.TOPK * self.H * 4)
    self.d_fnorm_x  = self.ctx.malloc(self.H * 2)
    self.N_VOCAB_PAD = self.unembed[5] # 201088
    self.d_logits   = self.ctx.malloc(self.N_VOCAB_PAD * 4)
    self.d_part_o   = self.ctx.malloc(self.MAX_M * self.NQ * self.MAX_SPLITS * self.D * 4)
    self.d_part_ml  = self.ctx.malloc(self.MAX_M * self.NQ * self.MAX_SPLITS * 2 * 4)

    self.d_io_va, self.d_io_off = self.ctx.mapped_alloc(4096)
    self.d_state   = self.d_io_va + 0
    self.d_out_id  = self.d_io_va + 64
    self.d_out_val = self.d_io_va + 128

    # 48 effective layers x 4 conv tails in ONE resettable slab (~3.2 MiB!)
    kv_t = align256(3 * self.NKV * self.D * 2)   # 6144 B
    h_t  = align256(3 * self.H * 4)              # 27648 B
    per_eff = 2 * kv_t + 2 * h_t
    self.tails_bytes = len(self.schedule) * per_eff
    self.d_tails = self.ctx.malloc(self.tails_bytes)
    self.tail_ptrs = []
    for i in range(len(self.schedule)):
      b = self.d_tails + i * per_eff
      self.tail_ptrs.append((b, b + kv_t, b + 2 * kv_t, b + 2 * kv_t + h_t))
    self.reset_tails()

    # 40 effective SWA FP16 ring buffers (window=1024, 8 KV heads, 160 MiB fixed!)
    swa_layer_bytes = self.SWA_WIN * self.NKV * self.D * 2
    self.swa_total_bytes = self.NUM_SWA_EFF * 2 * swa_layer_bytes
    self.d_swa_slab = self.ctx.malloc(self.swa_total_bytes)
    self.d_swa_k = [self.d_swa_slab + (2 * i) * swa_layer_bytes for i in range(self.NUM_SWA_EFF)]
    self.d_swa_v = [self.d_swa_slab + (2 * i + 1) * swa_layer_bytes for i in range(self.NUM_SWA_EFF)]

  def reset_tails(self):
    self.ctx.write_vram(self.d_tails, bytes(self.tails_bytes))

  def _free_graphs(self):
    for va in self.graphs.values(): self.ctx.free(va)
    self.graphs.clear()

  def alloc_kv(self, kb: int, vb: int, max_seq: int, n_sinks: int = 8, n_recent: int = 64, comp_a: float = 0.65):
    self._free_graphs()
    if kb >= 8 and vb >= 8: comp_a = 0.0
    if kb == 16 and vb == 16: n_sinks = 0; n_recent = 0
    num_pages = (max_seq + 31) // 32
    ng = self.NUM_GLOB_EFF # 8
    kp_layer = align256(num_pages * self.NKV * pg_bytes(kb))
    vp_layer = align256(num_pages * self.NKV * pg_bytes(vb))
    ks_layer = align256(max(1, n_sinks) * self.NKV * self.D * 2) if n_sinks > 0 else 0
    kr_layer = align256(max(1, n_recent) * self.NKV * self.D * 2) if n_recent > 0 else 0
    per_layer = kp_layer + vp_layer + 2 * ks_layer + 2 * kr_layer
    total = ng * per_layer
    assert total <= self.kv_arena_bytes, f"KV {total/1073741824:.2f} GiB > arena {self.kv_arena_bytes/1073741824:.2f} GiB"
    k_p, v_p, k_s, v_s, k_r, v_r = [], [], [], [], [], []
    for i in range(ng):
      b = self.kv_arena + i * per_layer
      k_p.append(b); b += kp_layer
      v_p.append(b); b += vp_layer
      if n_sinks > 0: k_s.append(b); b += ks_layer; v_s.append(b); b += ks_layer
      else: k_s.append(0); v_s.append(0)
      if n_recent > 0: k_r.append(b); b += kr_layer; v_r.append(b); b += kr_layer
      else: k_r.append(0); v_r.append(0)
    self.kv_alloc = {
      "kb": kb, "vb": vb, "max_seq": max_seq, "n_sinks": n_sinks, "n_recent": n_recent,
      "comp_a": comp_a, "total_bytes": total,
      "kp": k_p, "vp": v_p, "ks": k_s, "vs": v_s, "kr": k_r, "vr": v_r,
    }
    return total

  def _exl3(self, proj, d_A, d_C, M):
    k, va_tr, va_su, va_sv, K, N, ntiles, ksplit, smem = proj
    self.ctx.launch(k, (ntiles, 1, ksplit), (128, 1, 1), smem,
                    struct.pack("<QQQiiiIQQQQ", d_A, va_tr, d_C, M, K, N, 0, self.d_locks, va_su, 0, va_sv))

  def _moe_exl3(self, moe_proj, k_moe, d_A, d_C, M, a_per_slot):
    va_tr, va_su, va_sv, K, N, stride_u16 = moe_proj
    smem = exl3_smem_bytes(128, 3, True)
    ntiles = N // 128
    # Signature: A_base(0), B_base(8), C_base(16), topk_ids(24), top_k(32), a_per_slot(36), size_k(40), size_n(44), stride_b_u16(48), locks(56), suh_base(64), svh_base(72)
    params = struct.pack("<QQQQiiiiQQQQ", d_A, va_tr, d_C, self.d_topk_ids, self.TOPK, a_per_slot, K, N, stride_u16, self.d_locks, va_su, va_sv)
    self.ctx.launch(k_moe, (ntiles * M * self.TOPK, 1, 1), (128, 1, 1), smem, params)

  def _record_forward(self, M: int, compute_logits: bool):
    assert not self.ctx.pending
    kv = self.kv_alloc
    kb, vb = kv["kb"], kv["vb"]
    k_st = self.kv_store_ind[(kb, vb)]
    k_at = self.kv_attn_ind[(kb, vb)]
    ns = self.MAX_SPLITS # 18 splits * 8 KV heads = 144 blocks!

    self.ctx.launch(self.k_expand, (M, 1, 1), (256, 1, 1), 0,
                    struct.pack("<QQQiif", self.d_emb, self.d_embed_norm, self.d_stack, self.H, self.SLOTS, self.RMS_EPS))

    for (l, p_idx, eff_i, is_swa, slot_i) in self.schedule:
      ld = self.layers[l]
      later_pass = 1 if (ld["in_loop"] and p_idx > 0) else 0
      t_kc, t_vc, t_ac, t_mc = self.tail_ptrs[eff_i]

      if l == self.CORE_START and later_pass:
        self.ctx.launch(self.k_restart, (M, 1, 1), (256, 1, 1), 0,
                        struct.pack("<Qii", self.d_stack, self.H, self.SLOTS))

      # --- ATTENTION SITE ---
      attn_nb = (l + self.BS - 1) // self.BS
      n_q0 = 1 if is_swa else 3
      n_w  = 1 if is_swa else 3
      n_roles = 3 if (not is_swa or later_pass) else 1
      self.ctx.launch(self.k_ar_mix, (M, n_roles, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQQQQQiiiiiiif",
                        self.d_stack, ld["aq"], ld["attn_msgq"] if later_pass else 0, ld["attn_nw"],
                        ld["attn_gdown"] if later_pass else 0, ld["attn_gforget"] if later_pass else 0, ld["attn_ggain"] if later_pass else 0,
                        self.d_roles, M, self.SLOTS, self.H, attn_nb, n_q0, n_w, later_pass, self.RMS_EPS))

      x_q = self.d_roles
      x_k = self.d_roles + (M * self.H * 2 if n_roles == 3 else 0)
      x_v = self.d_roles + (2 * M * self.H * 2 if n_roles == 3 else 0)

      self._exl3(ld["wq_du"],     x_q, self.d_q, M)
      self._exl3(ld["wk_dv"],     x_k, self.d_k_raw, M)
      self._exl3(ld["wv_dv"],     x_v, self.d_v_raw, M)
      self._exl3(ld["gate_attn"], x_q, self.d_g, M)
      self._exl3(ld["wr_du"],     x_q, self.d_r, M)

      # CausalConv on K and V (dynamic on global layers, static on SWA layers!)
      if is_swa:
        self.ctx.launch(self.k_cconv_f16, (4, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQQQiii", self.d_k_raw, t_kc, ld["k_sconv_w"], 0, self.d_k, M, 1024, 128))
        self.ctx.launch(self.k_cconv_f16, (4, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQQQiii", self.d_v_raw, t_vc, ld["v_sconv_w"], 0, self.d_v, M, 1024, 128))
      else:
        self.ctx.launch(self.k_dyn_taps, (32, M, 1), (256, 1, 1), 0,
                        struct.pack("<QQQi", x_k, ld["k_sconv_dp"], self.d_dtaps, self.H))
        self.ctx.launch(self.k_cconv_f16, (4, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQQQiii", self.d_k_raw, t_kc, ld["k_sconv_w"], self.d_dtaps, self.d_k, M, 1024, 128))
        self.ctx.launch(self.k_dyn_taps, (32, M, 1), (256, 1, 1), 0,
                        struct.pack("<QQQi", x_v, ld["v_sconv_dp"], self.d_dtaps, self.H))
        self.ctx.launch(self.k_cconv_f16, (4, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQQQiii", self.d_v_raw, t_vc, ld["v_sconv_w"], self.d_dtaps, self.d_v, M, 1024, 128))

      # V unweighted RMSNorm + Q/K/Rel HeadClip (log_scale only on global layers!)
      self.ctx.launch(self.k_vnorm, (self.NKV, M, 1), (128, 1, 1), 0,
                      struct.pack("<Qif", self.d_v, self.NKV, self.RMS_EPS))
      la = 0.0 if is_swa else self.LOG_ALPHA
      lf = self.LOG_FLOOR
      self.ctx.launch(self.k_hclip, (self.NQ, M, 1), (128, 1, 1), 0,
                      struct.pack("<QQQiifff", self.d_q, ld["q_clip_sc"], self.d_state, self.NQ, self.D, self.QK_CLIP, la, lf))
      self.ctx.launch(self.k_hclip, (self.NKV, M, 1), (128, 1, 1), 0,
                      struct.pack("<QQQiifff", self.d_k, 0, self.d_state, self.NKV, self.D, self.QK_CLIP, 0.0, lf))
      self.ctx.launch(self.k_hclip, (self.NQ, M, 1), (128, 1, 1), 0,
                      struct.pack("<QQQiifff", self.d_r, ld["rel_clip_sc"], self.d_state, self.NQ, self.D_REL, self.REL_CLIP, la, lf))

      # Sink logits + RelativeBias table [M, 24, 1024]
      self.ctx.launch(self.k_sink_proj, (self.NQ, M, 1), (256, 1, 1), 0,
                      struct.pack("<QQQi", x_q, ld["sink_w"], self.d_sinks, self.H))
      self.ctx.launch(self.k_rel_eval, (self.NQ, M, 1), (256, 1, 1), 0,
                      struct.pack("<QQQii", self.d_r, ld["rel_bank"], self.d_reltb, self.NQ, self.REL_EXT))

      if is_swa:
        tot_kv = M * self.NKV * self.D
        self.ctx.launch(self.k_swa_st, ((tot_kv + 255) // 256, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQQQiii", self.d_k, self.d_v, self.d_swa_k[slot_i], self.d_swa_v[slot_i], self.d_state, self.NKV, self.SWA_WIN, M))
        self.ctx.launch(self.k_swa_attn, (self.NQ, M, 1), (128, 1, 1), 0,
                        struct.pack("<QQQQQQQQiiif", self.d_q, self.d_g, self.d_swa_k[slot_i], self.d_swa_v[slot_i],
                                    self.d_reltb, self.d_sinks, self.d_aout, self.d_state, self.NQ, self.NKV, self.SWA_WIN, self.SM_SCALE))
      else:
        self.ctx.launch(k_st, (self.NKV, M, 1), (32, 1, 1), 0,
                        struct.pack("<QQQQQQQQQiiif", self.d_k, self.d_v, kv["kp"][slot_i], kv["vp"][slot_i],
                                    kv["ks"][slot_i], kv["vs"][slot_i], kv["kr"][slot_i], kv["vr"][slot_i],
                                    self.d_state, self.NKV, kv["n_sinks"], kv["n_recent"], kv["comp_a"]))
        self.ctx.launch(k_at, (self.NKV, ns, M), (128, 1, 1), 0,
                        struct.pack("<QQQQQQQQQQQiiiiiiff", self.d_q, kv["kp"][slot_i], kv["vp"][slot_i],
                                    kv["ks"][slot_i], kv["vs"][slot_i], kv["kr"][slot_i], kv["vr"][slot_i],
                                    self.d_reltb, self.d_part_o, self.d_part_ml, self.d_state,
                                    self.NQ, self.NKV, self.REL_EXT, kv["n_sinks"], kv["n_recent"], ns, self.SM_SCALE, kv["comp_a"]))
        self.ctx.launch(self.k_glob_red, (self.NQ, M, 1), (32, 1, 1), 0,
                        struct.pack("<QQQQQii", self.d_part_o, self.d_part_ml, self.d_sinks, self.d_g, self.d_aout, self.NQ, ns))

      self._exl3(ld["wo_ud"], self.d_aout, self.d_sub32, M)
      push_slot = (1 + attn_nb) if (l % self.BS == 0) else -1
      self.ctx.launch(self.k_cconv_app, (self.H // 256, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQiiii", self.d_sub32, t_ac, ld["attn_sconv_w"], self.d_stack, M, self.H, self.SLOTS, push_slot))

      # --- MoE MLP SITE ---
      mlp_nb = l // self.BS + 1
      self.ctx.launch(self.k_ar_mix, (M, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQQQQQiiiiiiif",
                        self.d_stack, ld["mq"], ld["mlp_msgq"] if later_pass else 0, ld["mlp_nw"],
                        ld["mlp_gdown"] if later_pass else 0, ld["mlp_gforget"] if later_pass else 0, ld["mlp_ggain"] if later_pass else 0,
                        self.d_roles, M, self.SLOTS, self.H, mlp_nb, 1, 1, later_pass, self.RMS_EPS))

      self.ctx.launch(self.k_router, (M, 1, 1), (128, 1, 1), 0,
                      struct.pack("<QQQQQif", self.d_roles, ld["router_w"], ld["router_b"], self.d_topk_ids, self.d_topk_w, self.H, self.ROUTE_SCALE))
      self._moe_exl3(ld["moe_gate_proj"], self.k_moe_f16, self.d_roles, self.d_mgate, M, 0)
      self._moe_exl3(ld["moe_up_proj"],   self.k_moe_f16, self.d_roles, self.d_mup,   M, 0)
      n_m = M * self.TOPK * self.I
      self.ctx.launch(self.k_softcap_sw, ((n_m + 255) // 256, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQiff", self.d_mgate, self.d_mup, self.d_mgate, n_m, self.GATE_SC, self.UP_SC))
      self._moe_exl3(ld["moe_down_proj"], self.k_moe_f32, self.d_mgate, self.d_mout, M, 1)
      self.ctx.launch(self.k_moe_sum, (self.H // 256, M, 1), (256, 1, 1), 0,
                      struct.pack("<QQQi", self.d_mout, self.d_topk_w, self.d_sub32, self.H))
      self.ctx.launch(self.k_cconv_app, (self.H // 256, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQiiii", self.d_sub32, t_mc, ld["mlp_sconv_w"], self.d_stack, M, self.H, self.SLOTS, -1))

    if compute_logits:
      self.ctx.launch(self.k_final_norm, (1, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQQiiif", self.d_stack, self.d_out_query, self.d_final_norm, self.d_fnorm_x, M - 1, self.SLOTS, self.H, self.RMS_EPS))
      self._exl3(self.unembed, self.d_fnorm_x, self.d_logits, 1)
      self.ctx.launch(self.k_argmax, (1, 1, 1), (512, 1, 1), 0,
                      struct.pack("<QQQiif", self.d_logits, self.d_out_id, self.d_out_val, self.V, self.N_VOCAB_PAD, self.SOFTCAP))

  def get_graph(self, M: int, compute_logits: bool) -> int:
    key = (M, compute_logits)
    if key not in self.graphs:
      self._record_forward(M, compute_logits)
      recs, self.ctx.pending = self.ctx.pending, []
      sz = sum(self.ctx._rec_size(r) for r in recs)
      va = self.ctx.malloc(sz)
      self.ctx.write_vram(va, self.ctx._layout(recs, va))
      self.graphs[key] = va
    return self.graphs[key]

  def run_graph(self, token_ids, pos0: int, compute_logits: bool = True, override_seqlen: int = 0):
    M = len(token_ids)
    gva = self.get_graph(M, compute_logits)
    tot_seq = override_seqlen if override_seqlen > 0 else (pos0 + M)
    ov_flag = 1 if override_seqlen > 0 else 0
    emb = self.lookup_embed(token_ids)
    self.ctx.synchronize()
    self.ctx.mapped_mv[self.d_io_off:self.d_io_off + 16] = struct.pack("<iiii", pos0, tot_seq, ov_flag, 0)
    self.ctx.ace.h2d(self.d_emb, emb.tobytes())
    self.ctx._submit(self.ctx._pushbuf(gva))

  def prefill(self, ids):
    self.reset_tails()
    n = len(ids)
    t0 = time.perf_counter()
    for off in range(0, n, self.MAX_M):
      chunk = ids[off:off + self.MAX_M]
      is_last = (off + len(chunk) == n)
      self.run_graph(chunk, off, compute_logits=is_last)
    self.ctx.synchronize()
    dt = time.perf_counter() - t0
    nxt = struct.unpack("<i", bytes(self.ctx.mapped_mv[self.d_io_off + 64:self.d_io_off + 68]))[0]
    val = struct.unpack("<f", bytes(self.ctx.mapped_mv[self.d_io_off + 128:self.d_io_off + 132]))[0]
    return nxt, val, dt

  def step(self, tok_id: int, pos: int, override_seqlen: int = 0):
    self.run_graph([tok_id], pos, compute_logits=True, override_seqlen=override_seqlen)
    self.ctx.synchronize()
    return struct.unpack("<i", bytes(self.ctx.mapped_mv[self.d_io_off + 64:self.d_io_off + 68]))[0]

  def read_logits(self):
    raw = self.ctx.read_vram(self.d_logits, self.V * 4)
    lg = np.frombuffer(raw, dtype=np.float32).copy()
    if self.SOFTCAP > 0: lg = self.SOFTCAP * np.tanh(lg / self.SOFTCAP)
    return lg

  def generate(self, prompt: str, max_new: int = 96, effort: str = "0.2"):
    p = f"<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|><|message_user|><|content_text|>{prompt}<|end_message|>"
    ids = self.tok.encode(p, add_special_tokens=False).ids
    self.get_graph(1, True)
    nxt, val, t_pf = self.prefill(ids)
    gen = [nxt]
    pos = len(ids)
    t_d0 = time.perf_counter()
    for _ in range(max_new - 1):
      if nxt in self.EOS_IDS: break
      nxt = self.step(nxt, pos)
      pos += 1
      gen.append(nxt)
    t_d = time.perf_counter() - t_d0
    return {
      "prompt_toks": len(ids), "gen_toks": len(gen), "gen_ids": gen,
      "prefill_tps": len(ids) / t_pf, "decode_tps": max(1, len(gen) - 1) / t_d,
      "text": self.tok.decode(gen, skip_special_tokens=False),
    }

def kld_and_cos(ref_lg, cand_lg):
  def sm(x): e = np.exp(x - x.max()); return e / e.sum()
  p, q = sm(ref_lg.astype(np.float64)), sm(cand_lg.astype(np.float64))
  kld = float(np.sum(p * (np.log(p + 1e-12) - np.log(q + 1e-12))))
  top256 = np.argpartition(ref_lg, -256)[-256:]
  a, b = ref_lg[top256].astype(np.float64), cand_lg[top256].astype(np.float64)
  cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
  return kld, cos, int(ref_lg.argmax() == cand_lg.argmax())

if __name__ == "__main__":
  r = Inkling2Runner()
  r.alloc_kv(16, 16, 8192)
  r.get_graph(16, False); r.get_graph(1, True)

  # 1. Sanity check coherent generation + math!
  res = r.generate("What is 17 * 23 + 89? Show brief steps and give the final number.", max_new=128, effort="0.2")
  print(f"\n=== INKLING-2-MINI SANITY ({res['prompt_toks']} tok | pf={res['prefill_tps']:.1f} tok/s | dec={res['decode_tps']:.2f} tok/s) ===")
  print(res["text"], flush=True)
  if "480" not in res["text"]:
    print("WARNING: 480 not found in sanity output — stopping before full benchmark so we can inspect!", flush=True)
    sys.exit(2)

  # 2. Full 7-Mode KV Cache Needle-in-a-Haystack (2,200 tokens -> needle >1,800 tok back -> OUTSIDE 1,024 SWA!)
  MODES = [
    ("FP16",   16, 16, 0.00),
    ("Q8",      8,  8, 0.00),
    ("Q4",      4,  4, 0.65),
    ("K4V3",    4,  3, 0.65),
    ("K4V2",    4,  2, 0.65),
    ("K3V2",    3,  2, 0.65),
    ("K2V2",    2,  2, 0.65),
  ]
  filler_para = (
    "Oceanographic monitoring stations along the North Atlantic ridge collect continuous salinity, "
    "barometric pressure, and acoustic current profiles at 30-minute intervals across seasonal cycles. "
    "Calibration teams verify conductivity cells annually against standard seawater reference ampoules "
    "and archive telemetry packets into quarterly hydrographic bulletins for climate reanalysis models. "
  )
  needle = "In the 2026 Reykjavik marine survey, sensor buoy B-19 recorded a peak depth temperature of 4.738 degrees Celsius. "
  niah_prompt = (
    "<|message_system|><|content_text|>Thinking effort level: 0.1<|end_message|>"
    "<|message_user|><|content_text|>Here is a marine research archive. Read it and answer the factual question at the end.\n\n"
    + filler_para * 4 + "\n" + needle + "\n" + filler_para * 32
    + "\nQuestion: According to the 2026 Reykjavik marine survey in the text above, what peak depth temperature did sensor buoy B-19 record? Give a short, direct answer.<|end_message|>"
  )
  niah_ids = r.tok.encode(niah_prompt, add_special_tokens=False).ids
  print(f"\n=== 1. INKLING-2-MINI NEEDLE-IN-A-HAYSTACK ({len(niah_ids)} tokens, needle >1800 tok back -> OUTSIDE 1024 SWA!) ===", flush=True)

  results = {
    "model": "thinkingmachines/Inkling-2-Mini-exl3@sc_3.60bpw",
    "gpu": "RTX 5060 Ti 16GB (GB206 sm_120) via USB4",
    "weight_gib": round(r.weight_bytes / 1073741824, 3),
    "swa_gib": round(r.swa_total_bytes / 1073741824, 3),
    "niah_prompt_tokens": len(niah_ids),
    "sanity_text": res["text"],
    "modes": {},
  }

  ref_logits, ref_rollout = None, None
  for name, kb, vb, comp_a in MODES:
    r.alloc_kv(kb, vb, max(4096, len(niah_ids) + 256), n_sinks=8, n_recent=64, comp_a=comp_a)
    r.get_graph(16, False); r.get_graph(1, True)
    nxt, val, t_pf = r.prefill(niah_ids)
    lg = r.read_logits()
    if ref_logits is None: ref_logits = lg.copy()
    kld, cos, top1 = kld_and_cos(ref_logits, lg)
    gen = [nxt]; pos = len(niah_ids)
    t_d0 = time.perf_counter()
    for _ in range(110):
      if nxt in r.EOS_IDS: break
      nxt = r.step(nxt, pos); pos += 1; gen.append(nxt)
    t_d = time.perf_counter() - t_d0
    dec_tps = max(1, len(gen) - 1) / t_d
    txt = r.tok.decode(gen, skip_special_tokens=False)
    if ref_rollout is None: ref_rollout = list(gen[:32])
    exact_match = sum(1 for a, b in zip(ref_rollout, gen[:32]) if a == b)
    needle_ok = ("4.738" in txt)
    snippet = txt.replace("\n", " ")[-95:]
    print(f"  {name:6s} | pf={len(niah_ids)/t_pf:5.1f} tok/s | dec={dec_tps:5.2f} tok/s | KLD={kld:.5f} | cos={cos:.6f} | top1={top1} | tok32={exact_match:2d}/32 | NEEDLE={'PASS' if needle_ok else 'FAIL'} | ...{snippet!r}", flush=True)
    results["modes"][name] = {
      "k_bits": kb, "v_bits": vb, "compand_a": comp_a,
      "prefill_tps_2k": round(len(niah_ids) / t_pf, 1),
      "decode_tps_2k": round(dec_tps, 2),
      "kld_2k": round(kld, 6), "logit_cos_2k": round(cos, 6),
      "top1_match": top1, "tok32_match": exact_match,
      "needle_pass": needle_ok, "needle_out": snippet,
      "seq_bench": {},
    }

  # 3. Live End-to-End 48-Effective-Layer Decode Speed & VRAM Matrix (64 -> 200k -> max inside 16 GB!)
  print("\n=== 2. INKLING-2-MINI LIVE END-TO-END DECODE SPEED & VRAM ACROSS CONTEXT LENGTHS ===", flush=True)
  for name, kb, vb, comp_a in MODES:
    per_tok = 8 * 8 * (pg_bytes(kb) + pg_bytes(vb)) / 32.0
    arena_max_seq = int((r.kv_arena_bytes - 32 * 1048576) / per_tok)
    max_test_seq = min(800000, (arena_max_seq // 32) * 32)
    r.alloc_kv(kb, vb, max_test_seq, n_sinks=8, n_recent=64, comp_a=comp_a)
    r.get_graph(16, False); r.get_graph(1, True)
    r.prefill(niah_ids[:32])
    seq_list = [64, 32768]
    for cand in (100000, 131072, 200000, 400000, 600000, 750000):
      if cand <= max_test_seq: seq_list.append(cand)
    row_str = []
    for sl in seq_list:
      for _ in range(2): r.step(100, 32, override_seqlen=sl)
      t0 = time.perf_counter()
      for i in range(10): r.step(100 + i, 32, override_seqlen=sl)
      ms = (time.perf_counter() - t0) * 1000.0 / 10.0
      tps = 1000.0 / ms
      kv_at_sl_gib = (8 * ((sl + 31) // 32) * 8 * (pg_bytes(kb) + pg_bytes(vb)) + (8 * 72 * 8 * 128 * 4 if kb < 16 else 0)) / 1073741824
      tot_vram_gib = (r.weight_bytes + r.swa_total_bytes) / 1073741824 + kv_at_sl_gib + 0.12
      results["modes"][name]["seq_bench"][str(sl)] = {
        "ms_per_tok": round(ms, 2), "tok_s": round(tps, 2),
        "kv_gib": round(kv_at_sl_gib, 3), "total_vram_gib": round(tot_vram_gib, 3),
      }
      lbl = f"{sl//1000}k" if sl >= 1000 else str(sl)
      row_str.append(f"{lbl}:{tps:5.2f}({ms:4.1f}ms,{kv_at_sl_gib:.2f}G)")
    free_for_kv = (15.65 - (r.weight_bytes + r.swa_total_bytes) / 1073741824 - 0.15) * 1073741824
    max_ctx_16g = int(free_for_kv / per_tok)
    results["modes"][name]["max_ctx_16g"] = max_ctx_16g
    print(f"  {name:6s} | max16G={max_ctx_16g//1000:4d}k | " + " | ".join(row_str), flush=True)

  open("/Users/sero/b5060/inkling2_results.json", "w").write(json.dumps(results, indent=2))
  print("\nSaved /Users/sero/b5060/inkling2_results.json!", flush=True)
