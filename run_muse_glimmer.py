import json, math, os, struct, sys, time
from pathlib import Path
import numpy as np
import tokenizers
import tgcu

MODEL_DIR = Path.home() / "models/muse-glimmer-1.5-30b-exl3-3.0bpw"

def align256(n): return (n + 255) & ~255

def pg_bytes(b):
  return (32 * 128 * 2) if b == 16 else (32 * 4 * b * 4 + 32 * 4 * 2)

def bf16_to_f32(raw_bytes):
  u16 = np.frombuffer(raw_bytes, dtype=np.uint16)
  return (u16.astype(np.uint32) << 16).view(np.float32)

def exl3_smem_bytes(tn, bits, half_k):
  stages = 3 if (tn == 128 or bits <= 4) else 2
  tile_u16 = 16 * bits + (8 if half_k else 0)
  sh_a = 2 * 16 * 128 * 2
  sh_b = stages * 4 * (tn // 16) * (tile_u16 // 8) * 16
  epi = 16 * tn * 4
  return max(sh_a + sh_b, epi)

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

  def mmap_embed(self, key):
    fn, meta = self.info(key)
    s, e = meta["data_offsets"]
    off = self.data_off[fn] + s
    return np.memmap(self.model_dir / fn, dtype=np.uint16, mode="r", offset=off, shape=tuple(meta["shape"]))

class MuseGlimmerRunner:
  def __init__(self, model_dir: Path = MODEL_DIR):
    t0 = time.perf_counter()
    self.model_dir = model_dir
    self.cfg = json.loads((model_dir / "config.json").read_text())["text_config"]
    self.tok = tokenizers.Tokenizer.from_file(str(model_dir / "tokenizer.json")).compile()
    self.st = SafetensorStore(model_dir)
    self.embed_mm = self.st.mmap_embed("model.language_model.embed_tokens.weight")

    self.H = self.cfg["hidden_size"]
    self.I = self.cfg["intermediate_size"]
    self.NL = self.cfg["num_hidden_layers"]
    self.NQ = self.cfg["num_attention_heads"]
    self.NKV = self.cfg["num_key_value_heads"]
    self.D = self.cfg["head_dim"]
    self.V = self.cfg["vocab_size"]
    self.SWA_WIN = self.cfg["sliding_window"]
    self.RMS_EPS = float(self.cfg["rms_norm_eps"])
    self.POST_EPS = float(self.cfg["post_norm_eps"])
    self.SM_SCALE = float(self.cfg["qk_scale_factor"]) / math.sqrt(self.D)
    self.OUT_MULT = float(self.cfg["output_multiplier"])
    self.SOFTCAP = float(self.cfg["final_logit_softcapping"])
    self.EOS_IDS = set(self.cfg["eos_token_id"] if isinstance(self.cfg["eos_token_id"], list) else [self.cfg["eos_token_id"], 200008])
    self.EOS_IDS.add(200008)
    self.layer_types = self.cfg["layer_types"]
    self.layer_rope = self.cfg["layer_rope_theta"]
    self.swa_layers = [i for i, t in enumerate(self.layer_types) if t == "sliding_attention"]
    self.full_layers = [i for i, t in enumerate(self.layer_types) if t == "full_attention"]
    self.swa_idx = {l: idx for idx, l in enumerate(self.swa_layers)}
    self.full_idx = {l: idx for idx, l in enumerate(self.full_layers)}

    self.ctx = tgcu.Context()
    self.mod_exl3 = tgcu.Module(self.ctx, open("/Users/sero/b5060/exl3_splitk_sm120.cubin", "rb").read())
    self.mod_ops  = tgcu.Module(self.ctx, open("/Users/sero/b5060/muse_ops_kv_sm120.cubin", "rb").read())
    self.mod_kv   = tgcu.Module(self.ctx, open("/Users/sero/b5060/kv_paged_tc_sm120.cubin", "rb").read())

    self.exl3_k = {}
    for bits in (2, 3, 4, 5, 6, 7, 8):
      for hk in (False, True):
        if bits in (4, 5, 6, 7, 8) and hk: continue
        for fp32 in (False, True):
          for tn in (128, 256):
            pat = f"Li{bits}E{'Lb1E' if hk else 'Lb0E'}{'Lb1E' if fp32 else 'Lb0E'}Li2ELi{tn}E"
            for nm, k in self.mod_exl3.kernels.items():
              if pat in nm:
                self.exl3_k[(bits, hk, fp32, tn)] = k
                break

    self.k_rmsnorm    = self.mod_ops.kernels["rmsnorm_f32_to_f16"]
    self.k_embnorm    = self.mod_ops.kernels["rmsnorm_unweighted_f32_inplace"]
    self.k_postadd    = self.mod_ops.kernels["rmsnorm_post_add_f32"]
    self.k_qknorm_ind = self.mod_ops.kernels["qk_norm_rope_ind_f16"]
    self.k_swa_st_ind = self.mod_ops.kernels["swa_kv_store_ind_f16"]
    self.k_swa_tc_sp  = self.mod_ops.kernels["swa_attn_tc_split_ind_f16"]
    self.k_swa_tc_rd  = self.mod_ops.kernels["swa_attn_tc_reduce_gate_f16"]
    self.k_silu       = self.mod_ops.kernels["silu_mul_f16"]
    self.k_argmax     = self.mod_ops.kernels["softcap_argmax_f32"]
    self.k_kv_red     = self.mod_kv.kernels["paged_attn_reduce_h32_gate_f16"]

    self.kv_store_ind = {}
    self.kv_attn_ind = {}
    for kb, vb in [(16,16),(8,8),(4,4),(4,3),(4,2),(3,2),(2,2)]:
      pat = f"ILi{kb}ELi{vb}EE"
      for nm, k in self.mod_kv.kernels.items():
        if "paged_kv_store_h32_ind" in nm and pat in nm: self.kv_store_ind[(kb, vb)] = k
        if "paged_attn_tc_h32_ind" in nm and pat in nm:  self.kv_attn_ind[(kb, vb)] = k

    self._load_weights()
    self._alloc_scratch()
    self.kv_alloc = None
    self.kv_arena_bytes = int(3.85 * 1073741824)
    self.kv_arena = self.ctx.malloc(self.kv_arena_bytes)
    self.graphs = {}
    print(f"[MuseGlimmer] Ready in {time.perf_counter()-t0:.1f}s | weights={self.weight_bytes/1073741824:.3f} GiB VRAM | SWA={self.swa_total_bytes/1048576:.1f} MiB", flush=True)

  def _load_weights(self):
    projs = [
      ("self_attn.q_proj", False), ("self_attn.k_proj", False),
      ("self_attn.v_proj", False), ("self_attn.gate_proj", False),
      ("self_attn.o_proj", True),
      ("mlp.gate_proj", False), ("mlp.up_proj", False), ("mlp.down_proj", True),
    ]
    norms = [
      ("input_layernorm.weight", 1.0), ("post_attention_layernorm.weight", 1.0),
      ("pre_feedforward_layernorm.weight", 1.0), ("post_feedforward_layernorm.weight", 1.0),
    ]
    total, layout = 0, {}
    def reserve(name, nbytes):
      nonlocal total
      off = total; total += align256(nbytes); layout[name] = (off, nbytes); return off

    self.layers = []
    for l in range(self.NL):
      pref = f"model.language_model.layers.{l}"
      for nn, _ in norms: reserve(f"{pref}.{nn}", self.H * 4)
      for pn, _ in projs:
        for suf in (".trellis", ".suh", ".svh"):
          _, meta = self.st.info(f"{pref}.{pn}{suf}")
          s, e = meta["data_offsets"]
          reserve(f"{pref}.{pn}{suf}", e - s)
      self.layers.append({"norms": {}, "projs": {}})

    reserve("model.language_model.norm.weight", self.H * 4)
    for suf in (".trellis", ".suh", ".svh"):
      _, meta = self.st.info(f"lm_head{suf}")
      s, e = meta["data_offsets"]
      reserve(f"lm_head{suf}", e - s)

    self.weight_bytes = total
    self.d_weights = self.ctx.malloc(total)

    t_up = time.perf_counter()
    STAGE_MAX = 32 * 1024 * 1024
    stage, stage_base = bytearray(), 0
    def flush_stage():
      nonlocal stage, stage_base
      if stage:
        self.ctx.write_vram(self.d_weights + stage_base, bytes(stage))
        stage_base += len(stage); stage = bytearray()

    def emit(name, raw: bytes):
      nonlocal stage, stage_base
      off, nbytes = layout[name]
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

    def make_proj(prefix, fp32):
      tr_b, _, tr_sh = self.st.read_bytes(prefix + ".trellis")
      su_b, _, _     = self.st.read_bytes(prefix + ".suh")
      sv_b, _, _     = self.st.read_bytes(prefix + ".svh")
      K, N, w16 = tr_sh[0] * 16, tr_sh[1] * 16, tr_sh[2]
      bits, half_k = w16 // 16, (w16 % 16) == 8
      # Use TN=256 for large N divisible by 256 (mlp.gate/up) for higher BW, TN=128 elsewhere
      tn = 256 if (N % 256 == 0 and N >= 19968 and bits <= 4) else 128
      threads = 256 if tn == 256 else 128
      k = self.exl3_k[(bits, half_k, fp32, tn)]
      smem = exl3_smem_bytes(tn, bits, half_k)
      ntiles = N // tn
      if ntiles <= 4:    ksplit = min(K // 128, 18)
      elif ntiles <= 36: ksplit = min(K // 128, 2)
      elif ntiles <= 60: ksplit = min(K // 128, 2)
      else:              ksplit = 1
      va_tr = self.d_weights + layout[prefix + ".trellis"][0]
      va_su = self.d_weights + layout[prefix + ".suh"][0]
      va_sv = self.d_weights + layout[prefix + ".svh"][0]
      emit(prefix + ".trellis", tr_b); emit(prefix + ".suh", su_b); emit(prefix + ".svh", sv_b)
      return (k, va_tr, va_su, va_sv, K, N, ntiles, ksplit, smem, threads)

    for l in range(self.NL):
      pref = f"model.language_model.layers.{l}"
      ld = self.layers[l]
      for nn, bias in norms:
        raw, _, _ = self.st.read_bytes(f"{pref}.{nn}")
        ld["norms"][nn] = self.d_weights + layout[f"{pref}.{nn}"][0]
        emit(f"{pref}.{nn}", (bf16_to_f32(raw) + bias).tobytes())
      for pn, fp32 in projs:
        ld["projs"][pn] = make_proj(f"{pref}.{pn}", fp32)
      if (l + 1) % 26 == 0:
        print(f"  uploaded {l+1}/{self.NL} layers ({time.perf_counter()-t_up:.1f}s)...", flush=True)

    raw_fn, _, _ = self.st.read_bytes("model.language_model.norm.weight")
    self.d_final_norm = self.d_weights + layout["model.language_model.norm.weight"][0]
    emit("model.language_model.norm.weight", (bf16_to_f32(raw_fn) * self.OUT_MULT).tobytes())
    self.lm_head = make_proj("lm_head", True)
    flush_stage()
    dt = time.perf_counter() - t_up
    print(f"  weights uploaded: {total/1048576:.1f} MiB in {dt:.1f}s ({total/1048576/dt:.1f} MiB/s)", flush=True)

  def _alloc_scratch(self):
    self.MAX_M = 16
    self.MAX_SPLITS = 72
    self.SWA_SPLITS = 16
    self.d_locks = self.ctx.malloc((1050692 + 2 * 1024 * 1024) * 4)
    self.ctx.write_vram(self.d_locks, bytes((1050692 + 2 * 1024 * 1024) * 4))
    self.d_resid = self.ctx.malloc(self.MAX_M * self.H * 4)
    self.d_sub32 = self.ctx.malloc(self.MAX_M * self.H * 4)
    self.d_x16   = self.ctx.malloc(self.MAX_M * self.H * 2)
    self.d_q     = self.ctx.malloc(self.MAX_M * self.NQ * self.D * 2)
    self.d_k     = self.ctx.malloc(self.MAX_M * self.NKV * self.D * 2)
    self.d_v     = self.ctx.malloc(self.MAX_M * self.NKV * self.D * 2)
    self.d_g     = self.ctx.malloc(self.MAX_M * self.NQ * self.D * 2)
    self.d_aout  = self.ctx.malloc(self.MAX_M * self.NQ * self.D * 2)
    self.d_mgate = self.ctx.malloc(self.MAX_M * self.I * 2)
    self.d_mup   = self.ctx.malloc(self.MAX_M * self.I * 2)
    self.N_VOCAB_PAD = self.lm_head[5]
    self.d_logits = self.ctx.malloc(self.N_VOCAB_PAD * 4)
    self.d_part_o = self.ctx.malloc(self.MAX_M * self.NQ * self.MAX_SPLITS * self.D * 4)
    self.d_part_ml = self.ctx.malloc(self.MAX_M * self.NQ * self.MAX_SPLITS * 2 * 4)

    # Direct BAR1-mapped control/output page (ZERO copy-engine roundtrips for state & argmax!)
    self.d_io_va, self.d_io_off = self.ctx.mapped_alloc(4096)
    self.d_state   = self.d_io_va + 0      # int32[4]: pos0, total_seqlen, override_flag, pad
    self.d_out_id  = self.d_io_va + 64     # int32[16]
    self.d_out_val = self.d_io_va + 128    # float32[16]

    # Fixed 39-layer SWA FP16 ring buffer (81.8 MiB total, regardless of context length!)
    swa_layer_bytes = self.SWA_WIN * self.NKV * self.D * 2
    self.swa_total_bytes = len(self.swa_layers) * 2 * swa_layer_bytes
    self.d_swa_slab = self.ctx.malloc(self.swa_total_bytes)
    self.d_swa_k = [self.d_swa_slab + (2 * i) * swa_layer_bytes for i in range(len(self.swa_layers))]
    self.d_swa_v = [self.d_swa_slab + (2 * i + 1) * swa_layer_bytes for i in range(len(self.swa_layers))]

  def _free_graphs(self):
    for va in self.graphs.values():
      self.ctx.free(va)
    self.graphs.clear()

  def alloc_kv(self, kb: int, vb: int, max_seq: int, n_sinks: int = 8, n_recent: int = 64, comp_a: float = 0.65):
    self._free_graphs()
    self.kv_alloc = None
    if kb >= 8 and vb >= 8: comp_a = 0.0
    if kb == 16 and vb == 16: n_sinks = 0; n_recent = 0
    num_pages = (max_seq + 31) // 32
    ng = len(self.full_layers)
    kp_layer = align256(num_pages * self.NKV * pg_bytes(kb))
    vp_layer = align256(num_pages * self.NKV * pg_bytes(vb))
    ks_layer = align256(max(1, n_sinks) * self.NKV * self.D * 2) if n_sinks > 0 else 0
    kr_layer = align256(max(1, n_recent) * self.NKV * self.D * 2) if n_recent > 0 else 0
    per_layer = kp_layer + vp_layer + 2 * ks_layer + 2 * kr_layer
    total = ng * per_layer
    assert total <= self.kv_arena_bytes, f'KV {total/1073741824:.2f} GiB > arena {self.kv_arena_bytes/1073741824:.2f} GiB'
    slab = self.kv_arena
    k_p, v_p, k_s, v_s, k_r, v_r = [], [], [], [], [], []
    for i in range(ng):
      b = slab + i * per_layer
      k_p.append(b); b += kp_layer
      v_p.append(b); b += vp_layer
      if n_sinks > 0: k_s.append(b); b += ks_layer; v_s.append(b); b += ks_layer
      else: k_s.append(0); v_s.append(0)
      if n_recent > 0: k_r.append(b); b += kr_layer; v_r.append(b); b += kr_layer
      else: k_r.append(0); v_r.append(0)
    self.kv_alloc = {
      "kb": kb, "vb": vb, "max_seq": max_seq, "num_pages": num_pages,
      "n_sinks": n_sinks, "n_recent": n_recent, "comp_a": comp_a,
      "slab": slab, "total_bytes": total,
      "kp": k_p, "vp": v_p, "ks": k_s, "vs": v_s, "kr": k_r, "vr": v_r,
    }
    return total

  def _exl3(self, proj, d_A, d_C, M):
    k, va_tr, va_su, va_sv, K, N, ntiles, ksplit, smem, threads = proj
    params = struct.pack("<QQQiiiIQQQQ", d_A, va_tr, d_C, M, K, N, 0, self.d_locks, va_su, 0, va_sv)
    self.ctx.launch(k, (ntiles, 1, ksplit), (threads, 1, 1), smem, params)

  def _record_forward(self, M: int, compute_logits: bool, global_splits: int = 72):
    assert not self.ctx.pending
    kv = self.kv_alloc
    kb, vb = kv["kb"], kv["vb"]
    k_st = self.kv_store_ind[(kb, vb)]
    k_at = self.kv_attn_ind[(kb, vb)]

    self.ctx.launch(self.k_embnorm, (M, 1, 1), (256, 1, 1), 0,
                    struct.pack("<Qif", self.d_resid, self.H, self.RMS_EPS))

    for l in range(self.NL):
      ld = self.layers[l]
      self.ctx.launch(self.k_rmsnorm, (M, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQif", self.d_resid, ld["norms"]["input_layernorm.weight"], self.d_x16, self.H, self.RMS_EPS))
      self._exl3(ld["projs"]["self_attn.q_proj"],    self.d_x16, self.d_q, M)
      self._exl3(ld["projs"]["self_attn.k_proj"],    self.d_x16, self.d_k, M)
      self._exl3(ld["projs"]["self_attn.v_proj"],    self.d_x16, self.d_v, M)
      self._exl3(ld["projs"]["self_attn.gate_proj"], self.d_x16, self.d_g, M)

      rope_th = float(self.layer_rope[l])
      self.ctx.launch(self.k_qknorm_ind, (self.NQ + self.NKV, M, 1), (64, 1, 1), 0,
                      struct.pack("<QQQiiff", self.d_q, self.d_k, self.d_state, self.NQ, self.NKV, self.RMS_EPS, rope_th))

      if self.layer_types[l] == "sliding_attention":
        si = self.swa_idx[l]
        tot_kv = M * self.NKV * self.D
        self.ctx.launch(self.k_swa_st_ind, ((tot_kv + 255) // 256, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQQQiii", self.d_k, self.d_v, self.d_swa_k[si], self.d_swa_v[si], self.d_state, self.NKV, self.SWA_WIN, M))
        self.ctx.launch(self.k_swa_tc_sp, (self.NKV, self.SWA_SPLITS, M), (128, 1, 1), 0,
                        struct.pack("<QQQQQQiiiif", self.d_q, self.d_swa_k[si], self.d_swa_v[si], self.d_part_o, self.d_part_ml, self.d_state,
                                    self.NQ, self.NKV, self.SWA_WIN, self.SWA_SPLITS, self.SM_SCALE))
        self.ctx.launch(self.k_swa_tc_rd, (self.NQ, M, 1), (32, 1, 1), 0,
                        struct.pack("<QQQQii", self.d_part_o, self.d_part_ml, self.d_g, self.d_aout, self.NQ, self.SWA_SPLITS))
      else:
        gi = self.full_idx[l]
        self.ctx.launch(k_st, (self.NKV, M, 1), (32, 1, 1), 0,
                        struct.pack("<QQQQQQQQQiiif", self.d_k, self.d_v, kv["kp"][gi], kv["vp"][gi],
                                    kv["ks"][gi], kv["vs"][gi], kv["kr"][gi], kv["vr"][gi],
                                    self.d_state, self.NKV, kv["n_sinks"], kv["n_recent"], kv["comp_a"]))
        self.ctx.launch(k_at, (self.NKV, global_splits, M), (128, 1, 1), 0,
                        struct.pack("<QQQQQQQQQQiiiiiff", self.d_q, kv["kp"][gi], kv["vp"][gi],
                                    kv["ks"][gi], kv["vs"][gi], kv["kr"][gi], kv["vr"][gi],
                                    self.d_part_o, self.d_part_ml, self.d_state,
                                    self.NQ, self.NKV, kv["n_sinks"], kv["n_recent"], global_splits, self.SM_SCALE, kv["comp_a"]))
        self.ctx.launch(self.k_kv_red, (self.NQ, M, 1), (32, 1, 1), 0,
                        struct.pack("<QQQQii", self.d_part_o, self.d_part_ml, self.d_g, self.d_aout, self.NQ, global_splits))

      self._exl3(ld["projs"]["self_attn.o_proj"], self.d_aout, self.d_sub32, M)
      self.ctx.launch(self.k_postadd, (M, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQif", self.d_resid, self.d_sub32, ld["norms"]["post_attention_layernorm.weight"], self.H, self.POST_EPS))

      self.ctx.launch(self.k_rmsnorm, (M, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQif", self.d_resid, ld["norms"]["pre_feedforward_layernorm.weight"], self.d_x16, self.H, self.RMS_EPS))
      self._exl3(ld["projs"]["mlp.gate_proj"], self.d_x16, self.d_mgate, M)
      self._exl3(ld["projs"]["mlp.up_proj"],   self.d_x16, self.d_mup, M)
      n_mlp = M * self.I
      self.ctx.launch(self.k_silu, ((n_mlp + 255) // 256, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQi", self.d_mgate, self.d_mup, self.d_mgate, n_mlp))
      self._exl3(ld["projs"]["mlp.down_proj"], self.d_mgate, self.d_sub32, M)
      self.ctx.launch(self.k_postadd, (M, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQif", self.d_resid, self.d_sub32, ld["norms"]["post_feedforward_layernorm.weight"], self.H, self.POST_EPS))

    if compute_logits:
      last_resid = self.d_resid + (M - 1) * self.H * 4
      self.ctx.launch(self.k_rmsnorm, (1, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQif", last_resid, self.d_final_norm, self.d_x16, self.H, self.RMS_EPS))
      self._exl3(self.lm_head, self.d_x16, self.d_logits, 1)
      self.ctx.launch(self.k_argmax, (1, 1, 1), (512, 1, 1), 0,
                      struct.pack("<QQQiif", self.d_logits, self.d_out_id, self.d_out_val, self.V, self.N_VOCAB_PAD, self.SOFTCAP))

  def get_graph(self, M: int, compute_logits: bool, global_splits: int = 72) -> int:
    key = (M, compute_logits, global_splits)
    if key not in self.graphs:
      self._record_forward(M, compute_logits, global_splits)
      recs, self.ctx.pending = self.ctx.pending, []
      sz = sum(self.ctx._rec_size(r) for r in recs)
      va = self.ctx.malloc(sz)
      self.ctx.write_vram(va, self.ctx._layout(recs, va))
      self.graphs[key] = va
    return self.graphs[key]

  def run_graph(self, token_ids, pos0: int, compute_logits: bool = True, global_splits: int = 72,
                override_seqlen: int = 0):
    M = len(token_ids)
    gva = self.get_graph(M, compute_logits, global_splits)
    tot_seq = override_seqlen if override_seqlen > 0 else (pos0 + M)
    ov_flag = 1 if override_seqlen > 0 else 0
    emb = (self.embed_mm[token_ids].astype(np.uint32) << 16).view(np.float32)
    # Wait for previous graph if any, then update state & emb and poke ONE doorbell!
    self.ctx.synchronize()
    self.ctx.mapped_mv[self.d_io_off:self.d_io_off + 16] = struct.pack("<iiii", pos0, tot_seq, ov_flag, 0)
    self.ctx.ace.h2d(self.d_resid, emb.tobytes())
    self.ctx._submit(self.ctx._pushbuf(gva))

  def prefill(self, ids, global_splits: int = 72):
    n = len(ids)
    # Pre-compile M=16 graph outside timing? Warmup happens once per KV mode
    t0 = time.perf_counter()
    for off in range(0, n, self.MAX_M):
      chunk = ids[off:off + self.MAX_M]
      is_last = (off + len(chunk) == n)
      self.run_graph(chunk, off, compute_logits=is_last, global_splits=global_splits)
    self.ctx.synchronize()
    dt = time.perf_counter() - t0
    nxt = struct.unpack("<i", bytes(self.ctx.mapped_mv[self.d_io_off + 64:self.d_io_off + 68]))[0]
    val = struct.unpack("<f", bytes(self.ctx.mapped_mv[self.d_io_off + 128:self.d_io_off + 132]))[0]
    return nxt, val, dt

  def step(self, tok_id: int, pos: int, global_splits: int = 72, override_seqlen: int = 0):
    self.run_graph([tok_id], pos, compute_logits=True, global_splits=global_splits, override_seqlen=override_seqlen)
    self.ctx.synchronize()
    return struct.unpack("<i", bytes(self.ctx.mapped_mv[self.d_io_off + 64:self.d_io_off + 68]))[0]

  def read_logits(self):
    raw = self.ctx.read_vram(self.d_logits, self.V * 4)
    lg = np.frombuffer(raw, dtype=np.float32).copy()
    if self.SOFTCAP > 0:
      lg = self.SOFTCAP * np.tanh(lg / self.SOFTCAP)
    return lg

  def generate(self, prompt: str, max_new: int = 64, system_prompt: str = None, global_splits: int = 72):
    p = "<|begin_of_text|>"
    if system_prompt: p += f"<|start|>system<|message|>{system_prompt}<|eot|>"
    p += f"<|start|>user<|message|>{prompt}<|eot|><|start|>assistant"
    ids = self.tok.encode(p, add_special_tokens=False).ids
    # Ensure M=1 decode graph compiled before timing decode!
    self.get_graph(1, True, global_splits)
    nxt, val, t_pf = self.prefill(ids, global_splits=global_splits)
    gen = [nxt]
    pos = len(ids)
    t_dec0 = time.perf_counter()
    for _ in range(max_new - 1):
      if nxt in self.EOS_IDS: break
      nxt = self.step(nxt, pos, global_splits=global_splits)
      pos += 1
      gen.append(nxt)
    t_dec = time.perf_counter() - t_dec0
    dec_toks = max(1, len(gen) - 1)
    return {
      "prompt_toks": len(ids), "gen_toks": len(gen), "gen_ids": gen,
      "prefill_s": t_pf, "prefill_tps": len(ids) / t_pf,
      "decode_s": t_dec, "decode_tps": dec_toks / t_dec,
      "text": self.tok.decode(gen, skip_special_tokens=False),
    }

if __name__ == "__main__":
  r = MuseGlimmerRunner()
  r.alloc_kv(4, 4, 200000)
  r.get_graph(16, False, 72); r.get_graph(1, True, 72)
  res = r.generate("What is 17 * 23 + 89? Give ONLY the final number.", max_new=64)
  print(f"\n[Q4 200k-alloc CUDA-GRAPH] prefill={res['prefill_tps']:.1f} tok/s | decode={res['decode_tps']:.2f} tok/s")
  print(res["text"], flush=True)
