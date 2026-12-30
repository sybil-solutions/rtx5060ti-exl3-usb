#!/usr/bin/env python3
"""
bench_inkling2_wave4.py — End-to-end Wave 4 verification & speed-climb benchmark for
Thinking Machines Inkling-2-Mini (EXL3 3.60bpw) + Bundled 3-Layer MTP/DFlare +
1-Bit POPC/INT4 Draft Head + 262,144-Token (256K) Paged H32 KV on RTX 5060 Ti 16GB USB4.

Tests (ALL live, ZERO synthetic shortcuts):
  1. Bit-exact 128/128 lossless match (Base M=1 == MTP Spec Decode) across Code, Math, Prose
  2. Short-context verify_k sweep (K=5, 6, 7, 8) + 1-bit POPC draft head vs exact 5-bit EXL3 head
  3. Warm batched prefill throughput (M=128) at 1K, 4K, 16K
  4. 2,696-token NIAH (outside 1024 SWA) comparing Q4 LMCubic (0.65) vs Q4 Uniform (0.0)
  5. REAL LIVE 262,144-token Needle-in-a-Haystack (needle at ~80K depth = 180K tokens back!)
     + live sustained decode tok/s at pos ~ 262,000!
"""

import json
import os
import sys
import time
from pathlib import Path
import numpy as np

from run_inkling2_v4 import Inkling2V4Runner

OUT_PATH = Path(__file__).resolve().parent / "inkling2_wave4_results.json"


def fmt_prompt(user_text: str, effort: str = "0.2") -> str:
  return (
    f"<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|>"
    f"<|message_user|><|content_text|>{user_text}<|end_message|>"
  )


def main():
  r = Inkling2V4Runner(
    kv_mode="q4",
    max_ctx=262144,
    comp_a=0.65,
    n_recent=0,
    mtp_kv_bits=(3, 2),
    mtp_comp_a=0.0,
    use_fast_draft_head=True,
    prefill_chunk=128,
    verify_k=5,
    glob_splits=27,
  )

  results = {
    "model": "turboderp/Inkling-2-Mini-exl3@91947fcbe5fc5a5486ca85f23979d39808a4d58f",
    "gpu": "RTX 5060 Ti 16GB (GB206 sm_120, 36 SMs) via Chestnut ASM2464 USB4 (Mac mini M4)",
    "max_ctx": 262144,
    "kv_mode": "q4",
    "vram_gib": {
      "target_weights": round(r.weight_bytes / 1073741824, 3),
      "mtp_weights": round(r.mtp_weight_bytes / 1073741824, 3),
      "swa_42_layers": round((r.swa_total_bytes + r.mtp_swa_bytes) / 1073741824, 3),
      "target_262k_kv": round(r.kv_alloc["total_bytes"] / 1073741824, 3),
      "mtp_262k_kv": round(r.mtp_gkv["total_bytes"] / 1073741824, 3),
      "draft_head_1bit_i4": round(r.draft_head_bytes / 1073741824, 3),
    },
  }
  results["vram_gib"]["total_resident"] = round(sum(results["vram_gib"].values()), 3)

  WORKLOADS = {
    "Code": fmt_prompt(
      "Write a complete, production-ready Python implementation of a thread-safe LRU cache with TTL expiration, "
      "O(1) get/put/delete using a doubly linked list and dictionary, plus full type annotations and unit tests.",
      effort="0.1",
    ),
    "Math": fmt_prompt(
      "Prove step-by-step that for every positive integer n, sum_{k=1}^{n} k^3 = (n(n+1)/2)^2 by mathematical induction, "
      "then compute the exact value for n = 25 and verify the closed form.",
      effort="0.2",
    ),
    "Prose": fmt_prompt(
      "Write a detailed essay explaining how deep-sea hydrothermal vents support chemosynthetic ecosystems "
      "independent of sunlight, covering geology, microbial metabolism, and tubeworm symbiosis.",
      effort="0.1",
    ),
  }
  W_IDS = {k: r.tok.encode(v, add_special_tokens=False).ids for k, v in WORKLOADS.items()}

  # Warmup graphs
  print("\n=== 0. WARMING UP GRAPHS ===", flush=True)
  r.get_m1_graph()
  for vk in (5, 6, 7, 8):
    r.get_verify_graph(vk)
    r.get_draft_only_graph(vk)
    r.get_commit_and_draft_graph(vk)
    r.get_commit_only_graph(vk)
  for m in (128, 64, 16, 8):
    r.get_prefill_graph(m, True, True, False)
    r.get_prefill_graph(m, True, False, False)

  # 1. BASE M=1 + 128/128 BIT-EXACT LOSSLESS VERIFICATION (ALL 3 WORKLOADS!)
  print("\n=== 1. BASE M=1 & 128/128 BIT-EXACT LOSSLESS CHECK ===", flush=True)
  base_runs = {}
  lossless = {}
  for name, ids in W_IDS.items():
    b = r.generate_base(ids, max_new=128)
    s = r.generate_spec(ids, max_new=128, verify_k=5)
    n_cmp = min(len(b["gen_ids"]), len(s["gen_ids"]))
    exact = sum(1 for a, c in zip(b["gen_ids"], s["gen_ids"]) if a == c)
    first_diff = next((i for i, (a, c) in enumerate(zip(b["gen_ids"], s["gen_ids"])) if a != c), -1)
    base_runs[name] = {"tps": round(b["decode_tps"], 2), "gen_toks": b["gen_toks"]}
    lossless[name] = f"{exact}/{n_cmp}"
    print(
      f"  {name:5s}: Base M=1 = {b['decode_tps']:.2f} tok/s | Spec K=5 = {s['decode_tps']:.2f} tok/s "
      f"(acc={s['avg_accept']:.2f}, ver={s['ver_ms']:.2f}ms, cmd={s['cmd_ms']:.2f}ms) | "
      f"LOSSLESS={exact}/{n_cmp} (first_diff={first_diff})",
      flush=True,
    )
  results["base_m1"] = base_runs
  results["lossless_match"] = lossless

  # 2. SHORT-CONTEXT VERIFY_K SWEEP (K=5, 6, 7, 8) WITH 1-BIT POPC vs 5-BIT EXL3 HEAD
  print("\n=== 2. SHORT-CONTEXT VERIFY_K SWEEP (K=5, 6, 7, 8) ===", flush=True)
  sweep = {}
  best_k, best_code = 5, 0.0
  for vk in (5, 6, 7, 8):
    sweep[f"K{vk}"] = {}
    for name, ids in W_IDS.items():
      s = r.generate_spec(ids, max_new=256, verify_k=vk)
      sweep[f"K{vk}"][name] = {
        "tps": round(s["decode_tps"], 2),
        "avg_accept": round(s["avg_accept"], 2),
        "ver_ms": round(s["ver_ms"], 2),
        "cmd_ms": round(s["cmd_ms"], 2),
        "gen_toks": s["gen_toks"],
      }
      print(
        f"  K={vk} {name:5s}: {s['decode_tps']:6.2f} tok/s | acc={s['avg_accept']:.2f} | "
        f"ver={s['ver_ms']:.2f}ms | cmd={s['cmd_ms']:.2f}ms | gen={s['gen_toks']}",
        flush=True,
      )
    if sweep[f"K{vk}"]["Code"]["tps"] > best_code:
      best_code = sweep[f"K{vk}"]["Code"]["tps"]
      best_k = vk

  # Also compare exact 5-bit EXL3 draft head at best_k to quantify 1-bit POPC gain!
  r.use_fast_draft_head = False
  s_exl3_dh = r.generate_spec(W_IDS["Code"], max_new=256, verify_k=best_k)
  r.use_fast_draft_head = True
  print(
    f"  [A/B Draft Head @ K={best_k} Code] 1-bit POPC+INT4: {sweep[f'K{best_k}']['Code']['tps']:.2f} tok/s "
    f"(acc={sweep[f'K{best_k}']['Code']['avg_accept']:.2f}, cmd={sweep[f'K{best_k}']['Code']['cmd_ms']:.2f}ms) | "
    f"5-bit EXL3: {s_exl3_dh['decode_tps']:.2f} tok/s (acc={s_exl3_dh['avg_accept']:.2f}, cmd={s_exl3_dh['cmd_ms']:.2f}ms)",
    flush=True,
  )
  results["short_ctx_sweep"] = sweep
  results["optimal_verify_k"] = best_k
  results["draft_head_ab_code"] = {
    "1bit_popc_i4": sweep[f"K{best_k}"]["Code"],
    "exact_5bit_exl3": {
      "tps": round(s_exl3_dh["decode_tps"], 2),
      "avg_accept": round(s_exl3_dh["avg_accept"], 2),
      "ver_ms": round(s_exl3_dh["ver_ms"], 2),
      "cmd_ms": round(s_exl3_dh["cmd_ms"], 2),
    },
  }

  # 3. BATCHED PREFILL THROUGHPUT (M=128) AT 1K, 4K, 16K
  print("\n=== 3. WARM BATCHED PREFILL THROUGHPUT (M=128) ===", flush=True)
  filler_para = (
    "Oceanographic monitoring stations along the North Atlantic ridge collect continuous salinity, "
    "barometric pressure, and acoustic current profiles at 30-minute intervals across seasonal cycles. "
    "Calibration teams verify conductivity cells annually against standard seawater reference ampoules "
    "and archive telemetry packets into quarterly hydrographic bulletins for climate reanalysis models.\n"
  )
  filler_ids = r.tok.encode(filler_para, add_special_tokens=False).ids
  pf_bench = {}
  for target_len in (1024, 4096, 16384):
    reps = (target_len // len(filler_ids)) + 1
    p_ids = (filler_ids * reps)[:target_len]
    _, dt = r.prefill(p_ids, with_mtp=True, reset=True)
    tps = target_len / dt
    pf_bench[f"pf_{target_len}"] = {"tokens": target_len, "sec": round(dt, 3), "tps": round(tps, 1)}
    print(f"  Prefill {target_len:5d} tok (M=128 + MTP L1): {tps:7.1f} tok/s ({dt:.3f}s)", flush=True)
  results["prefill_m128"] = pf_bench

  # 4. 2,696-TOKEN NIAH: Q4 LMCubic (0.65) vs Q4 Uniform (0.0)
  print("\n=== 4. 2.7K NIAH (OUTSIDE 1024 SWA): Q4 LMCubic(0.65) vs Q4 Uniform(0.0) ===", flush=True)
  needle_short = "In the 2026 Reykjavik marine survey, sensor buoy B-19 recorded a peak depth temperature of 4.738 degrees Celsius.\n"
  niah2k = fmt_prompt(
    "Here is a marine research archive. Read it carefully and answer the factual question at the end.\n\n"
    + filler_para * 4 + needle_short + filler_para * 36
    + "\nQuestion: According to the 2026 Reykjavik marine survey above, what peak depth temperature did sensor buoy B-19 record? Answer concisely.",
    effort="0.1",
  )
  niah2k_ids = r.tok.encode(niah2k, add_special_tokens=False).ids
  niah_modes = {}
  for label, ca in [("Q4_LMCubic_0.65", 0.65), ("Q4_Uniform_0.0", 0.0)]:
    r.configure_kv("q4", 262144, comp_a=ca, n_recent=0, mtp_kv_bits=(3, 2), mtp_comp_a=0.0)
    s = r.generate_spec(niah2k_ids, max_new=128, verify_k=best_k)
    passed = ("4.738" in s["text"])
    niah_modes[label] = {
      "pass": passed, "prompt_toks": len(niah2k_ids),
      "prefill_tps": round(s["prefill_tps"], 1), "decode_tps": round(s["decode_tps"], 2),
      "avg_accept": round(s["avg_accept"], 2), "snippet": s["text"][:220],
    }
    print(f"  {label:16s} ({len(niah2k_ids)} tok): PASS={passed} | pf={s['prefill_tps']:.1f} | dec={s['decode_tps']:.2f} tok/s (acc={s['avg_accept']:.2f})", flush=True)
  results["niah_2k_ab"] = niah_modes

  # Choose Uniform Q4 if it passes 2K NIAH cleanly (0.63ms faster @ 262K!), else keep LMCubic 0.65
  chosen_ca = 0.0 if niah_modes["Q4_Uniform_0.0"]["pass"] else 0.65
  r.configure_kv("q4", 262144, comp_a=chosen_ca, n_recent=0, mtp_kv_bits=(3, 2), mtp_comp_a=0.0)
  results["chosen_comp_a"] = chosen_ca

  # 5. REAL LIVE 262,144-TOKEN NEEDLE-IN-A-HAYSTACK + LIVE SUSTAINED DECODE AT POS ~262,000!
  print(f"\n=== 5. REAL LIVE 262,144-TOKEN NEEDLE-IN-A-HAYSTACK (comp_a={chosen_ca}, K={best_k}) ===", flush=True)
  hdr_ids = r.tok.encode(
    "<|message_system|><|content_text|>Thinking effort level: 0.1<|end_message|>"
    "<|message_user|><|content_text|>Below is a long hydrographic telemetry archive. Read it carefully and answer the question at the very end.\n\n",
    add_special_tokens=False,
  ).ids
  needle_262k = "\n[ARCHIVE RECORD #99412] During the 2026 Faroe Trench deep-towed mission, autonomous glider G-77 measured an exact hydrothermal vent salinity of 38.614 PSU at station Vega-9.\n\n"
  needle_ids = r.tok.encode(needle_262k, add_special_tokens=False).ids
  tail_ids = r.tok.encode(
    "\n\nQuestion: According to ARCHIVE RECORD #99412 in the archive above, what exact hydrothermal vent salinity (in PSU) did autonomous glider G-77 measure at station Vega-9? "
    "State the exact number and then write a concise 120-word technical summary of the monitoring protocol.<|end_message|>",
    add_special_tokens=False,
  ).ids

  # Target ~261,600 prompt tokens (leaving ~544 tokens inside 262,144 for generation -> full 262K ctx!)
  target_pf = 261600
  body_budget = target_pf - len(hdr_ids) - len(needle_ids) - len(tail_ids)
  pre_len = int(body_budget * 0.30)  # needle placed at ~78K tokens in (~183K tokens back — 180x outside SWA!)
  post_len = body_budget - pre_len

  pre_ids = (filler_ids * (pre_len // len(filler_ids) + 1))[:pre_len]
  post_ids = (filler_ids * (post_len // len(filler_ids) + 1))[:post_len]
  full_262k_ids = hdr_ids + pre_ids + needle_ids + post_ids + tail_ids
  needle_pos = len(hdr_ids) + len(pre_ids)
  print(
    f"  Live 262K NIAH prompt = {len(full_262k_ids):,} tokens | needle @ pos {needle_pos:,} "
    f"({len(full_262k_ids) - needle_pos:,} tokens back from query!)",
    flush=True,
  )

  # Prefill ALL 261,600 tokens LIVE!
  t_pf0 = time.perf_counter()
  anchor_262k, dt_pf_262k = r.prefill(full_262k_ids, with_mtp=True, reset=True)
  pf_262k_tps = len(full_262k_ids) / dt_pf_262k
  print(f"  LIVE 262K Prefill complete: {len(full_262k_ids):,} tok in {dt_pf_262k:.1f}s = {pf_262k_tps:.1f} tok/s!", flush=True)

  # Live decode at pos = 261,600 -> 261,856!
  s_262k = r.generate_spec(
    full_262k_ids,
    max_new=200,
    verify_k=best_k,
    already_prefilled_anchor=anchor_262k,
    prefill_dt=dt_pf_262k,
  )
  niah_262k_pass = ("38.614" in s_262k["text"])
  print(
    f"  LIVE 262K NIAH PASS={niah_262k_pass} | decode={s_262k['decode_tps']:.2f} tok/s "
    f"(acc={s_262k['avg_accept']:.2f}, ver={s_262k['ver_ms']:.2f}ms, cmd={s_262k['cmd_ms']:.2f}ms, gen={s_262k['gen_toks']})",
    flush=True,
  )
  print(f"  262K NIAH Output:\n{s_262k['text'][:500]}", flush=True)

  # Also measure pure M=1 decode at pos = 261,800 (exact 16-step live average right at 262K!)
  t_m1_0 = time.perf_counter()
  tok_m1 = anchor_262k
  for _ in range(16):
    tok_m1 = r.step_m1(tok_m1)
  m1_262k_tps = 16.0 / (time.perf_counter() - t_m1_0)
  print(f"  LIVE 262K Base M=1 decode @ pos={r.pos:,}: {m1_262k_tps:.2f} tok/s", flush=True)

  results["live_262k_niah"] = {
    "prompt_tokens": len(full_262k_ids),
    "needle_pos": needle_pos,
    "needle_distance": len(full_262k_ids) - needle_pos,
    "pass": niah_262k_pass,
    "prefill_sec": round(dt_pf_262k, 2),
    "prefill_tps": round(pf_262k_tps, 1),
    "spec_decode_tps": round(s_262k["decode_tps"], 2),
    "avg_accept": round(s_262k["avg_accept"], 2),
    "ver_ms": round(s_262k["ver_ms"], 2),
    "cmd_ms": round(s_262k["cmd_ms"], 2),
    "base_m1_tps": round(m1_262k_tps, 2),
    "gen_toks": s_262k["gen_toks"],
    "output_snippet": s_262k["text"][:400],
  }

  OUT_PATH.write_text(json.dumps(results, indent=2) + "\n")
  print(f"\nSaved complete Wave 4 results to {OUT_PATH}", flush=True)


if __name__ == "__main__":
  main()
