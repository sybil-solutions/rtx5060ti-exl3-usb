#!/usr/bin/env python3
"""OpenAI-compatible bare-metal Blackwell server for RTX 5060 Ti 16GB over Chestnut ASM2464 USB4 (macOS).

Supports:
  - muse-glimmer  : meta-models/Muse-Glimmer-1.5-30B (EXL3 3.0bpw) + DFlash-2 (EXL3 2.8bpw), up to 1M ctx
                    V3 Max path: SplitK-256 + GEMV-FP32 (N<=1024), zero-spill paged_attn_tc_h32_warp8_ind,
                    df2_linear_tc_f16, df2_attn_noncausal_tc_split_ind_f16, df2_fill_mask_rows_f32, 1x DMA pack.
                    Full Muse-Glimmer chat template, reasoning_effort, <atem:function_calls> tool parsing,
                    round-by-round SSE streaming, and Prometheus /metrics for Local AI app integration.
  - inkling-2-mini: thinkingmachines/Inkling-2-Mini (EXL3 3.60bpw) + bundled 3-layer MTP/DFlare + MarkovHead, 262K (256k) ctx
                    Wave 4.1 path: 100% resident target + MTP + 262K Q4 LMCubic KV + 1-bit POPC/INT4 draft head (14.11 GiB),
                    TN=384 Dual-GU+Down Grouped MoE (360 GB/s), M=64/128 dense EXL3 prefill (1,367 tok/s),
                    quarter-warp softmax + paired-V sh_vp 262K FlashDecoding (300 GB/s), Apple M4 NEON mul1 embeddings,
                    self-calibrating confidence-adaptive verify_K in {2..6} (capped <=5 for pos>=16K), exact official
                    chat_template.jinja + <|content_thinking|> / <|content_invoke_tool_json|> + 2-slot GPU prefix cache.
  - qwen4-35b-a3b : Qwen4-35B-A3B (EXL3 3.17bpw) + RadixArk DFlash-2 (W8A8, BLK=8) + Apple M4 NEON Engram, 200K Sparse QSA.
  - cascade-3     : nvidia/Nemotron-Labs-Cascade-3-30B-A3B (EXL3 SC-3.0bpw-H5) + Causal DFlash-2 (EXL3 8.0bpw, BLK=8),
                    1,048,576 (1M) native ctx Q4 Paged Hadamard-32 NoPE KV, 100%-resident GPU BF16 embeddings + 5,888 MoE
                    experts + 23 Mamba-2 layers, 1-roundtrip fused verify+commit+draft CUDA graphs, 2-slot 32-tok prefix cache.

All 13 custom Blackwell sm_120 cubins ship precompiled in ./cubins/ alongside CUDA sources in ./kernels/.
"""

import argparse
import builtins
import datetime as dt
import json
import math
import os
import queue
import re
import select
import signal
import socket
import struct
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CUBINS = ROOT / "cubins"
os.environ.setdefault("DEV", "USB+NV")
# Keep tgcu ctrl (32 MiB) + code (24 MiB) + mapped (4 MiB) inside the post-FLR 256 MiB BAR1 window
# (< 0x810000000 on Blackwell USB4 where FLR resets Resizable BAR1 back to 256 MiB).
os.environ.setdefault("TGCU_CODE_MIB", "24")
os.environ.setdefault("TGCU_MAPPED_MIB", "4")
os.environ.setdefault("TGCU_POKE1", "15")
os.environ.setdefault("TGCU_TS_G", "64")
os.environ.setdefault("TGCU_TS_C", "64")
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

START_TIME = time.time()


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


# ---------------------------------------------------------------------------
# Muse-Glimmer-1.5-30B official chat template & channel/tool parser
# ---------------------------------------------------------------------------
REASONING_EFFORT_MAP = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}


def _muse_esc(val) -> str:
  return str(val).replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")


def _muse_esc_header(val) -> str:
  return _muse_esc(val).replace("\r", " ").replace("\n", " ")


def _muse_esc_attr(val) -> str:
  return (
    _muse_esc_header(val)
    .replace("&", "&amp;")
    .replace('"', "&quot;")
    .replace("'", "&#39;")
    .replace("<", "&lt;")
    .replace(">", "&gt;")
  )


def _muse_render_content(content) -> str:
  if content is None:
    return ""
  if isinstance(content, str):
    return _muse_esc(content)
  out = []
  for part in content:
    if not isinstance(part, dict):
      continue
    pt = part.get("type", "")
    if pt in ("text", "input_text", "output_text"):
      out.append(_muse_esc(part.get("text", "")))
  return "".join(out)


def _muse_render_tool_defs(tools) -> str:
  lines = [
    "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
    'You can invoke a function by writing a "<atem:function_calls>" block like the following:\n'
    '<atem:function_calls>\n<atem:invoke name="$FUNCTION_NAME">\n'
    '<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>\n...\n'
    "</atem:invoke>\n</atem:function_calls>\n\n"
    "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
    "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
    "Here are the functions available in JSONSchema format:\n"
    "// Tool metadata\n"
    '{"name": "", "description": ""}\n'
    "// Function schemas"
  ]
  for tool in tools:
    fn = tool.get("function", tool) if isinstance(tool, dict) else {}
    name = fn.get("name", "")
    desc = fn.get("description") or ""
    p = fn.get("parameters") or {}
    if isinstance(p, dict) and not p:
      p_str = '{"type": "object", "properties": {}, "additionalProperties": false}'
    elif isinstance(p, dict) and "additionalProperties" not in p:
      p_str = json.dumps({**p, "additionalProperties": False})
    else:
      p_str = json.dumps(p)
    lines.append(
      f'\n{{"name": {_muse_esc(json.dumps(name))}, "description": {_muse_esc(json.dumps(desc))}, "parameters": {_muse_esc(p_str)}}}'
    )
  lines.append(
    "\n\nTool Use Constraints:\n"
    "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message."
  )
  return "".join(lines)


def _muse_render_recipients(tools) -> str:
  recips = ['"self"', '"commentary"']
  out = [
    "Use the appropriate recipient for each message:\n",
    '- "self": private reasoning and tool planning.',
    '- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.',
  ]
  if tools:
    first = None
    for t in tools:
      fn = t.get("function", t) if isinstance(t, dict) else {}
      if fn.get("name"):
        first = fn["name"]
        break
    if first:
      recips.append(f'"[func_name] (e.g., {_muse_esc_header(first)})"')
    out.append('- "tool" or "[tool name]": the name of the tool to call.')
  recips.append('"user"')
  out.append('- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user\'s reply; do not use for pre-tool updates or partial responses.')
  out.append(f"\n# Valid recipients: {', '.join(recips)}.")
  return "\n".join(out)


def _muse_render_atem(tc: dict) -> str:
  fn = tc.get("function", {})
  name = fn.get("name", "")
  args = fn.get("arguments", {})
  if isinstance(args, str):
    try:
      args = json.loads(args)
    except Exception:
      args = {}
  if not isinstance(args, dict):
    args = {}
  parts = [f'<atem:function_calls>\n<atem:invoke name="{_muse_esc_attr(name)}">\n']
  for k, v in args.items():
    if isinstance(v, bool):
      vs = "true" if v else "false"
    elif v is None:
      vs = "null"
    elif isinstance(v, (dict, list)):
      vs = _muse_esc(json.dumps(v))
    else:
      vs = _muse_esc(v)
    parts.append(f'<atem:parameter name="{_muse_esc_attr(k)}">{vs}</atem:parameter>\n')
  parts.append("</atem:invoke>\n</atem:function_calls>")
  return "".join(parts)


def format_muse_prompt(messages: list, tools=None, reasoning_effort: str = "low") -> str:
  eff = (reasoning_effort or "low").lower()
  if eff not in REASONING_EFFORT_MAP:
    eff = "low"
  instructions = None
  rest = messages
  if messages and messages[0].get("role") in ("system", "developer"):
    instructions = _muse_render_content(messages[0].get("content"))
    for a, b in [("Reasoning effort", "Reasoning strength"), ("Reasoning Effort", "Reasoning Strength"),
                 ("reasoning effort", "reasoning strength"), ("REASONING EFFORT", "REASONING STRENGTH")]:
      instructions = instructions.replace(a, b)
    rest = messages[1:]

  sys_parts = [
    "You are an open source large language model trained by Meta Superintelligence Labs",
    "Knowledge cutoff: 2026-02-28.",
    f"Current date: {dt.date.today().isoformat()}.",
  ]
  if instructions:
    sys_parts.append(instructions)
  if tools:
    sys_parts.append(_muse_render_tool_defs(tools).strip())
  if "reasoning strength:" not in (instructions or "").lower():
    sys_parts.append(f"Reasoning strength: {REASONING_EFFORT_MAP[eff]}.")
  sys_parts.append(_muse_render_recipients(tools).strip())

  out = ["<|begin_of_text|><|start|>system<|message|>", "\n\n".join(sys_parts), "<|eot|>"]
  for idx, m in enumerate(rest):
    role = m.get("role", "user")
    end_tok = "<|eom|>" if (idx + 1 < len(rest) and rest[idx + 1].get("role") == role) else "<|eot|>"
    if role in ("system", "developer"):
      out.append(f"<|start|>{role}<|message|>{_muse_render_content(m.get('content'))}<|eot|>")
    elif role == "user":
      out.append(f"<|start|>user<|message|>{_muse_render_content(m.get('content'))}<|eot|>")
    elif role == "tool":
      tname = m.get("name")
      if not tname and m.get("tool_call_id"):
        tcid = m["tool_call_id"]
        for prev in messages:
          for tc in prev.get("tool_calls") or []:
            if tc.get("id") == tcid:
              tname = tc.get("function", {}).get("name")
      tname = tname or m.get("tool_call_id") or "tool"
      out.append(
        f'<|start|>tool {_muse_esc_header(tname)}<|message|><tool_output name="{_muse_esc_attr(tname)}">\n'
        f"{_muse_render_content(m.get('content'))}\n</tool_output><|eot|>"
      )
    elif role == "assistant":
      reasoning = m.get("reasoning_content") or m.get("reasoning")
      if reasoning:
        out.append(f"<|start|>assistant to=self<|message|>{_muse_esc(reasoning)}<|eom|>")
      body = _muse_render_content(m.get("content"))
      tcs = m.get("tool_calls") or []
      if tcs:
        if body:
          out.append(f"<|start|>assistant to=commentary<|message|>{body}<|eom|>")
        for ti, tc in enumerate(tcs):
          fname = tc.get("function", {}).get("name", "tool")
          out.append(f"<|start|>assistant to={_muse_esc_header(fname)}<|message|>{_muse_render_atem(tc)}{end_tok if ti == len(tcs) - 1 else '<|eom|>'}")
      elif body or not reasoning:
        out.append(f"<|start|>assistant to=user<|message|>{body}<|eot|>")
  out.append("<|start|>assistant")
  return "".join(out)


_ATEM_INVOKE_RE = re.compile(r'<atem:invoke\s+name="([^"]+)">(.*?)</atem:invoke>', re.S)
_ATEM_PARAM_RE = re.compile(r'<atem:parameter\s+name="([^"]+)">(.*?)</atem:parameter>', re.S)


def _parse_atem_calls(body: str):
  calls = []
  for m in _ATEM_INVOKE_RE.finditer(body):
    fname = m.group(1)
    args = {}
    for pm in _ATEM_PARAM_RE.finditer(m.group(2)):
      k, raw_v = pm.group(1), pm.group(2)
      v = raw_v
      if raw_v in ("true", "false", "null") or (raw_v and raw_v[0] in "{["):
        try:
          v = json.loads(raw_v)
        except Exception:
          v = raw_v
      args[k] = v
    calls.append({
      "id": f"call_{uuid.uuid4().hex[:12]}",
      "type": "function",
      "function": {"name": fname, "arguments": json.dumps(args)},
    })
  return calls


def parse_muse_output(raw: str):
  """Parse Muse-Glimmer channel blocks into (content, reasoning_content, tool_calls)."""
  cleaned = raw.replace("<|eot|>", "").replace("<|end_of_text|>", "")
  if "<|message|>" not in cleaned:
    return cleaned.strip(), None, []
  segs = cleaned.split("<|eom|>")
  reasoning_parts, content_parts, tool_calls = [], [], []
  for seg in segs:
    s = seg.strip()
    if not s:
      continue
    if "<|message|>" in s:
      hdr, body = s.split("<|message|>", 1)
      m_to = re.search(r"to=([^\s<]+)", hdr)
      recip = m_to.group(1) if m_to else "user"
    else:
      recip, body = "user", s
    if recip == "self":
      if body:
        reasoning_parts.append(body)
    elif recip in ("user", "commentary"):
      if body:
        content_parts.append(body)
    else:
      calls = _parse_atem_calls(body)
      if calls:
        tool_calls.extend(calls)
      elif body:
        content_parts.append(body)
  content = "\n".join(content_parts) if content_parts else ("" if not tool_calls else None)
  reasoning = "\n".join(reasoning_parts) if reasoning_parts else None
  return content, reasoning, tool_calls


# ---------------------------------------------------------------------------
# Qwen4-35B-A3B official chat template, <think> reasoning & <tool_call> parser
# ---------------------------------------------------------------------------
_QW4_TC_RE = re.compile(r"<tool_call>\s*<function=([^>\n]+)>\s*(.*?)\s*</function>\s*</tool_call>", re.S)
_QW4_PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)


def _qw4_render_content(content) -> str:
  if content is None:
    return ""
  if isinstance(content, str):
    return content
  if isinstance(content, list):
    out = []
    for part in content:
      if isinstance(part, str):
        out.append(part)
      elif isinstance(part, dict) and part.get("type") in ("text", "input_text", "output_text"):
        out.append(part.get("text") or "")
    return "".join(out)
  return json.dumps(content)


def _qw4_render_tools(tools) -> str:
  lines = [
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
  ]
  for tool in tools:
    if isinstance(tool, dict) and tool.get("type") == "function" and "function" in tool:
      spec = tool
    elif isinstance(tool, dict) and "function" in tool:
      spec = {"type": "function", "function": tool["function"]}
    else:
      spec = {"type": "function", "function": tool}
    lines.append(json.dumps(spec) + "\n")
  lines.append(
    "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
    "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>"
  )
  return "".join(lines)


def _qw4_render_tool_calls(tool_calls) -> str:
  parts = []
  for tc in tool_calls:
    fn = tc.get("function", tc) if isinstance(tc, dict) else {}
    name = fn.get("name", "")
    args = fn.get("arguments")
    if isinstance(args, str):
      try:
        args = json.loads(args)
      except Exception:
        args = {}
    parts.append(f"<tool_call>\n<function={name}>\n")
    if isinstance(args, dict):
      for k, v in args.items():
        vs = v if isinstance(v, str) else json.dumps(v)
        parts.append(f"<parameter={k}>\n{vs}\n</parameter>\n")
    parts.append("</function>\n</tool_call>")
  return "".join(parts)


def format_qwen4_prompt(messages: list, tools=None, reasoning_effort=None, enable_thinking=None) -> tuple[str, bool]:
  """Format OpenAI messages into the exact Qwen4 chat template. Returns (prompt_str, started_in_think)."""
  eff = (reasoning_effort or "").lower() if isinstance(reasoning_effort, str) else None
  if eff == "medium":
    eff = "high"
  elif eff == "none":
    eff = "off"
  if enable_thinking is False:
    eff = "off"
  elif eff not in ("xhigh", "high", "low", "off"):
    eff = "high"

  sys_hdr = f"<|im_start|>system\nReasoning effort is set to {eff}."
  if tools:
    sys_hdr += "\n\n" + _qw4_render_tools(tools)
  sys_hdr += "<|im_end|>\n"
  out = [sys_hdr]

  for m in messages:
    role = m.get("role", "user")
    if role == "developer":
      role = "system"
    if role in ("system", "user"):
      out.append(f"<|im_start|>{role}\n{_qw4_render_content(m.get('content'))}<|im_end|>\n")
    elif role == "tool":
      out.append(f"<|im_start|>tool\n{_qw4_render_content(m.get('content'))}\n<|im_end|>\n")
    elif role == "assistant":
      reasoning = (m.get("reasoning_content") or m.get("reasoning") or "").strip()
      body = _qw4_render_content(m.get("content")).strip()
      tcs = _qw4_render_tool_calls(m.get("tool_calls") or []) if m.get("tool_calls") else ""
      if eff == "off" and not reasoning:
        out.append(f"<|im_start|>assistant\n<think></think>{body}{tcs}<|im_end|>\n")
      else:
        out.append(f"<|im_start|>assistant\n<think>{reasoning}</think>{body}{tcs}<|im_end|>\n")

  if eff == "off":
    out.append("<|im_start|>assistant\n<think></think>")
    return "".join(out), False
  out.append("<|im_start|>assistant\n<think>")
  return "".join(out), True


_QW4_INT_RE = re.compile(r"^-?(?:0|[1-9][0-9]*)$")
_QW4_FLOAT_RE = re.compile(r"^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+(?:[eE][+-]?[0-9]+)?|[eE][+-]?[0-9]+)$")


_QW4_VALUE_TYPES = {str: "string", bool: "boolean", int: "integer", float: "number",
                    dict: "object", list: "array", type(None): "null"}
_QW4_ALL_TYPES = frozenset(_QW4_VALUE_TYPES.values())
_Qw4ParamSpec = tuple[str | frozenset[str] | None, bool]


def _qw4_json_eq(a, b) -> bool:
  stack = [(a, b)]
  while stack:
    x, y = stack.pop()
    if isinstance(x, bool) or isinstance(y, bool):
      if type(x) is not type(y) or x != y:
        return False
    elif isinstance(x, (int, float)) and isinstance(y, (int, float)):
      if x != y:
        return False
    elif isinstance(x, list) and isinstance(y, list):
      if len(x) != len(y):
        return False
      stack.extend(zip(x, y))
    elif isinstance(x, dict) and isinstance(y, dict):
      if x.keys() != y.keys():
        return False
      stack.extend((x[k], y[k]) for k in x)
    elif type(x) is not type(y) or x != y:
      return False
  return True


def _qw4_resolve_ref(ref, root):
  if not isinstance(ref, str) or not ref.startswith(("#/$defs/", "#/definitions/")):
    return None
  target = root
  for part in ref[2:].split("/"):
    if not isinstance(target, dict) or part.replace("~1", "/").replace("~0", "~") not in target:
      return None
    target = target[part.replace("~1", "/").replace("~0", "~")]
  return target


def _qw4_value_matches(val, schema, root, memo=None, active=None, depth=0) -> bool | None:
  """Check candidate coerced value against JSON Schema type/const/enum/combinators."""
  if depth > 64:
    return None
  if isinstance(schema, bool):
    return schema
  if not isinstance(schema, dict):
    return None
  if memo is None:
    memo = {}
  if active is None:
    active = set()
  sid = id(schema)
  if sid in active:
    return None
  key = (sid, depth)
  if key in memo:
    return memo[key]

  vt = _QW4_VALUE_TYPES.get(type(val))
  if vt is None:
    return False
  val_types = {"integer", "number"} if (vt == "integer" or (vt == "number" and val.is_integer())) else {vt}

  raw = schema.get("type")
  if isinstance(raw, str):
    if raw not in val_types:
      memo[key] = False
      return False
  elif isinstance(raw, list):
    declared = {t for t in raw if isinstance(t, str)}
    if not (val_types & declared):
      memo[key] = False
      return False
  if "const" in schema and not _qw4_json_eq(val, schema["const"]):
    memo[key] = False
    return False
  if isinstance(schema.get("enum"), list) and not any(_qw4_json_eq(val, e) for e in schema["enum"]):
    memo[key] = False
    return False

  active.add(sid)
  try:
    if "$ref" in schema:
      target = _qw4_resolve_ref(schema["$ref"], root)
      if target is None:
        return None
      matched = _qw4_value_matches(val, target, root, memo, active, depth + 1)
      if not matched:
        if matched is False:
          memo[key] = False
        return matched

    for keyword in ("allOf", "anyOf", "oneOf"):
      branches = schema.get(keyword)
      if not isinstance(branches, list):
        continue
      results = []
      for branch in branches:
        res = _qw4_value_matches(val, branch, root, memo, active, depth + 1)
        if res is None:
          return None
        results.append(res)
      if keyword == "allOf" and not all(results):
        memo[key] = False
        return False
      if keyword == "anyOf" and not any(results):
        memo[key] = False
        return False
      if keyword == "oneOf" and sum(results) != 1:
        memo[key] = False
        return False
  finally:
    active.discard(sid)

  if not any(k in schema for k in ("type", "const", "enum", "$ref", "allOf", "anyOf", "oneOf")):
    if "properties" in schema and vt != "object":
      memo[key] = False
      return False
    if "items" in schema and vt != "array":
      memo[key] = False
      return False
  memo[key] = True
  return True


def _qw4_schema_types(schema, root, memo, active=None, depth=0):
  """Infer disjoint conversion targets. None signals incomplete resolution."""
  if depth > 64:
    return None
  if isinstance(schema, bool):
    return _QW4_ALL_TYPES if schema else frozenset()
  if not isinstance(schema, dict):
    return None
  if active is None:
    active = set()
  sid = id(schema)
  if sid in active:
    return None
  key = (sid, depth)
  if key in memo:
    return memo[key]

  # Expand declared numbers once. After composition "number" alone means
  # non-integral numbers, since oneOf can exclude just the integer subset.
  constraints = []
  raw = schema.get("type")
  if isinstance(raw, str):
    constraints.append({raw})
  elif isinstance(raw, list):
    constraints.append({t for t in raw if isinstance(t, str)})
  if "const" in schema:
    constraints.append({_QW4_VALUE_TYPES.get(type(schema["const"]))})
  if isinstance(schema.get("enum"), list):
    constraints.append({_QW4_VALUE_TYPES.get(type(v)) for v in schema["enum"]})
  for types in constraints:
    if "number" in types:
      types.add("integer")

  active.add(sid)
  try:
    if "$ref" in schema:
      target = _qw4_resolve_ref(schema["$ref"], root)
      if target is None:
        return None
      resolved = _qw4_schema_types(target, root, memo, active, depth + 1)
      if resolved is None:
        return None
      constraints.append(resolved)

    for keyword in ("anyOf", "oneOf", "allOf"):
      branches = schema.get(keyword)
      if not isinstance(branches, list):
        continue
      choices = []
      unrestricted = []
      for branch in branches:
        types = _qw4_schema_types(branch, root, memo, active, depth + 1)
        if types is None:
          return None
        choices.append(types)
        is_narrowed = isinstance(branch, dict) and (
          "const" in branch or "enum" in branch or "$ref" in branch or "allOf" in branch or "anyOf" in branch or "oneOf" in branch
        )
        unrestricted.append(frozenset() if is_narrowed else types)
      if keyword == "allOf":
        constraints.extend(choices)
      elif keyword == "oneOf":
        # Only statically drop a type when >=2 branches accept that entire type unrestrictedly.
        # Value-narrowed branches (const/enum/composed) are checked per candidate value.
        constraints.append({t for t in _QW4_ALL_TYPES if any(t in c for c in choices) and sum(t in u for u in unrestricted) < 2})
      else:
        constraints.append(set().union(*choices))
  finally:
    active.discard(sid)

  if not constraints:
    if "properties" in schema:
      constraints.append({"object"})
    elif "items" in schema:
      constraints.append({"array"})
  allowed = _QW4_ALL_TYPES.intersection(*constraints)
  memo[key] = allowed
  return allowed


def _qw4_tool_param_types(tools) -> dict[str, dict[str, _Qw4ParamSpec]]:
  """Keep the (type, nullable) format, using sets for disjoint conversion targets."""
  out = {}
  for tool in tools or ():
    if not isinstance(tool, dict):
      continue
    fn = tool.get("function", tool)
    if not isinstance(fn, dict) or not fn.get("name"):
      continue
    root = fn.get("parameters")
    if not isinstance(root, dict) or not isinstance(root.get("properties"), dict):
      continue
    pmap = {}
    for name, schema in root["properties"].items():
      types = _qw4_schema_types(schema, root, {}) or frozenset()
      if types == _QW4_ALL_TYPES:
        continue
      non_null = types - {"null"}
      if non_null == {"number", "integer"}:
        spec = "number"
      elif len(non_null) == 1 and "number" not in non_null:
        spec = next(iter(non_null))
      elif types == {"null"}:
        spec = None
      else:
        spec = non_null
      pmap[name] = (spec, "null" in types)
    out[fn["name"]] = pmap
  return out


def _qw4_tool_param_schemas(tools) -> dict[str, tuple[dict, dict]]:
  out = {}
  for tool in tools or ():
    if not isinstance(tool, dict):
      continue
    fn = tool.get("function", tool)
    if not isinstance(fn, dict) or not fn.get("name"):
      continue
    root = fn.get("parameters")
    if not isinstance(root, dict) or not isinstance(root.get("properties"), dict):
      continue
    out[fn["name"]] = (root, root["properties"])
  return out


def _qw4_coerce_param(raw_v: str, schema_spec: str | _Qw4ParamSpec | None = None,
                      raw_schema=None, schema_root=None):
  """Convert only allowed JSON types, leaving unmatched XML text intact."""
  if schema_spec is None:
    allowed = _QW4_ALL_TYPES
    nullable = True
  else:
    spec, nullable = schema_spec if isinstance(schema_spec, tuple) else (schema_spec, False)
    if isinstance(spec, frozenset):
      allowed = spec
    else:
      allowed = {"number", "integer"} if spec == "number" else {spec}
  s = raw_v.strip()
  sl = s.lower()
  candidate = raw_v
  matched_candidate = False
  if nullable and sl == "null":
    candidate, matched_candidate = None, True
  elif "boolean" in allowed and sl in ("true", "false"):
    candidate, matched_candidate = (sl == "true"), True
  else:
    try:
      if "integer" in allowed and _QW4_INT_RE.match(s):
        candidate, matched_candidate = int(s), True
      elif "number" in allowed and _QW4_FLOAT_RE.match(s):
        fv = float(s)
        if math.isfinite(fv) and ("integer" in allowed or not fv.is_integer()):
          candidate, matched_candidate = fv, True
      elif (s.startswith("{") and "object" in allowed) or (s.startswith("[") and "array" in allowed):
        candidate, matched_candidate = json.loads(s), True
    except (ValueError, OverflowError, RecursionError):
      pass
  if matched_candidate and raw_schema is not None:
    try:
      if _qw4_value_matches(candidate, raw_schema, schema_root) is not True:
        return raw_v
    except RecursionError:
      return raw_v
  return candidate


def _qw4_parse_tool_calls(text: str, tools=None) -> tuple[str, list]:
  calls = []
  schema_map = _qw4_tool_param_types(tools)
  raw_schemas = _qw4_tool_param_schemas(tools)
  def _sub(m):
    fname = m.group(1).strip()
    ptypes = schema_map.get(fname, {})
    sroot, sprops = raw_schemas.get(fname, (None, {}))
    args = {}
    for pm in _QW4_PARAM_RE.finditer(m.group(2)):
      k, raw_v = pm.group(1).strip(), pm.group(2)
      args[k] = _qw4_coerce_param(raw_v, ptypes.get(k), sprops.get(k), sroot)
    calls.append({
      "id": f"call_{uuid.uuid4().hex[:12]}",
      "type": "function",
      "function": {"name": fname, "arguments": json.dumps(args)},
    })
    return ""
  clean = _QW4_TC_RE.sub(_sub, text).strip()
  return clean, calls


def parse_qwen4_output(raw: str, started_in_think: bool = True, tools=None):
  """Split Qwen4 raw output into (content, reasoning_content, tool_calls)."""
  s = raw.replace("<|im_end|>", "").replace("<|endoftext|>", "")
  reasoning = None
  body = s
  if started_in_think:
    if "</think>" in s:
      r_part, body = s.split("</think>", 1)
      reasoning = r_part.strip() or None
    else:
      return "", (s.strip() or None), []
  elif "<think>" in s and "</think>" in s:
    pre, rest = s.split("<think>", 1)
    r_part, post = rest.split("</think>", 1)
    reasoning = r_part.strip() or None
    body = (pre + post)
  clean_body, tool_calls = _qw4_parse_tool_calls(body, tools=tools)
  content = clean_body if (clean_body or not tool_calls) else None
  return content, reasoning, tool_calls


# ---------------------------------------------------------------------------
# Nemotron-Labs-Cascade-3-30B-A3B official chat_template.jinja formatter & parser
# ---------------------------------------------------------------------------
def _cas_render_extra_keys(d: dict, handled: set) -> str:
  if not isinstance(d, dict):
    return ""
  parts = []
  for k, v in d.items():
    if k in handled:
      continue
    if isinstance(v, (dict, list)):
      parts.append(f"\n<{k}>{json.dumps(v)}</{k}>")
    else:
      parts.append(f"\n<{k}>{v}</{k}>")
  return "".join(parts)


def _cas_render_tools(tools) -> str:
  lines = ["# Tools\n\nYou have access to the following functions:\n\n<tools>"]
  for t in tools:
    fn = t.get("function", t) if isinstance(t, dict) else {}
    lines.append(f"\n<function>\n<name>{fn.get('name', '')}</name>")
    if fn.get("description") is not None:
      lines.append(f"\n<description>{str(fn['description']).strip()}</description>")
    lines.append("\n<parameters>")
    params = fn.get("parameters")
    if isinstance(params, dict) and isinstance(params.get("properties"), dict):
      for pname, pfields in params["properties"].items():
        if not isinstance(pfields, dict):
          pfields = {}
        lines.append(f"\n<parameter>\n<name>{pname}</name>")
        if "type" in pfields:
          lines.append(f"\n<type>{pfields['type']}</type>")
        if "description" in pfields:
          lines.append(f"\n<description>{str(pfields['description']).strip()}</description>")
        if "enum" in pfields:
          lines.append(f"\n<enum>{json.dumps(pfields['enum'])}</enum>")
        lines.append(_cas_render_extra_keys(pfields, {"name", "type", "description", "enum"}))
        lines.append("\n</parameter>")
    if isinstance(params, dict):
      lines.append(_cas_render_extra_keys(params, {"type", "properties", "required"}))
      if "required" in params:
        lines.append(f"\n<required>{json.dumps(params['required'])}</required>")
    lines.append("\n</parameters>")
    lines.append(_cas_render_extra_keys(fn, {"type", "name", "description", "parameters"}))
    lines.append("\n</function>")
  lines.append(
    "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
    "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
    "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
    "</IMPORTANT>"
  )
  return "".join(lines)


def format_cascade3_prompt(messages: list, tools=None, reasoning_effort=None, enable_thinking=None) -> tuple[str, bool]:
  """Exact match to nvidia/Nemotron-Labs-Cascade-3-30B-A3B chat_template.jinja."""
  eff = (reasoning_effort or "").lower() if isinstance(reasoning_effort, str) else None
  if enable_thinking is False or eff in ("none", "off"):
    think = False
  else:
    think = True

  if messages and messages[0].get("role") in ("system", "developer"):
    sys_msg = _qw4_render_content(messages[0].get("content"))
    loop_msgs = messages[1:]
  else:
    sys_msg = ""
    loop_msgs = messages

  out = [f"<|im_start|>system\n{sys_msg}"]
  if tools:
    if sys_msg:
      out.append("\n\n")
    out.append(_cas_render_tools(tools))
  out.append("<|im_end|>\n")

  n_msgs = len(loop_msgs)
  for idx, m in enumerate(loop_msgs):
    role = m.get("role", "user")
    if role == "developer":
      role = "system"
    if role == "assistant":
      reasoning = (m.get("reasoning_content") or m.get("reasoning") or "").strip()
      body = _qw4_render_content(m.get("content"))
      if reasoning:
        content = f"<think>{reasoning}</think>{body.strip()}"
      else:
        if "<think>" not in body and "</think>" not in body:
          content = f"<think></think>{body}"
        else:
          content = body
      tcs = m.get("tool_calls") or []
      if tcs:
        out.append("<|im_start|>assistant\n")
        if content.strip():
          out.append(content.strip() + "\n")
        else:
          out.append("<think></think>")
        out.append(_qw4_render_tool_calls(tcs) + "\n<|im_end|>\n")
      else:
        out.append(f"<|im_start|>assistant\n{content.strip()}<|im_end|>\n")
    elif role in ("user", "system"):
      out.append(f"<|im_start|>{role}\n{_qw4_render_content(m.get('content'))}<|im_end|>\n")
    elif role == "tool":
      prev_role = loop_msgs[idx - 1].get("role") if idx > 0 else None
      next_role = loop_msgs[idx + 1].get("role") if idx + 1 < n_msgs else None
      if prev_role != "tool":
        out.append("<|im_start|>tool\n")
      out.append(f"<tool_response>\n{_qw4_render_content(m.get('content'))}\n</tool_response>\n")
      if next_role != "tool":
        out.append("<|im_end|>\n")
    else:
      out.append(f"<|im_start|>{role}\n{_qw4_render_content(m.get('content'))}<|im_end|>\n")

  if think:
    out.append("<|im_start|>assistant\n<think>")
    return "".join(out), True
  out.append("<|im_start|>assistant\n<think></think>")
  return "".join(out), False


def _d2d_batch(ctx, pairs: list):
  """Pure GPU VRAM->VRAM DMA batch via async copy engine (448 GB/s, zero USB bulk)."""
  import tinygrad.runtime.ops_nv as onv
  ace = ctx.ace
  nvg, nvm = onv.nv_gpu, onv.nvm
  ctx.synchronize()
  cmds = []
  CHUNK = 16 * 1024 * 1024
  for dst, src, n in pairs:
    off = 0
    while off < n:
      m = min(CHUNK, n - off)
      s, d = src + off, dst + off
      cmds += nvm(4, nvg.NVC6B5_OFFSET_IN_UPPER, s >> 32, s & 0xffffffff, d >> 32, d & 0xffffffff)
      cmds += nvm(4, nvg.NVC6B5_LINE_LENGTH_IN, m)
      cmds += nvm(4, nvg.NVC6B5_LAUNCH_DMA, onv.nv_flags(
        "NVC6B5_LAUNCH_DMA", data_transfer_type="non_pipelined",
        src_memory_layout="pitch", dst_memory_layout="pitch",
      ))
      off += m
  ace.sem_value += 1
  sem = ace.va + ace.sem_off
  cmds += nvm(4, nvg.NVC6B5_SET_SEMAPHORE_A, sem >> 32, sem & 0xffffffff, ace.sem_value & 0xffffffff)
  cmds += nvm(4, nvg.NVC6B5_LAUNCH_DMA, onv.nv_flags(
    "NVC6B5_LAUNCH_DMA", flush_enable="true", semaphore_type="release_one_word_semaphore",
  ))
  ace._submit(cmds)
  ace._wait_sem(ace.sem_value)


class Metrics:
  """Thread-safe Prometheus counters scraped by Local AI (/metrics)."""

  def __init__(self):
    self._lock = threading.Lock()
    self.prompt_tokens = 0
    self.gen_tokens = 0
    self.requests = 0
    self.prefill_tokens = 0
    self.prefill_seconds = 0.0
    self.running = 0
    self.waiting = 0

  def enqueue(self):
    with self._lock:
      self.waiting += 1

  def cancel_waiting(self):
    with self._lock:
      self.waiting = max(0, self.waiting - 1)

  def start_req(self):
    with self._lock:
      self.waiting += 1

  def begin_gpu(self, was_queued: bool = True):
    with self._lock:
      if was_queued:
        self.waiting = max(0, self.waiting - 1)
      self.running += 1

  def add_prefill(self, total_prompt_toks: int, secs: float, computed_toks: int = None):
    if computed_toks is None:
      computed_toks = total_prompt_toks
    with self._lock:
      self.prompt_tokens += total_prompt_toks
      self.prefill_tokens += computed_toks
      self.prefill_seconds += max(0.0, secs)

  def add_gen(self, n_tok: int):
    with self._lock:
      self.gen_tokens += n_tok

  def finish_req(self, ok: bool = True):
    with self._lock:
      self.running = max(0, self.running - 1)
      if ok:
        self.requests += 1

  def render(self, model: str) -> str:
    with self._lock:
      return (
        f"process_start_time_seconds {START_TIME:.3f}\n"
        f'vllm:prompt_tokens_total{{model_name="{model}"}} {self.prompt_tokens}\n'
        f'vllm:generation_tokens_total{{model_name="{model}"}} {self.gen_tokens}\n'
        f'vllm:request_success_total{{model_name="{model}",finished_reason="stop"}} {self.requests}\n'
        f'vllm:engine_prefill_tokens_sum{{model_name="{model}"}} {self.prefill_tokens}\n'
        f'vllm:engine_prefill_seconds_sum{{model_name="{model}"}} {self.prefill_seconds:.6f}\n'
        f'vllm:num_requests_running{{model_name="{model}"}} {self.running}\n'
        f'vllm:num_requests_waiting{{model_name="{model}"}} {self.waiting}\n'
      )


class MuseEngine:
  """V3 Max Muse-Glimmer-1.5-30B (EXL3 3.0bpw) + DFlash-2 (EXL3 2.8bpw, K=16)."""

  def __init__(self, model_dir: Path, draft_dir: Path, kv_mode: str, max_ctx: int, served_name: str, spec: bool = True):
    import numpy as np
    import tgcu
    import run_muse_glimmer as rmg
    import run_muse_dflash2 as rmd

    self.np = np
    self.served_name = served_name
    self.max_ctx = max_ctx
    self.spec = spec
    self.lock = threading.Lock()
    self.metrics = Metrics()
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

    def fast_get_verify_graph(M: int, logits_mode="all", global_splits: int = 27) -> int:
      if logits_mode is True:
        logits_mode = "all"
      elif logits_mode is False:
        logits_mode = "last"
      key = ("warp8", M, logits_mode, global_splits, tgt.kv_alloc["kb"], tgt.kv_alloc["vb"])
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
      if logits_mode == "all":
        t.ctx.launch(t.k_rmsnorm, (M, 1, 1), (256, 1, 1), 0, struct.pack("<QQQif", t.d_resid, t.d_final_norm, t.d_x16, t.H, t.RMS_EPS))
        t._exl3(t.lm_head, t.d_x16, df.d_logits16, M)
        t.ctx.launch(t.k_argmax, (M, 1, 1), (512, 1, 1), 0, struct.pack("<QQQiif", df.d_logits16, t.d_out_id, t.d_out_val, t.V, t.N_VOCAB_PAD, t.SOFTCAP))
      elif logits_mode == "last":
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

    # Bit-exact 2-slot VRAM prefix KV cache (last_prompt + shared system_prefix):
    # Global K3V2 pages [0..L-1] & sinks [0..7] stay untouched by positions >= L;
    # snapshotting Target SWA (78 MiB) + Draft SWA (40 MiB) + Global Recent64 (0.85 MiB)
    # via GPU-to-GPU copy engine takes ~1 ms and gives 20-50x faster multi-turn prefills!
    kv = tgt.kv_alloc
    self._recent_layer_bytes = max(1, kv["n_recent"]) * tgt.NKV * tgt.D * 2 if kv["n_recent"] > 0 else 0
    recent_total = len(tgt.full_layers) * 2 * self._recent_layer_bytes
    def _alloc_snap():
      return {
        "tgt_swa": tgt.ctx.malloc(tgt.swa_total_bytes),
        "df_swa": tgt.ctx.malloc(df.swa_bytes),
        "recent": tgt.ctx.malloc(recent_total) if recent_total > 0 else 0,
        "ids": [],
        "anchor": None,
      }
    self.snap_last = _alloc_snap()
    self.snap_sys = _alloc_snap()
    self.global_ids = []

    df.get_verify_graph(16, "all", self.global_splits)
    df.get_verify_graph(16, "none", self.global_splits)
    df.get_verify_graph(16, "last", self.global_splits)
    get_draft_graph(16)
    # Warmup on main thread before opening HTTP port (proves BAR1/DMA + DFlash-2 healthy!)
    w = self.handle_chat({"messages": [{"role": "user", "content": "Say OK."}], "reasoning_effort": "low", "max_tokens": 32})
    print(f"[MuseGlimmer] Warmup OK: {w['content']!r} ({w['decode_tps']:.1f} tok/s)", flush=True)
    # Reset metrics & warmup prefix cache so first user request starts clean
    self.metrics = Metrics()
    self.snap_last["ids"] = []
    self.snap_last["anchor"] = None
    self.snap_sys["ids"] = []
    self.snap_sys["anchor"] = None
    self.global_ids = []

  def _snap_pairs(self, slot: dict, saving: bool) -> list:
    t, df = self.tgt, self.df
    kv = t.kv_alloc
    pairs = []
    if saving:
      pairs.append((slot["tgt_swa"], t.d_swa_slab, t.swa_total_bytes))
      pairs.append((slot["df_swa"], df.d_swa, df.swa_bytes))
    else:
      pairs.append((t.d_swa_slab, slot["tgt_swa"], t.swa_total_bytes))
      pairs.append((df.d_swa, slot["df_swa"], df.swa_bytes))
    rl = self._recent_layer_bytes
    if rl > 0 and slot["recent"]:
      off = 0
      for gi in range(len(t.full_layers)):
        if saving:
          pairs.append((slot["recent"] + off, kv["kr"][gi], rl)); off += rl
          pairs.append((slot["recent"] + off, kv["vr"][gi], rl)); off += rl
        else:
          pairs.append((kv["kr"][gi], slot["recent"] + off, rl)); off += rl
          pairs.append((kv["vr"][gi], slot["recent"] + off, rl)); off += rl
    return pairs

  def _save_snap(self, slot: dict, ids: list, anchor=None):
    _d2d_batch(self.tgt.ctx, self._snap_pairs(slot, saving=True))
    slot["ids"] = list(ids)
    slot["anchor"] = anchor

  def _restore_snap(self, slot: dict):
    _d2d_batch(self.tgt.ctx, self._snap_pairs(slot, saving=False))

  def _run_tokens(self, prompt_ids: list, max_new: int, on_batch=None, cancel_ev=None, sys_snap_pos=None):
    """Run DFlash-2 speculative decode (or M=1 base), with bit-exact prefix KV cache & cancellation."""
    t, df, np = self.tgt, self.df, self.np
    n = len(prompt_ids)
    t_pf0 = time.perf_counter()
    if self.spec:
      # Check bit-exact prefix cache (snap_last & snap_sys): valid iff Global K3V2 [0..L-1] intact
      best_snap = None
      best_len = 0
      for snap in (self.snap_last, self.snap_sys):
        s_ids = snap["ids"]
        L = len(s_ids)
        if L <= best_len or L > n:
          continue
        if L == n and snap["anchor"] is None:
          continue
        if len(self.global_ids) >= L and self.global_ids[:L] == s_ids and prompt_ids[:L] == s_ids:
          best_snap = snap
          best_len = L

      start_off = 0
      if best_snap is not None:
        self._restore_snap(best_snap)
        start_off = best_len

      self.global_ids = self.global_ids[:start_off]
      computed_pf = n - start_off

      if start_off == n:
        anchor = best_snap["anchor"]
      else:
        need_sys_snap = (
          sys_snap_pos is not None
          and start_off < sys_snap_pos < n
          and not (len(self.snap_sys["ids"]) == sys_snap_pos and self.snap_sys["ids"] == prompt_ids[:sys_snap_pos]
                   and len(self.global_ids) >= sys_snap_pos and self.global_ids[:sys_snap_pos] == self.snap_sys["ids"])
        )
        off = start_off
        while off < n:
          if cancel_ev is not None and cancel_ev.is_set():
            return None
          chunk_end = min(off + df.BLK, n)
          if need_sys_snap and off < sys_snap_pos < chunk_end:
            chunk_end = sys_snap_pos
          chunk = prompt_ids[off:chunk_end]
          m = len(chunk)
          is_last = (chunk_end == n)
          gva = df.get_verify_graph(m, "last" if is_last else "none", self.global_splits)
          emb = (t.embed_mm[chunk].astype(np.uint32) << 16).view(np.float32)
          t.ctx.mapped_mv[t.d_io_off:t.d_io_off + 16] = struct.pack("<iiii", off, chunk_end, 0, 0)
          t.ctx.ace.h2d(t.d_resid, emb.tobytes())
          t.ctx._submit(t.ctx._pushbuf(gva))
          t.ctx.synchronize()
          need_df = (chunk_end > n - df.SWA_WIN) or (need_sys_snap and off < sys_snap_pos and chunk_end > sys_snap_pos - df.SWA_WIN)
          if need_df:
            df.update_draft_kv(m, off)
          self.global_ids.extend(chunk)
          if need_sys_snap and chunk_end == sys_snap_pos:
            self._save_snap(self.snap_sys, prompt_ids[:sys_snap_pos], anchor=None)
            need_sys_snap = False
          off = chunk_end
        anchor = struct.unpack("<i", bytes(t.ctx.mapped_mv[t.d_io_off + 64:t.d_io_off + 68]))[0]
        if n >= 16:
          self._save_snap(self.snap_last, prompt_ids, anchor=anchor)

      t_pf = max(1e-6, time.perf_counter() - t_pf0)
      self.metrics.add_prefill(n, t_pf, computed_toks=computed_pf)

      g_ver16 = df.get_verify_graph(df.BLK, "all", self.global_splits)
      gen = [anchor]
      self.metrics.add_gen(1)
      if on_batch and anchor not in t.EOS_IDS:
        on_batch([anchor])
      pos = n
      t_dec0 = time.perf_counter()
      while len(gen) < max_new and anchor not in t.EOS_IDS:
        if cancel_ev is not None and cancel_ev.is_set():
          break
        draft_ids = df.draft_block(anchor, pos)
        emb = (t.embed_mm[draft_ids].astype(np.uint32) << 16).view(np.float32)
        t.ctx.mapped_mv[t.d_io_off:t.d_io_off + 16] = struct.pack("<iiii", pos, pos + df.BLK, 0, 0)
        t.ctx.ace.h2d(t.d_resid, emb.tobytes())
        t.ctx._submit(t.ctx._pushbuf(g_ver16))
        t.ctx.synchronize()
        preds = struct.unpack("<16i", bytes(t.ctx.mapped_mv[t.d_io_off + 64:t.d_io_off + 128]))

        n_acc = 1
        for i in range(df.BLK - 1):
          if preds[i] == draft_ids[i + 1]:
            n_acc += 1
          else:
            break
        accepted = draft_ids[1:n_acc] + [preds[n_acc - 1]]
        df.update_draft_kv(n_acc, pos)
        pos += n_acc

        emitted = []
        for tok in accepted:
          gen.append(tok)
          self.metrics.add_gen(1)
          if tok in t.EOS_IDS:
            break
          emitted.append(tok)
          if len(gen) >= max_new:
            break
        if on_batch and emitted:
          on_batch(emitted)
        anchor = gen[-1]
      t_dec = max(1e-6, time.perf_counter() - t_dec0)
      return gen, n, start_off, t_pf, t_dec

    # Non-speculative M=1 fallback
    t.get_graph(1, True, 72)
    nxt, _, t_pf = t.prefill(prompt_ids, global_splits=72)
    self.metrics.add_prefill(n, t_pf, computed_toks=n)
    gen = [nxt]
    self.metrics.add_gen(1)
    if on_batch and nxt not in t.EOS_IDS:
      on_batch([nxt])
    pos = n
    t_dec0 = time.perf_counter()
    while len(gen) < max_new and nxt not in t.EOS_IDS:
      if cancel_ev is not None and cancel_ev.is_set():
        break
      nxt = t.step(nxt, pos, global_splits=72)
      pos += 1
      gen.append(nxt)
      self.metrics.add_gen(1)
      if on_batch and nxt not in t.EOS_IDS:
        on_batch([nxt])
    t_dec = max(1e-6, time.perf_counter() - t_dec0)
    return gen, n, 0, t_pf, t_dec

  def handle_chat(self, req: dict, send_chunk=None, cancel_ev=None, already_queued: bool = False):
    messages = req.get("messages") or []
    tools = req.get("tools")
    effort = req.get("reasoning_effort") or "low"
    max_tok = int(req.get("max_tokens") or req.get("max_completion_tokens") or 2048)
    max_tok = max(1, min(max_tok, 32768))

    prompt = format_muse_prompt(messages, tools=tools, reasoning_effort=effort)
    prompt_ids = self.tgt.tok.encode(prompt, add_special_tokens=False).ids
    if len(prompt_ids) + 16 > self.max_ctx:
      raise ValueError(f"Prompt length {len(prompt_ids)} exceeds max_ctx {self.max_ctx}")

    # System prompt ends at the first <|eot|> (200008); snapshot it for multi-session prefix reuse
    sys_snap_pos = None
    try:
      p0 = prompt_ids.index(200008) + 1
      if 256 <= p0 < len(prompt_ids):
        sys_snap_pos = p0
    except ValueError:
      pass

    if not already_queued:
      self.metrics.start_req()
    ok = False
    with self.lock:
      self.metrics.begin_gpu(was_queued=True)
      try:
        if send_chunk is None:
          out = self._run_tokens(prompt_ids, max_tok, cancel_ev=cancel_ev, sys_snap_pos=sys_snap_pos)
          if out is None:
            return {"cancelled": True}
          gen, n_pf, cached_tok, t_pf, t_dec = out
          raw = self.tgt.tok.decode(gen, skip_special_tokens=False)
          content, reasoning, tool_calls = parse_muse_output(raw)
          finish = "tool_calls" if tool_calls else ("length" if len(gen) >= max_tok and gen[-1] not in self.tgt.EOS_IDS else "stop")
          ok = True
          pf_new = n_pf - cached_tok
          sys.stderr.write(
            f"[muse] prompt={n_pf} cached={cached_tok} pf={pf_new} ({t_pf:.2f}s, {pf_new/t_pf:.0f} t/s) "
            f"gen={len(gen)} ({max(1, len(gen)-1)/t_dec:.1f} t/s) finish={finish}\n"
          )
          sys.stderr.flush()
          return {
            "content": content,
            "reasoning_content": reasoning,
            "tool_calls": tool_calls,
            "finish_reason": finish,
            "prompt_tokens": n_pf,
            "cached_tokens": cached_tok,
            "completion_tokens": len(gen),
            "decode_tps": max(1, len(gen) - 1) / t_dec,
            "prefill_tps": pf_new / t_pf,
          }

        # Streaming state machine: decode full prefix each round to preserve UTF-8 / multi-token boundaries
        acc_ids = []
        state = {"pos": 0, "mode": "hdr", "recip": "user", "buf": "", "tool_buf": "", "tool_calls": []}

        def on_batch(new_ids):
          acc_ids.extend(new_ids)
          full = self.tgt.tok.decode(acc_ids, skip_special_tokens=False)
          # Never split mid-special-token ("<|...")
          cut = len(full)
          lt = full.rfind("<|")
          if lt >= state["pos"] and ">" not in full[lt:]:
            cut = lt
          delta = full[state["pos"]:cut]
          if not delta:
            return
          state["pos"] = cut
          buf = state["buf"] + delta
          state["buf"] = ""
          while buf:
            if state["mode"] == "hdr":
              mi = buf.find("<|message|>")
              if mi < 0:
                # If no special tag arrives in first 64 chars, treat as direct user content
                if len(buf) > 64 and "<|" not in buf and "to=" not in buf:
                  state["mode"] = "body"
                  state["recip"] = "user"
                  send_chunk({"content": buf})
                  buf = ""
                else:
                  state["buf"] = buf
                  buf = ""
                break
              hdr = buf[:mi]
              m_to = re.search(r"to=([^\s<]+)", hdr)
              state["recip"] = m_to.group(1) if m_to else "user"
              state["mode"] = "body"
              state["tool_buf"] = ""
              buf = buf[mi + len("<|message|>"):]
            else:
              ei = buf.find("<|eom|>")
              ti = buf.find("<|eot|>")
              stop_i = min(x for x in (ei, ti) if x >= 0) if (ei >= 0 or ti >= 0) else -1
              piece = buf if stop_i < 0 else buf[:stop_i]
              if piece:
                if state["recip"] == "self":
                  send_chunk({"reasoning_content": piece})
                elif state["recip"] in ("user", "commentary"):
                  send_chunk({"content": piece})
                else:
                  state["tool_buf"] += piece
              if stop_i < 0:
                buf = ""
                break
              if state["recip"] not in ("self", "user", "commentary") and state["tool_buf"]:
                state["tool_calls"].extend(_parse_atem_calls(state["tool_buf"]))
                state["tool_buf"] = ""
              tag_len = len("<|eom|>") if stop_i == ei else len("<|eot|>")
              buf = buf[stop_i + tag_len:]
              state["mode"] = "hdr"

        out = self._run_tokens(prompt_ids, max_tok, on_batch=on_batch, cancel_ev=cancel_ev, sys_snap_pos=sys_snap_pos)
        if out is None:
          sys.stderr.write(f"[muse] cancelled during prefill (prompt={len(prompt_ids)})\n")
          sys.stderr.flush()
          return {"cancelled": True}
        gen, n_pf, cached_tok, t_pf, t_dec = out
        if cancel_ev is not None and cancel_ev.is_set():
          sys.stderr.write(f"[muse] cancelled during decode (prompt={n_pf}, cached={cached_tok}, gen={len(gen)})\n")
          sys.stderr.flush()
          return {"cancelled": True}
        if state["buf"] and state["mode"] == "body":
          if state["recip"] == "self":
            send_chunk({"reasoning_content": state["buf"]})
          elif state["recip"] in ("user", "commentary"):
            send_chunk({"content": state["buf"]})
          else:
            state["tool_buf"] += state["buf"]
        if state["tool_buf"]:
          state["tool_calls"].extend(_parse_atem_calls(state["tool_buf"]))
        if state["tool_calls"]:
          for ti, tc in enumerate(state["tool_calls"]):
            send_chunk({"tool_calls": [{"index": ti, **tc}]})
        finish = "tool_calls" if state["tool_calls"] else ("length" if len(gen) >= max_tok and gen[-1] not in self.tgt.EOS_IDS else "stop")
        ok = True
        pf_new = n_pf - cached_tok
        sys.stderr.write(
          f"[muse] prompt={n_pf} cached={cached_tok} pf={pf_new} ({t_pf:.2f}s, {pf_new/t_pf:.0f} t/s) "
          f"gen={len(gen)} ({max(1, len(gen)-1)/t_dec:.1f} t/s) finish={finish}\n"
        )
        sys.stderr.flush()
        return {
          "finish_reason": finish,
          "prompt_tokens": n_pf,
          "cached_tokens": cached_tok,
          "completion_tokens": len(gen),
          "decode_tps": max(1, len(gen) - 1) / t_dec,
          "prefill_tps": pf_new / t_pf,
        }
      finally:
        self.metrics.finish_req(ok=ok)


# ---------------------------------------------------------------------------
# Inkling-2-Mini official chat_template.jinja formatter & reasoning/tool parser
# ---------------------------------------------------------------------------
_INK_EFFORT_MAP = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99}
_INK_ROLE_TOK = {"user": "<|message_user|>", "assistant": "<|message_model|>", "system": "<|message_system|>", "tool": "<|message_tool|>"}


def _ink_render_content(content) -> str:
  if content is None:
    return ""
  if isinstance(content, str):
    return content
  if isinstance(content, list):
    out = []
    for p in content:
      if isinstance(p, str):
        out.append(p)
      elif isinstance(p, dict) and p.get("type", "text") in ("text", "input_text", "output_text"):
        out.append(str(p.get("text") or ""))
    return "".join(out)
  return json.dumps(content)


def format_inkling_prompt(messages: list, tools=None, reasoning_effort=None, enable_thinking=None) -> str:
  """Format OpenAI messages into the exact Thinking Machines Inkling-2-Mini chat_template.jinja."""
  if enable_thinking is False:
    eff_num = 0.0
  elif reasoning_effort is None:
    eff_num = 0.2  # fast, accurate default: emits concise reasoning + direct answers + reliable tools
  elif isinstance(reasoning_effort, str):
    k = reasoning_effort.strip().lower()
    if k in _INK_EFFORT_MAP:
      eff_num = _INK_EFFORT_MAP[k]
    else:
      try:
        eff_num = max(0.0, min(0.99, float(k)))
      except ValueError:
        eff_num = 0.2
  else:
    eff_num = max(0.0, min(0.99, float(reasoning_effort)))

  eff_str = "0" if eff_num == 0.0 else str(eff_num)
  effort_msg = f"<|message_system|><|content_text|>Thinking effort level: {eff_str}<|end_message|>"

  out = []
  if tools:
    specs = []
    for tool in tools:
      fn = tool.get("function", tool) if isinstance(tool, dict) else {}
      specs.append({
        "description": fn.get("description") or "",
        "name": fn.get("name", ""),
        "parameters": fn.get("parameters") or {},
        "type": (tool.get("type") if isinstance(tool, dict) and tool.get("type") else "function"),
      })
    out.append(f"<|message_system|>tool_declare<|content_xml|>{json.dumps(specs, sort_keys=True, separators=(',', ':'))}<|end_message|>")

  effort_emitted = False
  for m in messages:
    role = m.get("role", "user")
    if role == "developer":
      role = "system"
    rtok = _INK_ROLE_TOK.get(role, "<|message_user|>")
    if not effort_emitted and role != "system":
      out.append(effort_msg)
      effort_emitted = True

    header = rtok
    if role == "tool":
      tname = m.get("name") or ""
      if not tname and m.get("tool_call_id"):
        tcid = m["tool_call_id"]
        for prev in messages:
          if prev.get("role") == "assistant" and prev.get("tool_calls"):
            for tc in prev["tool_calls"]:
              if tc.get("id") == tcid and (tc.get("function") or {}).get("name"):
                tname = tc["function"]["name"]
      header = rtok + tname
    elif role == "assistant" and m.get("name"):
      header = rtok + str(m["name"])

    if role == "assistant":
      rc = m.get("reasoning_content") or m.get("reasoning") or ""
      if rc:
        out.append(f"{header}<|content_thinking|>{rc}<|end_message|>")
      body = _ink_render_content(m.get("content"))
      tcs = m.get("tool_calls") or []
      if body or not (tcs or rc):
        out.append(f"{header}<|content_text|>{body}<|end_message|>")
      for tc in tcs:
        fn = tc.get("function", {}) if isinstance(tc, dict) else {}
        fname = fn.get("name", "")
        args = fn.get("arguments", {})
        if isinstance(args, str):
          try:
            args = json.loads(args)
          except Exception:
            args = {}
        if not isinstance(args, dict):
          args = {}
        args_items = ",".join(f"{json.dumps(k)}:{json.dumps(args[k], separators=(',', ':'))}" for k in sorted(args.keys()))
        payload = f'{{"name":{json.dumps(fname, separators=(",", ":"))},"args":{{{args_items}}}}}'
        out.append(f"<|message_model|>{fname}<|content_invoke_tool_json|>{payload}<|end_message|>")
      out.append("<|content_model_end_sampling|>")
    else:
      body = _ink_render_content(m.get("content"))
      out.append(f"{header}<|content_text|>{body}<|end_message|>")

  if not effort_emitted:
    out.append(effort_msg)
  return "".join(out)


def parse_inkling_output(raw: str):
  """Parse Inkling-2-Mini special-token segments into (content, reasoning_content, tool_calls)."""
  s = raw.split("<|content_model_end_sampling|>", 1)[0]
  reasoning_parts, content_parts, tool_calls = [], [], []
  for seg in s.split("<|end_message|>"):
    if not seg:
      continue
    if "<|content_thinking|>" in seg:
      body = seg.split("<|content_thinking|>", 1)[1]
      if body:
        reasoning_parts.append(body)
    elif "<|content_invoke_tool_json|>" in seg:
      hdr, body = seg.split("<|content_invoke_tool_json|>", 1)
      hdr_name = hdr.replace("<|message_model|>", "").strip()
      body_s = body.strip()
      fname, args = hdr_name, {}
      try:
        obj = json.loads(body_s)
        if isinstance(obj, dict):
          fname = obj.get("name") or hdr_name
          raw_args = obj.get("args", obj.get("arguments", {}))
          args = raw_args if isinstance(raw_args, dict) else {}
      except Exception:
        pass
      if fname:
        tool_calls.append({
          "id": f"call_{uuid.uuid4().hex[:12]}",
          "type": "function",
          "function": {"name": fname, "arguments": json.dumps(args)},
        })
    elif "<|content_text|>" in seg:
      body = seg.split("<|content_text|>", 1)[1]
      if body:
        content_parts.append(body)
    else:
      clean = re.sub(r"<\|[^|]+\|>", "", seg)
      if clean:
        content_parts.append(clean)
  reasoning = "\n".join(reasoning_parts).strip() or None
  content = "".join(content_parts)
  if tool_calls and not content:
    content = None
  return content, reasoning, tool_calls


class InklingEngine:
  """Wave 4 Inkling-2-Mini (EXL3 3.60bpw) + TN=384 Grouped MoE + 1-Bit POPC MTP (K=6) + 262K Q4 KV + 2-Slot Prefix Cache."""

  def __init__(self, model_dir: Path, kv_mode: str, max_ctx: int, served_name: str, verify_k: int = 6, spec: bool = True):
    import numpy as np
    import run_inkling2_v4 as riv4

    self.np = np
    self.served_name = served_name
    self.max_ctx = max_ctx
    self.verify_k = verify_k
    self.spec = spec
    self.lock = threading.Lock()
    self.metrics = Metrics()

    r = riv4.Inkling2V4Runner(
      model_dir=model_dir,
      kv_mode=kv_mode,
      max_ctx=max_ctx,
      comp_a=0.65,
      n_recent=0,
      mtp_kv_bits=(3, 2),
      mtp_comp_a=0.0,
      mtp_n_recent=0,
      use_fast_draft_head=True,
      prefill_chunk=128,
      verify_k=verify_k,
      glob_splits=27,
    )
    self.r = r

    # 2-slot GPU-to-GPU VRAM prefix cache (aligned to 32-token page boundaries, 171 MiB/slot, 0.38 ms restore!)
    self._snap_bytes = (
      r.tails_f16_bytes + r.tails_f32_bytes + r.swa_total_bytes + r.mtp_swa_bytes
      + riv4.align256(r.mH * 4) + (2 * riv4.align256(r.mtp_gkv["rr"] * r.mNKV * r.mD * 2) if r.mtp_gkv["rr"] > 0 else 0)
    )
    self._mcomm_b = riv4.align256(r.mH * 4)
    self._mrec_b = riv4.align256(r.mtp_gkv["rr"] * r.mNKV * r.mD * 2) if r.mtp_gkv["rr"] > 0 else 0
    self.snap_last = {"buf": r.ctx.malloc(self._snap_bytes), "ids": []}
    self.snap_sys = {"buf": r.ctx.malloc(self._snap_bytes), "ids": []}
    self.global_ids = []

    # Pre-instantiate hot CUDA graphs before opening HTTP port (incl. adaptive verify_K in 2..verify_k!)
    r.get_m1_graph()
    for m in (128, 64, 16, 8, 1):
      r.get_prefill_graph(m, do_mtp=self.spec, do_mtp_swa=self.spec, is_last=(m == 1))
      if m >= 64 and self.spec:
        r.get_prefill_graph(m, do_mtp=True, do_mtp_swa=False, is_last=False)
    if self.spec:
      for k in range(2, verify_k + 1):
        r.get_verify_graph(k)
      r.get_draft_only_graph(verify_k)
      r.get_commit_and_draft_graph(3)
      r.get_commit_and_draft_graph(verify_k)
      r.get_commit_only_graph(verify_k)

    w = self.handle_chat({"messages": [{"role": "user", "content": "Reply with only OK."}], "reasoning_effort": "none", "max_tokens": 24})
    print(f"[Inkling2-V4] Warmup OK: {w['content']!r} ({w['decode_tps']:.1f} tok/s) | snap={2*self._snap_bytes/1048576:.1f} MiB", flush=True)
    self.metrics = Metrics()
    self.snap_last["ids"] = []
    self.snap_sys["ids"] = []
    self.global_ids = []

  def _snap_pairs(self, slot: dict, saving: bool) -> list:
    r = self.r
    buf = slot["buf"]
    pairs, off = [], 0
    def add(vram_va: int, nbytes: int):
      nonlocal off
      pairs.append((buf + off, vram_va, nbytes) if saving else (vram_va, buf + off, nbytes))
      off += nbytes
    add(r.d_tails_f16, r.tails_f16_bytes)
    add(r.d_tails_f32, r.tails_f32_bytes)
    add(r.d_swa_slab, r.swa_total_bytes)
    add(r.d_mswa_slab, r.mtp_swa_bytes)
    add(r.d_mcomm, self._mcomm_b)
    if self._mrec_b > 0:
      add(r.mtp_gkv["kr"], self._mrec_b)
      add(r.mtp_gkv["vr"], self._mrec_b)
    return pairs

  def _save_snap(self, slot: dict, ids: list):
    assert len(ids) % 32 == 0
    _d2d_batch(self.r.ctx, self._snap_pairs(slot, saving=True))
    slot["ids"] = list(ids)

  def _restore_snap(self, slot: dict):
    _d2d_batch(self.r.ctx, self._snap_pairs(slot, saving=False))
    self.r.pos = len(slot["ids"])
    self.r.mtp_ctx_len = self.r.pos

  def _prefill_cached(self, prompt_ids: list, cancel_ev=None, sys_snap_pos=None):
    """Bit-exact 32-token-page-aligned prefix-cached M=128 prefill with cancellation."""
    r, np = self.r, self.np
    n = len(prompt_ids)
    t_pf0 = time.perf_counter()

    best_snap, best_len = None, 0
    for snap in (self.snap_last, self.snap_sys):
      s_ids = snap["ids"]
      L = len(s_ids)
      if L <= best_len or L >= n:
        continue
      if len(self.global_ids) >= L and self.global_ids[:L] == s_ids and prompt_ids[:L] == s_ids:
        best_snap, best_len = snap, L

    if best_snap is not None:
      self._restore_snap(best_snap)
      pos = best_len
      self.global_ids = self.global_ids[:pos]
    else:
      r.reset_state()
      pos = 0
      self.global_ids = []

    computed_pf = n - pos
    arr = np.asarray(prompt_ids, dtype=np.int32)
    C = r.prefill_chunk
    mtp_swa_start = max(0, n - r.mSWA)

    sys_target = ((sys_snap_pos // 32) * 32) if (sys_snap_pos is not None and sys_snap_pos >= 64) else None
    need_sys = (
      sys_target is not None and pos < sys_target < n
      and not (len(self.snap_sys["ids"]) == sys_target and self.snap_sys["ids"] == prompt_ids[:sys_target]
               and len(self.global_ids) >= sys_target and self.global_ids[:sys_target] == self.snap_sys["ids"])
    )
    last_target = ((n - 1) // 32) * 32
    need_last = (last_target >= 32 and last_target > pos)

    while pos < n:
      if cancel_ev is not None and cancel_ev.is_set():
        return None
      next_stop = n
      if need_sys and pos < sys_target < next_stop:
        next_stop = sys_target
      if need_last and pos < last_target < next_stop:
        next_stop = last_target
      rem = next_stop - pos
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
      is_last = (pos + m == n)
      do_swa = self.spec and (
        (pos + m > mtp_swa_start)
        or (need_sys and pos < sys_target and pos + m > sys_target - r.mSWA)
        or (need_last and pos < last_target and pos + m > last_target - r.mSWA)
      )
      gva = r.get_prefill_graph(m, do_mtp=self.spec, do_mtp_swa=do_swa, is_last=is_last)
      emb = r.embed_dec.decode(arr[pos:pos + m], r._h_emb_buf)
      r.ctx.mapped_mv[r.d_io_off:r.d_io_off + 16] = struct.pack("<iiii", pos, pos + m, 0, m)
      r.ctx.ace.h2d(r.d_emb, emb.tobytes())
      r._launch_submit(gva)
      self.global_ids.extend(prompt_ids[pos:pos + m])
      pos += m
      r.pos = pos
      if self.spec:
        r.mtp_ctx_len = pos
      if need_sys and pos == sys_target:
        self._save_snap(self.snap_sys, prompt_ids[:sys_target])
        need_sys = False
      if need_last and pos == last_target:
        self._save_snap(self.snap_last, prompt_ids[:last_target])
        need_last = False

    anchor = struct.unpack("<i", bytes(r.ctx.mapped_mv[r.d_io_off + 64:r.d_io_off + 68]))[0]
    t_pf = max(1e-6, time.perf_counter() - t_pf0)
    return anchor, best_len, computed_pf, t_pf

  def handle_chat(self, req: dict, send_chunk=None, cancel_ev=None, already_queued: bool = False):
    r = self.r
    messages = req.get("messages") or []
    tools = req.get("tools")
    effort = req.get("reasoning_effort")
    chat_kwargs = req.get("chat_template_kwargs") or {}
    enable_thinking = req.get("enable_thinking", chat_kwargs.get("enable_thinking", None))
    max_tokens = int(req.get("max_tokens") or req.get("max_completion_tokens") or 4096)
    max_tokens = max(1, min(max_tokens, 65536))

    prompt = format_inkling_prompt(messages, tools=tools, reasoning_effort=effort, enable_thinking=enable_thinking)
    prompt_ids = r.tok.encode(prompt, add_special_tokens=False).ids
    if len(prompt_ids) + 16 > self.max_ctx:
      raise ValueError(f"Prompt length {len(prompt_ids)} exceeds max_ctx {self.max_ctx}")

    sys_snap_pos = None
    try:
      u_idx = prompt.find("<|message_user|>")
      if u_idx > 0:
        sp_ids = r.tok.encode(prompt[:u_idx], add_special_tokens=False).ids
        if 64 <= len(sp_ids) < len(prompt_ids):
          sys_snap_pos = len(sp_ids)
    except Exception:
      pass

    if not already_queued:
      self.metrics.start_req()
    ok = False
    with self.lock:
      self.metrics.begin_gpu(was_queued=True)
      try:
        pf_out = self._prefill_cached(prompt_ids, cancel_ev=cancel_ev, sys_snap_pos=sys_snap_pos)
        if pf_out is None:
          return {"cancelled": True}
        anchor, cached_tok, computed_pf, t_pf = pf_out
        self.metrics.add_prefill(len(prompt_ids), t_pf, computed_toks=computed_pf)

        acc_ids = []
        st = {"pos": 0, "mode": "idle", "buf": "", "tool_hdr": "", "tool_buf": "", "tool_calls": []}

        def on_batch(new_ids):
          for tid in new_ids:
            self.metrics.add_gen(1)
          if send_chunk is None:
            return
          acc_ids.extend(new_ids)
          full = r.tok.decode(acc_ids, skip_special_tokens=False)
          cut = len(full)
          if full.endswith("\ufffd"):
            cut = full.rfind("\ufffd")
          lt = full.rfind("<|", max(st["pos"], cut - 36), cut)
          if lt >= st["pos"] and "|>" not in full[lt:cut]:
            cut = lt
          delta = full[st["pos"]:cut]
          if not delta:
            return
          st["pos"] = cut
          buf = st["buf"] + delta
          st["buf"] = ""
          while buf:
            if st["mode"] == "idle":
              t_th = buf.find("<|content_thinking|>")
              t_tx = buf.find("<|content_text|>")
              t_tl = buf.find("<|content_invoke_tool_json|>")
              cands = [(pos, kind, tag) for (pos, kind, tag) in [
                (t_th, "think", "<|content_thinking|>"),
                (t_tx, "text", "<|content_text|>"),
                (t_tl, "tool", "<|content_invoke_tool_json|>"),
              ] if pos >= 0]
              if not cands:
                st["buf"] = buf
                break
              pos0, kind, tag = min(cands, key=lambda x: x[0])
              if kind == "tool":
                st["tool_hdr"] = buf[:pos0].replace("<|message_model|>", "").replace("<|end_message|>", "").strip()
              st["mode"] = kind
              buf = buf[pos0 + len(tag):]
            else:
              ei = buf.find("<|end_message|>")
              si = buf.find("<|content_model_end_sampling|>")
              end_pos = ei if (ei >= 0 and (si < 0 or ei < si)) else si
              tag_len = len("<|end_message|>") if end_pos == ei and ei >= 0 else len("<|content_model_end_sampling|>")
              piece = buf if end_pos < 0 else buf[:end_pos]
              if piece:
                if st["mode"] == "think":
                  send_chunk({"reasoning_content": piece})
                elif st["mode"] == "text":
                  send_chunk({"content": piece})
                elif st["mode"] == "tool":
                  st["tool_buf"] += piece
              if end_pos < 0:
                break
              if st["mode"] == "tool":
                _, _, tcs = parse_inkling_output(f"<|message_model|>{st['tool_hdr']}<|content_invoke_tool_json|>{st['tool_buf']}<|end_message|>")
                st["tool_calls"].extend(tcs)
                st["tool_hdr"] = ""
                st["tool_buf"] = ""
              st["mode"] = "idle"
              buf = buf[end_pos + tag_len:]

        if self.spec:
          res = r.generate_spec(
            prompt_ids,
            max_new=max_tokens,
            verify_k=self.verify_k,
            stop_ids=r.EOS_IDS,
            on_batch=on_batch,
            cancel_ev=cancel_ev,
            already_prefilled_anchor=anchor,
            prefill_dt=t_pf,
          )
          if res is None:
            return {"cancelled": True}
          gen = res["gen_ids"]
          t_dec = max(1e-6, (len(gen) - 1) / res["decode_tps"]) if res["decode_tps"] > 0 else 1e-6
          self.global_ids.extend(res.get("committed_ids") or [])
        else:
          gen = [anchor]
          if anchor not in r.EOS_IDS:
            on_batch([anchor])
          t_dec0 = time.perf_counter()
          cur = anchor
          while len(gen) < max_tokens and cur not in r.EOS_IDS:
            if cancel_ev is not None and cancel_ev.is_set():
              return {"cancelled": True}
            self.global_ids.append(cur)
            cur = r.step_m1(cur)
            gen.append(cur)
            if cur not in r.EOS_IDS:
              on_batch([cur])
          t_dec = max(1e-6, time.perf_counter() - t_dec0)

        if send_chunk is not None:
          # Flush any trailing non-tag bytes held back for multi-token tag boundary safety
          if acc_ids:
            full = r.tok.decode(acc_ids, skip_special_tokens=False)
            tail = full[st["pos"]:]
            if tail:
              clean_tail = re.sub(r"<\|[^|]*\|?>?", "", tail)
              if clean_tail:
                if st["mode"] == "think":
                  send_chunk({"reasoning_content": clean_tail})
                elif st["mode"] == "text":
                  send_chunk({"content": clean_tail})
                elif st["mode"] == "tool":
                  st["tool_buf"] += clean_tail
          if st["mode"] == "tool" and st["tool_buf"]:
            _, _, tcs = parse_inkling_output(f"<|message_model|>{st['tool_hdr']}<|content_invoke_tool_json|>{st['tool_buf']}<|end_message|>")
            st["tool_calls"].extend(tcs)
          if st["tool_calls"]:
            for ti, tc in enumerate(st["tool_calls"]):
              send_chunk({"tool_calls": [{"index": ti, **tc}]})
          finish = "tool_calls" if st["tool_calls"] else ("length" if len(gen) >= max_tokens and gen[-1] not in r.EOS_IDS else "stop")
          ok = True
          pf_new = len(prompt_ids) - cached_tok
          sys.stderr.write(
            f"[inkling2-v4] prompt={len(prompt_ids)} cached={cached_tok} pf={pf_new} ({t_pf:.2f}s, {pf_new/t_pf:.0f} t/s) "
            f"gen={len(gen)} ({max(1, len(gen)-1)/t_dec:.1f} t/s) finish={finish}\n"
          )
          sys.stderr.flush()
          return {
            "finish_reason": finish,
            "prompt_tokens": len(prompt_ids),
            "cached_tokens": cached_tok,
            "completion_tokens": len(gen),
            "decode_tps": max(1, len(gen) - 1) / t_dec,
            "prefill_tps": pf_new / t_pf,
          }

        raw = r.tok.decode(gen, skip_special_tokens=False)
        content, reasoning, tool_calls = parse_inkling_output(raw)
        finish = "tool_calls" if tool_calls else ("length" if len(gen) >= max_tokens and gen[-1] not in r.EOS_IDS else "stop")
        ok = True
        pf_new = len(prompt_ids) - cached_tok
        sys.stderr.write(
          f"[inkling2-v4] prompt={len(prompt_ids)} cached={cached_tok} pf={pf_new} ({t_pf:.2f}s, {pf_new/t_pf:.0f} t/s) "
          f"gen={len(gen)} ({max(1, len(gen)-1)/t_dec:.1f} t/s) finish={finish}\n"
        )
        sys.stderr.flush()
        return {
          "content": content,
          "reasoning_content": reasoning,
          "tool_calls": tool_calls,
          "finish_reason": finish,
          "prompt_tokens": len(prompt_ids),
          "cached_tokens": cached_tok,
          "completion_tokens": len(gen),
          "decode_tps": max(1, len(gen) - 1) / t_dec,
          "prefill_tps": pf_new / t_pf,
        }
      finally:
        self.metrics.finish_req(ok=ok)


class Qwen4Engine:
  """100%-Resident Qwen4-35B-A3B (EXL3 3.17bpw) + DFlash-2 (BLK=8) + ARM64 NEON Engram + 200K Sparse QSA."""

  def __init__(self, model_dir: Path, draft_dir: Path | None, kv_mode: str, max_ctx: int, served_name: str, spec: bool = True):
    import numpy as np
    import run_qwen4 as rq

    self.np = np
    self.served_name = served_name
    self.max_ctx = max_ctx
    self.spec = spec and (draft_dir is not None and (Path(draft_dir) / "model.safetensors").exists())
    self.lock = threading.Lock()
    self.metrics = Metrics()

    r = rq.Qwen4Runner(
      model_dir=model_dir,
      dflash_dir=draft_dir if self.spec else None,
      kv_mode=kv_mode,
      max_ctx=max_ctx,
      ngram_cache_mb=2048,
      prefill_chunk=128,
    )
    self.r = r

    # Bit-exact 2-slot GPU-to-GPU VRAM prefix cache (snap_last + snap_sys, aligned to 4-token QSA blocks!):
    # Snapshots PLE+30xGDN recurrent state (63.1 MiB) + 10x QSA recent/idx_ring (7.5 MiB) + 5x DF2 SWA (5.0 MiB) = 75.6 MiB/slot!
    self._df2_ring_bytes = rq.align256(r.DF2_SWA * r.DF2_KVH * r.DF2_HD * 2) if r.has_df2 else 0
    self._snap_bytes = (
      r.state_zero_bytes
      + 10 * (2 * r.qsa_rc_bytes + r.qsa_ir_bytes)
      + (5 * 2 * self._df2_ring_bytes if r.has_df2 else 0)
    )
    def _alloc_snap():
      return {
        "buf": r.ctx.malloc(self._snap_bytes),
        "ids": [],
        "hist": (248044, 248044),
      }
    self.snap_last = _alloc_snap()
    self.snap_sys = _alloc_snap()
    self.global_ids = []

    # Pre-instantiate hot CUDA graphs before opening HTTP port
    r._get_graph("m1")
    r._get_graph(("pf", 128, False, False))
    r._get_graph(("pf", 128, self.spec, False))
    r._get_graph(("pf", 16, self.spec, False))
    if self.spec:
      r._get_graph("verify8")
      r._get_graph("commit_draft")

    w = self.handle_chat({"messages": [{"role": "user", "content": "Say OK."}], "enable_thinking": False, "max_tokens": 16})
    print(f"[Qwen4-35B] Warmup OK: {w['content']!r} ({w['decode_tps']:.1f} tok/s) | snap={2*self._snap_bytes/1048576:.1f} MiB", flush=True)
    self.metrics = Metrics()
    self.snap_last["ids"] = []
    self.snap_sys["ids"] = []
    self.global_ids = []

  def _snap_pairs(self, slot: dict, saving: bool) -> list:
    r = self.r
    buf = slot["buf"]
    pairs = []
    off = 0
    def add(vram_va: int, nbytes: int):
      nonlocal off
      if saving:
        pairs.append((buf + off, vram_va, nbytes))
      else:
        pairs.append((vram_va, buf + off, nbytes))
      off += nbytes

    add(r.d_kv_state, r.state_zero_bytes)
    for q in range(10):
      kv = r.qsa_kv[q]
      add(kv["kr"], r.qsa_rc_bytes)
      add(kv["vr"], r.qsa_rc_bytes)
      add(kv["ir"], r.qsa_ir_bytes)
    if r.has_df2:
      for l in range(r.DF2_NL):
        dl = r.df2["layers"][l]
        add(dl["k_ring"], self._df2_ring_bytes)
        add(dl["v_ring"], self._df2_ring_bytes)
    return pairs

  def _save_snap(self, slot: dict, ids: list):
    assert len(ids) % 4 == 0
    _d2d_batch(self.r.ctx, self._snap_pairs(slot, saving=True))
    slot["ids"] = list(ids)
    slot["hist"] = self.r.host.get_hist(0)

  def _restore_snap(self, slot: dict):
    _d2d_batch(self.r.ctx, self._snap_pairs(slot, saving=False))
    h0, h1 = slot["hist"]
    self.r.host.set_hist(0, h0, h1)
    self.r.pos = len(slot["ids"])
    self.r.df2_ctx_len = self.r.pos

  def _prefill_cached(self, prompt_ids: list, cancel_ev=None, sys_snap_pos=None):
    """Bit-exact prefix-cached chunked prefill (M=128/64/16/1) with cancellation & 4-tok-aligned snapshots."""
    r, np = self.r, self.np
    n = len(prompt_ids)
    t_pf0 = time.perf_counter()

    best_snap = None
    best_len = 0
    for snap in (self.snap_last, self.snap_sys):
      s_ids = snap["ids"]
      L = len(s_ids)
      # Must leave >= 1 token to compute anchor logit (L < n), and 4-tok blocks [0..L-1] intact!
      if L <= best_len or L >= n:
        continue
      if len(self.global_ids) >= L and self.global_ids[:L] == s_ids and prompt_ids[:L] == s_ids:
        best_snap = snap
        best_len = L

    if best_snap is not None:
      self._restore_snap(best_snap)
      pos = best_len
      self.global_ids = self.global_ids[:pos]
    else:
      r.reset_state()
      pos = 0
      self.global_ids = []

    computed_pf = n - pos
    arr = np.asarray(prompt_ids, dtype=np.int32)
    C = r.prefill_chunk
    df2_start = max(0, n - r.DF2_SWA)

    # Align snapshot targets strictly to multiples of 4 (immutable 4-token QSA blocks!)
    sys_target = ((sys_snap_pos // 4) * 4) if (sys_snap_pos is not None and sys_snap_pos >= 64) else None
    need_sys_snap = (
      sys_target is not None
      and pos < sys_target < n
      and not (len(self.snap_sys["ids"]) == sys_target and self.snap_sys["ids"] == prompt_ids[:sys_target]
               and len(self.global_ids) >= sys_target and self.global_ids[:sys_target] == self.snap_sys["ids"])
    )
    last_target = ((n - 1) // 4) * 4  # strictly < n and multiple of 4!
    need_last_snap = (last_target >= 16 and last_target > pos)

    while pos < n:
      if cancel_ev is not None and cancel_ev.is_set():
        return None
      # Cap chunk so we land cleanly on sys_target or last_target when needed
      next_stop = n
      if need_sys_snap and pos < sys_target < next_stop:
        next_stop = sys_target
      if need_last_snap and pos < last_target < next_stop:
        next_stop = last_target
      rem = next_stop - pos
      if rem >= C:
        m = C
      elif rem >= 64 and C > 64:
        m = 64
      elif rem >= 16:
        m = 16
      else:
        m = 1
      is_last = (pos + m == n)
      do_df2 = self.spec and (
        (pos + m > df2_start)
        or (need_sys_snap and pos < sys_target and pos + m > sys_target - r.DF2_SWA)
        or (need_last_snap and pos < last_target and pos + m > last_target - r.DF2_SWA)
      )
      sub = arr[pos:pos + m]
      if m == 1 and is_last:
        g = r._get_graph("m1")
      else:
        g = r._get_graph(("pf", m, do_df2, is_last))

      if m <= 32:
        r.host.prepare_step(0, sub, m, r._h_ep[:m], r._h_ep[m:2 * m])
        r._launch_chained_sync(
          [(r.s["emb_ple"], 2 * m * r.H * 2), (r.d_state, 16)],
          [memoryview(r._h_ep[:2 * m]).cast("B"), struct.pack("<iiii", pos, pos, m, 0)],
          g,
        )
      else:
        r._upload_emb_ple(sub, m)
        r._set_state(pos, df2_ctx_pos=pos, n_acc=m)
        r.ctx.graph_launch(g)
        r.ctx.synchronize()

      self.global_ids.extend(prompt_ids[pos:pos + m])
      pos += m
      r.pos = pos
      if do_df2:
        r.df2_ctx_len = pos
      if need_sys_snap and pos == sys_target:
        self._save_snap(self.snap_sys, prompt_ids[:sys_target])
        need_sys_snap = False
      if need_last_snap and pos == last_target:
        self._save_snap(self.snap_last, prompt_ids[:last_target])
        need_last_snap = False

    anchor = int(r._read_out_ids(1)[0])
    t_pf = max(1e-6, time.perf_counter() - t_pf0)
    return anchor, best_len, computed_pf, t_pf

  def _run_tokens(self, prompt_ids: list, max_new: int, on_batch=None, cancel_ev=None, sys_snap_pos=None):
    r, np = self.r, self.np
    n = len(prompt_ids)
    pf_res = self._prefill_cached(prompt_ids, cancel_ev=cancel_ev, sys_snap_pos=sys_snap_pos)
    if pf_res is None:
      return None
    anchor, cached_tok, computed_pf, t_pf = pf_res
    self.metrics.add_prefill(n, t_pf, computed_toks=computed_pf)

    gen = [anchor]
    self.metrics.add_gen(1)
    if on_batch and anchor not in r.STOP_IDS:
      on_batch([anchor])
    if anchor in r.STOP_IDS or max_new <= 1:
      return gen, n, cached_tok, t_pf, 1e-6

    t_dec0 = time.perf_counter()
    if self.spec:
      drafts = r._df2_draft_only(anchor, commit_n_acc=0, commit_pos=r.pos)
      g_ver = r._get_graph("verify8")
      g_cd = r._get_graph("commit_draft")
      blk_toks = np.empty(8, dtype=np.int32)
      while len(gen) < max_new:
        if cancel_ev is not None and cancel_ev.is_set():
          break
        blk_toks[0] = anchor
        blk_toks[1:] = drafts
        r.host.prepare_step(0, blk_toks, 0, r._h_ep[:8], r._h_ep[8:16])
        old_pos = r.pos
        r._launch_chained_sync(
          [(r.s["emb_ple"], 16 * r.H * 2), (r.d_state, 16)],
          [memoryview(r._h_ep[:16]).cast("B"), struct.pack("<iiii", old_pos, old_pos, 0, 0)],
          g_ver,
        )
        ver_ids = r._read_out_ids(8)
        n_acc = 1
        hit_eos = False
        for k in range(7):
          if ver_ids[k] == int(drafts[k]):
            n_acc += 1
            if ver_ids[k] in r.STOP_IDS:
              hit_eos = True
              break
          else:
            break
        bonus = int(ver_ids[n_acc - 1])
        r.host.commit_slot(0, blk_toks, n_acc)
        r.pos += n_acc
        r.df2_ctx_len = r.pos
        self.global_ids.extend(int(blk_toks[k]) for k in range(n_acc))

        emitted = []
        for k in range(n_acc - 1):
          tok = int(drafts[k])
          gen.append(tok)
          self.metrics.add_gen(1)
          if tok in r.STOP_IDS:
            hit_eos = True
            break
          emitted.append(tok)
          if len(gen) >= max_new:
            break
        if not hit_eos and len(gen) < max_new:
          gen.append(bonus)
          self.metrics.add_gen(1)
          if bonus in r.STOP_IDS:
            hit_eos = True
          else:
            emitted.append(bonus)
        if on_batch and emitted:
          on_batch(emitted)

        if hit_eos or len(gen) >= max_new or (cancel_ev is not None and cancel_ev.is_set()):
          r._set_state(r.pos, df2_ctx_pos=old_pos, n_acc=n_acc)
          r.ctx.graph_launch(g_cd)
          r.ctx.synchronize()
          break
        anchor = bonus
        drafts = r._df2_draft_only(anchor, commit_n_acc=n_acc, commit_pos=old_pos)
    else:
      nxt = anchor
      while len(gen) < max_new and nxt not in r.STOP_IDS:
        if cancel_ev is not None and cancel_ev.is_set():
          break
        nxt = r.step_m1(nxt)
        self.global_ids.append(nxt)
        gen.append(nxt)
        self.metrics.add_gen(1)
        if on_batch and nxt not in r.STOP_IDS:
          on_batch([nxt])

    t_dec = max(1e-6, time.perf_counter() - t_dec0)
    return gen, n, cached_tok, t_pf, t_dec

  def handle_chat(self, req: dict, send_chunk=None, cancel_ev=None, already_queued: bool = False):
    messages = req.get("messages") or []
    tools = req.get("tools")
    effort = req.get("reasoning_effort")
    chat_kwargs = req.get("chat_template_kwargs") or {}
    enable_thinking = req.get("enable_thinking", chat_kwargs.get("enable_thinking", None))
    max_tok = int(req.get("max_tokens") or req.get("max_completion_tokens") or 4096)
    max_tok = max(1, min(max_tok, 65536))

    prompt, started_in_think = format_qwen4_prompt(messages, tools=tools, reasoning_effort=effort, enable_thinking=enable_thinking)
    prompt_ids = self.r.tok.encode(prompt, add_special_tokens=False).ids
    if len(prompt_ids) + 16 > self.max_ctx:
      raise ValueError(f"Prompt length {len(prompt_ids)} exceeds max_ctx {self.max_ctx}")

    # Find end of system prompt (last <|im_end|> before first user message) for multi-session prefix cache
    sys_snap_pos = None
    try:
      u_idx = prompt.find("<|im_start|>user\n")
      if u_idx > 0:
        sp_ids = self.r.tok.encode(prompt[:u_idx], add_special_tokens=False).ids
        if 64 <= len(sp_ids) < len(prompt_ids):
          sys_snap_pos = len(sp_ids)
    except Exception:
      pass

    if not already_queued:
      self.metrics.start_req()
    ok = False
    with self.lock:
      self.metrics.begin_gpu(was_queued=True)
      try:
        if send_chunk is None:
          out = self._run_tokens(prompt_ids, max_tok, cancel_ev=cancel_ev, sys_snap_pos=sys_snap_pos)
          if out is None:
            return {"cancelled": True}
          gen, n_pf, cached_tok, t_pf, t_dec = out
          raw = self.r.tok.decode(gen, skip_special_tokens=False)
          content, reasoning, tool_calls = parse_qwen4_output(raw, started_in_think=started_in_think, tools=tools)
          finish = "tool_calls" if tool_calls else ("length" if len(gen) >= max_tok and gen[-1] not in self.r.STOP_IDS else "stop")
          ok = True
          pf_new = n_pf - cached_tok
          sys.stderr.write(
            f"[qwen4] prompt={n_pf} cached={cached_tok} pf={pf_new} ({t_pf:.2f}s, {pf_new/t_pf:.0f} t/s) "
            f"gen={len(gen)} ({max(1, len(gen)-1)/t_dec:.1f} t/s) finish={finish}\n"
          )
          sys.stderr.flush()
          return {
            "content": content,
            "reasoning_content": reasoning,
            "tool_calls": tool_calls,
            "finish_reason": finish,
            "prompt_tokens": n_pf,
            "cached_tokens": cached_tok,
            "completion_tokens": len(gen),
            "decode_tps": max(1, len(gen) - 1) / t_dec,
            "prefill_tps": pf_new / t_pf,
          }

        # Streaming state machine: separate <think>...</think> reasoning, <tool_call>...</tool_call>, and content
        acc_ids = []
        st = {"pos": 0, "in_think": started_in_think, "in_tool": False, "buf": "", "tool_buf": "", "tool_calls": []}

        def on_batch(new_ids):
          acc_ids.extend(new_ids)
          full = self.r.tok.decode(acc_ids, skip_special_tokens=False)
          # Never emit incomplete UTF-8 or partial control tag ("<...")
          cut = len(full)
          if full.endswith("\ufffd"):
            cut = full.rfind("\ufffd")
          lt = full.rfind("<", max(st["pos"], cut - 24), cut)
          if lt >= st["pos"] and ">" not in full[lt:cut]:
            cut = lt
          delta = full[st["pos"]:cut]
          if not delta:
            return
          st["pos"] = cut
          buf = st["buf"] + delta
          st["buf"] = ""
          while buf:
            if st["in_think"]:
              ti = buf.find("</think>")
              if ti < 0:
                send_chunk({"reasoning_content": buf})
                buf = ""
                break
              if ti > 0:
                send_chunk({"reasoning_content": buf[:ti]})
              st["in_think"] = False
              buf = buf[ti + len("</think>"):].lstrip("\n")
            elif st["in_tool"]:
              ei = buf.find("</tool_call>")
              if ei < 0:
                st["tool_buf"] += buf
                buf = ""
                break
              st["tool_buf"] += buf[:ei + len("</tool_call>")]
              _, calls = _qw4_parse_tool_calls(st["tool_buf"], tools=tools)
              st["tool_calls"].extend(calls)
              st["tool_buf"] = ""
              st["in_tool"] = False
              buf = buf[ei + len("</tool_call>"):]
            else:
              tci = buf.find("<tool_call>")
              if tci < 0:
                clean = buf.replace("<|im_end|>", "").replace("<|endoftext|>", "")
                if clean:
                  send_chunk({"content": clean})
                buf = ""
                break
              if tci > 0:
                clean = buf[:tci].replace("<|im_end|>", "").replace("<|endoftext|>", "")
                if clean:
                  send_chunk({"content": clean})
              st["in_tool"] = True
              st["tool_buf"] = "<tool_call>"
              buf = buf[tci + len("<tool_call>"):]

        out = self._run_tokens(prompt_ids, max_tok, on_batch=on_batch, cancel_ev=cancel_ev, sys_snap_pos=sys_snap_pos)
        if out is None:
          sys.stderr.write(f"[qwen4] cancelled during prefill (prompt={len(prompt_ids)})\n")
          sys.stderr.flush()
          return {"cancelled": True}
        gen, n_pf, cached_tok, t_pf, t_dec = out
        if cancel_ev is not None and cancel_ev.is_set():
          sys.stderr.write(f"[qwen4] cancelled during decode (prompt={n_pf}, cached={cached_tok}, gen={len(gen)})\n")
          sys.stderr.flush()
          return {"cancelled": True}
        if st["buf"]:
          if st["in_think"]:
            send_chunk({"reasoning_content": st["buf"]})
          else:
            clean = st["buf"].replace("<|im_end|>", "").replace("<|endoftext|>", "")
            if clean:
              send_chunk({"content": clean})
        if st["tool_buf"]:
          _, calls = _qw4_parse_tool_calls(st["tool_buf"], tools=tools)
          st["tool_calls"].extend(calls)
        if st["tool_calls"]:
          for ti, tc in enumerate(st["tool_calls"]):
            send_chunk({"tool_calls": [{"index": ti, **tc}]})
        finish = "tool_calls" if st["tool_calls"] else ("length" if len(gen) >= max_tok and gen[-1] not in self.r.STOP_IDS else "stop")
        ok = True
        pf_new = n_pf - cached_tok
        sys.stderr.write(
          f"[qwen4] prompt={n_pf} cached={cached_tok} pf={pf_new} ({t_pf:.2f}s, {pf_new/t_pf:.0f} t/s) "
          f"gen={len(gen)} ({max(1, len(gen)-1)/t_dec:.1f} t/s) finish={finish}\n"
        )
        sys.stderr.flush()
        return {
          "finish_reason": finish,
          "prompt_tokens": n_pf,
          "cached_tokens": cached_tok,
          "completion_tokens": len(gen),
          "decode_tps": max(1, len(gen) - 1) / t_dec,
          "prefill_tps": pf_new / t_pf,
        }
      finally:
        self.metrics.finish_req(ok=ok)


class Cascade3Engine:
  """100%-Resident NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (EXL3 SC-3.0bpw-H5) + Causal DFlash-2 (EXL3 8.0bpw, BLK=8)
  + Full 1,048,576 (1M) Native Context Q4 Paged Hadamard-32 NoPE KV + 2-slot 32-token GPU-to-GPU prefix cache."""

  def __init__(self, model_dir: Path, draft_dir: Path | None, kv_mode: str, max_ctx: int, served_name: str, spec: bool = True):
    import numpy as np
    import run_cascade3 as rc

    self.np = np
    self.served_name = served_name
    self.max_ctx = max_ctx
    self.spec = spec and (draft_dir is not None and (Path(draft_dir) / "model.safetensors").exists())
    self.lock = threading.Lock()
    self.metrics = Metrics()

    r = rc.Cascade3Runner(
      model_dir=model_dir,
      dflash_dir=draft_dir if self.spec else None,
      kv_mode=kv_mode,
      max_ctx=max_ctx,
      prefill_chunk=128,
      use_dflash=self.spec,
      dyn_tau=0.35,
      use_gemv=True,
    )
    self.r = r

    # Bit-exact 2-slot GPU-to-GPU VRAM prefix cache (aligned to 32-token KV pages!):
    # Snapshots 23x Mamba-2 conv+SSM state (47.7 MiB) + 5x DFlash-2 SWA-2048 rings (10.0 MiB) = 57.7 MiB/slot!
    # 6 NoPE attention layers' 32-tok pages [0..L/32-1] & sinks [0..31] are never overwritten by pos >= L!
    self._df2_ring_bytes = rc.align256(r.DF2_SWA * r.DF2_NKV * r.DF2_HD * 2) if r.has_df2 else 0
    self._snap_bytes = r.state_zero_bytes + (r.DF2_NL * 2 * self._df2_ring_bytes if r.has_df2 else 0)
    self.snap_last = {"buf": r.ctx.malloc(self._snap_bytes), "ids": []}
    self.snap_sys  = {"buf": r.ctx.malloc(self._snap_bytes), "ids": []}
    self.global_ids = []

    # Pre-instantiate hot CUDA graphs before opening HTTP port
    r._get_graph("m1_base")
    r._get_graph("m1")
    for m in (128, 64, 16, 1):
      r._get_graph(("pf", m, False, False))
      if self.spec:
        r._get_graph(("pf", m, True, False))
        r._get_graph(("pf", m, True, True))
    if self.spec:
      r._get_graph("commit_draft")
      for vm in range(2, 9):
        r._get_graph(("vcd", vm))

    w = self.handle_chat({"messages": [{"role": "user", "content": "Say OK."}], "enable_thinking": False, "max_tokens": 16})
    print(f"[Cascade3] Warmup OK: {w['content']!r} ({w['decode_tps']:.1f} tok/s) | snap={2*self._snap_bytes/1048576:.1f} MiB", flush=True)
    self.metrics = Metrics()
    self.snap_last["ids"] = []
    self.snap_sys["ids"] = []
    self.global_ids = []

  def _snap_pairs(self, slot: dict, saving: bool) -> list:
    r = self.r
    buf = slot["buf"]
    pairs, off = [], 0
    def add(vram_va: int, nbytes: int):
      nonlocal off
      pairs.append((buf + off, vram_va, nbytes) if saving else (vram_va, buf + off, nbytes))
      off += nbytes
    add(r.d_kv_state, r.state_zero_bytes)
    if r.has_df2:
      for l in range(r.DF2_NL):
        dl = r.df2["layers"][l]
        add(dl["k_ring"], self._df2_ring_bytes)
        add(dl["v_ring"], self._df2_ring_bytes)
    return pairs

  def _save_snap(self, slot: dict, ids: list):
    assert len(ids) >= 32 and len(ids) % 32 == 0
    _d2d_batch(self.r.ctx, self._snap_pairs(slot, saving=True))
    slot["ids"] = list(ids)

  def _restore_snap(self, slot: dict):
    _d2d_batch(self.r.ctx, self._snap_pairs(slot, saving=False))
    self.r.pos = len(slot["ids"])
    self.r.df2_ctx_len = self.r.pos

  def _prefill_cached(self, prompt_ids: list, cancel_ev=None, sys_snap_pos=None):
    """Bit-exact 32-token-page-aligned prefix-cached chunked prefill with cancellation."""
    r, np = self.r, self.np
    n = len(prompt_ids)
    t_pf0 = time.perf_counter()

    best_snap, best_len = None, 0
    for snap in (self.snap_last, self.snap_sys):
      s_ids = snap["ids"]
      L = len(s_ids)
      if L <= best_len or L >= n:
        continue
      if len(self.global_ids) >= L and self.global_ids[:L] == s_ids and prompt_ids[:L] == s_ids:
        best_snap, best_len = snap, L

    if best_snap is not None:
      self._restore_snap(best_snap)
      pos = best_len
      self.global_ids = self.global_ids[:pos]
    else:
      r.reset_state()
      pos = 0
      self.global_ids = []

    computed_pf = n - pos
    arr = np.asarray(prompt_ids, dtype=np.int32)
    C = r.prefill_chunk
    df2_start = max(0, n - r.DF2_SWA)

    sys_target = ((sys_snap_pos // 32) * 32) if (sys_snap_pos is not None and sys_snap_pos >= 64) else None
    need_sys = (
      sys_target is not None and pos < sys_target < n
      and not (len(self.snap_sys["ids"]) == sys_target and self.snap_sys["ids"] == prompt_ids[:sys_target]
               and len(self.global_ids) >= sys_target and self.global_ids[:sys_target] == self.snap_sys["ids"])
    )
    last_target = ((n - 1) // 32) * 32
    need_last = (last_target >= 32 and last_target > pos)

    while pos < n:
      if cancel_ev is not None and cancel_ev.is_set():
        return None
      next_stop = n
      if need_sys and pos < sys_target < next_stop:
        next_stop = sys_target
      if need_last and pos < last_target < next_stop:
        next_stop = last_target
      rem = next_stop - pos
      if rem >= C:
        m = C
      elif rem >= 64 and C > 64:
        m = 64
      elif rem >= 16:
        m = 16
      else:
        m = 1
      is_last = (pos + m == n)
      do_df2 = self.spec and (
        (pos + m > df2_start)
        or (need_sys and pos < sys_target and pos + m > sys_target - r.DF2_SWA)
        or (need_last and pos < last_target and pos + m > last_target - r.DF2_SWA)
      )
      tok_bytes = arr[pos:pos + m].tobytes()
      st_bytes = r._pack_state(pos, pos + m, 0, m, pos, pos + m)
      if m == 1 and is_last:
        g = r._get_graph("m1" if do_df2 else "m1_base")
      else:
        g = r._get_graph(("pf", m, do_df2, is_last))
      r._launch_fast_sync(tok_bytes, st_bytes, g)
      self.global_ids.extend(prompt_ids[pos:pos + m])
      pos += m
      r.pos = pos
      if do_df2:
        r.df2_ctx_len = pos
      if need_sys and pos == sys_target:
        self._save_snap(self.snap_sys, prompt_ids[:sys_target])
        need_sys = False
      if need_last and pos == last_target:
        self._save_snap(self.snap_last, prompt_ids[:last_target])
        need_last = False

    anchor = int(r._read_out_ids(1)[0])
    t_pf = max(1e-6, time.perf_counter() - t_pf0)
    return anchor, best_len, computed_pf, t_pf

  def handle_chat(self, req: dict, send_chunk=None, cancel_ev=None, already_queued: bool = False):
    r = self.r
    messages = req.get("messages") or []
    tools = req.get("tools")
    effort = req.get("reasoning_effort")
    chat_kwargs = req.get("chat_template_kwargs") or {}
    enable_thinking = req.get("enable_thinking", chat_kwargs.get("enable_thinking", None))
    max_tok = int(req.get("max_tokens") or req.get("max_completion_tokens") or 4096)
    max_tok = max(1, min(max_tok, 65536))

    prompt, started_in_think = format_cascade3_prompt(messages, tools=tools, reasoning_effort=effort, enable_thinking=enable_thinking)
    prompt_ids = r.tok.encode(prompt, add_special_tokens=False).ids
    if len(prompt_ids) + 16 > self.max_ctx:
      raise ValueError(f"Prompt length {len(prompt_ids)} exceeds max_ctx {self.max_ctx}")

    sys_snap_pos = None
    try:
      u_idx = prompt.find("<|im_start|>user\n")
      if u_idx > 0:
        sp_ids = r.tok.encode(prompt[:u_idx], add_special_tokens=False).ids
        if 64 <= len(sp_ids) < len(prompt_ids):
          sys_snap_pos = len(sp_ids)
    except Exception:
      pass

    if not already_queued:
      self.metrics.start_req()
    ok = False
    with self.lock:
      self.metrics.begin_gpu(was_queued=True)
      try:
        pf_res = self._prefill_cached(prompt_ids, cancel_ev=cancel_ev, sys_snap_pos=sys_snap_pos)
        if pf_res is None:
          return {"cancelled": True}
        anchor, cached_tok, computed_pf, t_pf = pf_res
        self.metrics.add_prefill(len(prompt_ids), t_pf, computed_toks=computed_pf)

        acc_ids = []
        st = {"pos": 0, "in_think": started_in_think, "in_tool": False, "buf": "", "tool_buf": "", "tool_calls": []}

        def on_batch(new_ids):
          self.metrics.add_gen(len(new_ids))
          if send_chunk is None:
            return
          acc_ids.extend(new_ids)
          full = r.tok.decode(acc_ids, skip_special_tokens=False)
          cut = len(full)
          if full.endswith("\ufffd"):
            cut = full.rfind("\ufffd")
          lt = full.rfind("<", max(st["pos"], cut - 24), cut)
          if lt >= st["pos"] and ">" not in full[lt:cut]:
            cut = lt
          delta = full[st["pos"]:cut]
          if not delta:
            return
          st["pos"] = cut
          buf = st["buf"] + delta
          st["buf"] = ""
          while buf:
            if st["in_think"]:
              ti = buf.find("</think>")
              if ti < 0:
                send_chunk({"reasoning_content": buf})
                buf = ""
                break
              if ti > 0:
                send_chunk({"reasoning_content": buf[:ti]})
              st["in_think"] = False
              buf = buf[ti + len("</think>"):].lstrip("\n")
            elif st["in_tool"]:
              ei = buf.find("</tool_call>")
              if ei < 0:
                st["tool_buf"] += buf
                buf = ""
                break
              st["tool_buf"] += buf[:ei + len("</tool_call>")]
              _, calls = _qw4_parse_tool_calls(st["tool_buf"])
              st["tool_calls"].extend(calls)
              st["tool_buf"] = ""
              st["in_tool"] = False
              buf = buf[ei + len("</tool_call>"):]
            else:
              tci = buf.find("<tool_call>")
              if tci < 0:
                clean = buf.replace("<|im_end|>", "").replace("<|endoftext|>", "")
                if clean:
                  send_chunk({"content": clean})
                buf = ""
                break
              if tci > 0:
                clean = buf[:tci].replace("<|im_end|>", "").replace("<|endoftext|>", "")
                if clean:
                  send_chunk({"content": clean})
              st["in_tool"] = True
              st["tool_buf"] = "<tool_call>"
              buf = buf[tci + len("<tool_call>"):]

        if self.spec:
          gen, stats = r.generate_dflash2(
            prompt_ids, max_new_tokens=max_tok, tau=0.35, auto_fastlane=True,
            on_batch=on_batch, cancel_ev=cancel_ev, already_prefilled_anchor=anchor, prefill_dt=t_pf,
          )
        else:
          gen, stats = r.generate_base(
            prompt_ids, max_new_tokens=max_tok,
            on_batch=on_batch, cancel_ev=cancel_ev, already_prefilled_anchor=anchor, prefill_dt=t_pf,
          )
        if stats.get("cancelled"):
          return {"cancelled": True}

        # Keep global_ids conservatively synced to committed prompt prefix (generation diverges from KV only on tail)
        self.global_ids.extend(gen[:-1])
        t_dec = max(1e-6, stats.get("decode_s", 1e-6))

        if send_chunk is not None:
          if acc_ids:
            full = r.tok.decode(acc_ids, skip_special_tokens=False)
            tail = full[st["pos"]:]
            if tail:
              if st["in_think"]:
                send_chunk({"reasoning_content": tail})
              elif st["in_tool"]:
                st["tool_buf"] += tail
              else:
                clean = tail.replace("<|im_end|>", "").replace("<|endoftext|>", "")
                if clean:
                  send_chunk({"content": clean})
          if st["tool_buf"]:
            _, calls = _qw4_parse_tool_calls(st["tool_buf"])
            st["tool_calls"].extend(calls)
          if st["tool_calls"]:
            for ti, tc in enumerate(st["tool_calls"]):
              send_chunk({"tool_calls": [{"index": ti, **tc}]})
          finish = "tool_calls" if st["tool_calls"] else ("length" if len(gen) >= max_tok and gen[-1] not in r.STOP_IDS else "stop")
          ok = True
          pf_new = len(prompt_ids) - cached_tok
          sys.stderr.write(
            f"[cascade3] prompt={len(prompt_ids)} cached={cached_tok} pf={pf_new} ({t_pf:.2f}s, {pf_new/t_pf:.0f} t/s) "
            f"gen={len(gen)} ({max(1, len(gen)-1)/t_dec:.1f} t/s) finish={finish}\n"
          )
          sys.stderr.flush()
          return {
            "finish_reason": finish,
            "prompt_tokens": len(prompt_ids),
            "cached_tokens": cached_tok,
            "completion_tokens": len(gen),
            "decode_tps": max(1, len(gen) - 1) / t_dec,
            "prefill_tps": pf_new / t_pf,
          }

        raw = r.tok.decode(gen, skip_special_tokens=False)
        content, reasoning, tool_calls = parse_qwen4_output(raw, started_in_think=started_in_think)
        finish = "tool_calls" if tool_calls else ("length" if len(gen) >= max_tok and gen[-1] not in r.STOP_IDS else "stop")
        ok = True
        pf_new = len(prompt_ids) - cached_tok
        sys.stderr.write(
          f"[cascade3] prompt={len(prompt_ids)} cached={cached_tok} pf={pf_new} ({t_pf:.2f}s, {pf_new/t_pf:.0f} t/s) "
          f"gen={len(gen)} ({max(1, len(gen)-1)/t_dec:.1f} t/s) finish={finish}\n"
        )
        sys.stderr.flush()
        return {
          "content": content,
          "reasoning_content": reasoning,
          "tool_calls": tool_calls,
          "finish_reason": finish,
          "prompt_tokens": len(prompt_ids),
          "cached_tokens": cached_tok,
          "completion_tokens": len(gen),
          "decode_tps": max(1, len(gen) - 1) / t_dec,
          "prefill_tps": pf_new / t_pf,
        }
      finally:
        self.metrics.finish_req(ok=ok)


def main():
  ap = argparse.ArgumentParser(description="RTX 5060 Ti 16GB USB4 EXL3 V3 Max OpenAI-compatible server")
  ap.add_argument("--model", required=True, choices=["muse-glimmer", "inkling-2-mini", "qwen4-35b-a3b", "cascade-3"])
  ap.add_argument("--model-dir", required=True, type=Path)
  ap.add_argument("--draft-dir", type=Path, default=None)
  ap.add_argument("--served-name", default=None)
  ap.add_argument("--kv", default="k3v2", choices=["q4", "q8", "k4v3", "k3v2", "k2v2", "hybrid"])
  ap.add_argument("--max-ctx", type=int, default=204800)
  ap.add_argument("--verify-k", type=int, default=6, help="Inkling-2-Mini MTP verify width (optimal=6)")
  ap.add_argument("--no-spec", action="store_true", help="Disable speculative decoding")
  ap.add_argument("--host", default="127.0.0.1")
  ap.add_argument("--port", type=int, default=8080)
  args = ap.parse_args()

  _patch_cubin_paths(CUBINS)

  served = args.served_name or args.model
  if args.model == "muse-glimmer":
    assert args.draft_dir is not None, "--draft-dir is required for muse-glimmer DFlash-2"
    engine = MuseEngine(args.model_dir, args.draft_dir, args.kv, args.max_ctx, served, spec=not args.no_spec)
  elif args.model == "qwen4-35b-a3b":
    engine = Qwen4Engine(args.model_dir, args.draft_dir, args.kv, args.max_ctx, served, spec=not args.no_spec)
  elif args.model == "cascade-3":
    engine = Cascade3Engine(args.model_dir, args.draft_dir, args.kv, args.max_ctx, served, spec=not args.no_spec)
  else:
    engine = InklingEngine(args.model_dir, args.kv, args.max_ctx, served, verify_k=args.verify_k, spec=not args.no_spec)

  # Dedicated main-thread GPU job queue: all libusb/ASM2464/tgcu calls execute strictly
  # on the main thread that initialized the GPU context, while HTTP handlers serve concurrently.
  job_q = queue.Queue()
  stop_ev = threading.Event()

  def is_sock_closed(conn) -> bool:
    try:
      r, _, _ = select.select([conn], [], [], 0)
      if r:
        if not conn.recv(1, socket.MSG_PEEK):
          return True
    except OSError:
      return True
    return False

  class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *a):
      sys.stderr.write(f"[{time.strftime('%H:%M:%S')}] {self.address_string()} {fmt % a}\n")
      sys.stderr.flush()

    def _cors(self):
      self.send_header("Access-Control-Allow-Origin", "*")
      self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
      self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def _send(self, code, obj):
      body = json.dumps(obj).encode()
      try:
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if self.close_connection:
          self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()
      except (BrokenPipeError, ConnectionResetError, OSError):
        pass

    def _send_text(self, code, text, ctype="text/plain; version=0.0.4; charset=utf-8"):
      body = text.encode()
      try:
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if self.close_connection:
          self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()
      except (BrokenPipeError, ConnectionResetError, OSError):
        pass

    def do_OPTIONS(self):
      self.close_connection = True
      self.send_response(204)
      self._cors()
      self.send_header("Content-Length", "0")
      self.send_header("Connection", "close")
      self.end_headers()

    def do_GET(self):
      self.close_connection = True
      path = self.path.split("?", 1)[0]
      if path in ("/health", "/v1/health"):
        return self._send(200, {"status": "ok", "model": served})
      if path == "/metrics":
        return self._send_text(200, engine.metrics.render(served))
      if path == "/v1/models":
        return self._send(200, {
          "object": "list",
          "data": [{
            "id": served,
            "object": "model",
            "created": int(START_TIME),
            "owned_by": "sybil-solutions",
            "max_model_len": args.max_ctx,
          }],
        })
      self._send(404, {"error": "not found"})

    def _read_body(self) -> bytes:
      te = (self.headers.get("Transfer-Encoding") or "").lower()
      if "chunked" in te:
        out = bytearray()
        while True:
          line = self.rfile.readline()
          if not line:
            break
          sz = int(line.split(b";", 1)[0].strip(), 16)
          if sz == 0:
            while True:
              tr = self.rfile.readline()
              if not tr or tr in (b"\r\n", b"\n"):
                break
            break
          out.extend(self.rfile.read(sz))
          self.rfile.read(2)
        return bytes(out)
      n = int(self.headers.get("Content-Length", "0"))
      return self.rfile.read(n) if n > 0 else b""

    def do_POST(self):
      self.close_connection = True
      path = self.path.split("?", 1)[0]
      raw_body = self._read_body()
      if path in ("/tokenize", "/v1/tokenize", "/v1/token/encode"):
        try:
          req = json.loads(raw_body.decode()) if raw_body else {}
        except Exception as e:
          return self._send(400, {"error": {"message": f"Invalid JSON: {e}", "type": "invalid_request_error"}})
        text = req.get("text")
        if text is None:
          text = req.get("prompt")
        if text is None:
          text = req.get("content", "")
        if not isinstance(text, str):
          return self._send(400, {"error": {"message": "text/prompt/content must be a string", "type": "invalid_request_error"}})
        tok = getattr(engine, "tok", None) or getattr(getattr(engine, "r", None), "tok", None) or getattr(getattr(engine, "tgt", None), "tok", None)
        if tok is None:
          return self._send(500, {"error": {"message": "tokenizer unavailable", "type": "server_error"}})
        enc = tok.encode(text, add_special_tokens=False)
        ids = enc.ids if hasattr(enc, "ids") else list(enc)
        return self._send(200, {"tokens": ids, "count": len(ids), "length": len(ids)})
      if path != "/v1/chat/completions":
        return self._send(404, {"error": "not found"})
      try:
        req = json.loads(raw_body.decode()) if raw_body else {}
      except Exception as e:
        return self._send(400, {"error": {"message": f"Invalid JSON: {e}", "type": "invalid_request_error"}})
      if not isinstance(req, dict) or not isinstance(req.get("messages"), list) or not req["messages"]:
        return self._send(400, {"error": {"message": "messages must be a non-empty list", "type": "invalid_request_error"}})

      cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
      now = int(time.time())
      cancel_ev = threading.Event()
      done = threading.Event()
      box = {}

      try:
        if req.get("stream"):
          self.send_response(200)
          self._cors()
          self.send_header("Content-Type", "text/event-stream")
          self.send_header("Cache-Control", "no-cache")
          self.send_header("X-Accel-Buffering", "no")
          self.send_header("Connection", "close")
          self.end_headers()

          wlock = threading.Lock()
          st_sse = {"last_write": time.monotonic(), "last_data": time.monotonic(), "got_token": False}

          def write_sse(payload: bytes, is_data: bool = False) -> bool:
            if cancel_ev.is_set():
              return False
            with wlock:
              if cancel_ev.is_set():
                return False
              try:
                self.wfile.write(payload)
                self.wfile.flush()
                t_now = time.monotonic()
                st_sse["last_write"] = t_now
                if is_data:
                  st_sse["last_data"] = t_now
                return True
              except (BrokenPipeError, ConnectionResetError, OSError):
                cancel_ev.set()
                return False

          # Emit initial OpenAI assistant-role chunk immediately so clients waiting for the
          # first SSE event never time out while queued or prefilling a long prompt.
          init_chunk = {
            "id": cid, "object": "chat.completion.chunk", "created": now, "model": served,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
          }
          if not write_sse(f"data: {json.dumps(init_chunk)}\n\n".encode(), is_data=True):
            return

          def emit(delta: dict):
            st_sse["got_token"] = True
            chunk = {
              "id": cid, "object": "chat.completion.chunk", "created": now, "model": served,
              "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
            write_sse(f"data: {json.dumps(chunk)}\n\n".encode(), is_data=True)

          engine.metrics.enqueue()
          job_q.put((req, emit, cancel_ev, done, box))

          # Keep SSE alive during queue wait & long prefills, and detect client disconnect fast
          while not done.wait(timeout=3.0):
            if cancel_ev.is_set() or is_sock_closed(self.connection):
              cancel_ev.set()
              break
            t_now = time.monotonic()
            if not st_sse["got_token"] and (t_now - st_sse["last_data"]) >= 12.0:
              hb = {
                "id": cid, "object": "chat.completion.chunk", "created": now, "model": served,
                "choices": [{"index": 0, "delta": {}, "finish_reason": None}],
              }
              if not write_sse(f"data: {json.dumps(hb)}\n\n".encode(), is_data=True):
                break
            elif (t_now - st_sse["last_write"]) >= 5.0:
              if not write_sse(b": keepalive\n\n"):
                break

          if cancel_ev.is_set():
            return
          if "err" in box:
            err = box["err"]
            err_chunk = {"error": {"message": str(err), "type": "server_error"}}
            write_sse(f"data: {json.dumps(err_chunk)}\n\n".encode(), is_data=True)
            write_sse(b"data: [DONE]\n\n")
            return
          res = box["res"]
          if res.get("cancelled"):
            return
          end_chunk = {
            "id": cid, "object": "chat.completion.chunk", "created": now, "model": served,
            "choices": [{"index": 0, "delta": {}, "finish_reason": res["finish_reason"]}],
          }
          write_sse(f"data: {json.dumps(end_chunk)}\n\n".encode(), is_data=True)
          if (req.get("stream_options") or {}).get("include_usage"):
            u_chunk = {
              "id": cid, "object": "chat.completion.chunk", "created": now, "model": served,
              "choices": [],
              "usage": {
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
                "prompt_tokens_details": {"cached_tokens": res.get("cached_tokens", 0)},
              },
            }
            write_sse(f"data: {json.dumps(u_chunk)}\n\n".encode(), is_data=True)
          write_sse(b"data: [DONE]\n\n")
          return

        engine.metrics.enqueue()
        job_q.put((req, None, cancel_ev, done, box))
        while not done.wait(timeout=2.0):
          if is_sock_closed(self.connection):
            cancel_ev.set()
            break
        if cancel_ev.is_set():
          return
        if "err" in box:
          raise box["err"]
        res = box["res"]
        if res.get("cancelled"):
          return
        msg = {"role": "assistant", "content": res["content"]}
        if res.get("reasoning_content"):
          msg["reasoning_content"] = res["reasoning_content"]
        if res.get("tool_calls"):
          msg["tool_calls"] = res["tool_calls"]
        self._send(200, {
          "id": cid,
          "object": "chat.completion",
          "created": now,
          "model": served,
          "choices": [{"index": 0, "message": msg, "finish_reason": res["finish_reason"]}],
          "usage": {
            "prompt_tokens": res["prompt_tokens"],
            "completion_tokens": res["completion_tokens"],
            "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
            "prompt_tokens_details": {"cached_tokens": res.get("cached_tokens", 0)},
            "decode_tps": round(res["decode_tps"], 2),
            "prefill_tps": round(res["prefill_tps"], 1),
          },
        })
      except (BrokenPipeError, ConnectionResetError):
        cancel_ev.set()
      except ValueError as e:
        self._send(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
      except Exception as e:
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        self._send(500, {"error": {"message": str(e), "type": "server_error"}})

  srv = ThreadingHTTPServer((args.host, args.port), Handler)
  srv.daemon_threads = True

  def _sig(*_):
    stop_ev.set()
    job_q.put(None)

  signal.signal(signal.SIGTERM, _sig)
  signal.signal(signal.SIGINT, _sig)

  http_thr = threading.Thread(target=srv.serve_forever, daemon=True)
  http_thr.start()
  print(f"[rtx5060ti-exl3-usb] Serving {served} on http://{args.host}:{args.port}/v1 (ctx={args.max_ctx}, kv={args.kv}, spec={not args.no_spec})", flush=True)

  while not stop_ev.is_set():
    item = job_q.get()
    if item is None:
      break
    req, send_chunk, cancel_ev, done, box = item
    if cancel_ev.is_set():
      engine.metrics.cancel_waiting()
      done.set()
      continue
    try:
      box["res"] = engine.handle_chat(req, send_chunk=send_chunk, cancel_ev=cancel_ev, already_queued=True)
    except Exception as e:
      box["err"] = e
    finally:
      done.set()
  srv.shutdown()


if __name__ == "__main__":
  main()
