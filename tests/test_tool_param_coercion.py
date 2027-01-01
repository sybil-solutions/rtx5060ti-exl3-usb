"""Tests for schema-aware XML tool parameter coercion in serve_5060ti.py."""
import importlib.util
import json
import os
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("serve_5060ti", os.path.join(_HERE, "..", "serve_5060ti.py"))
serve = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(serve)


def tools_for(props):
    return [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": props}}}]


def call(params, tools=None):
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
    text = f"<tool_call>\n<function=f>\n{body}</function>\n</tool_call>"
    _, _, calls = serve.parse_qwen4_output(text, started_in_think=False, tools=tools)
    return json.loads(calls[0]["function"]["arguments"])


class ParamTypeTests(unittest.TestCase):
    def test_union_types_are_recorded(self):
        m = serve._qw4_tool_param_types(tools_for({
            "a": {"type": ["integer", "null"]},
            "b": {"type": ["null", "string"]},
            "c": {"type": "boolean"},
            "d": {"type": "null"},
        }))
        self.assertEqual(m["f"]["a"], ("integer", True))
        self.assertEqual(m["f"]["b"], ("string", True))
        self.assertEqual(m["f"]["c"], ("boolean", False))
        self.assertEqual(m["f"]["d"], (None, True))

    def test_nullable_union_coerces_value_and_null(self):
        t = tools_for({
            "i": {"type": ["integer", "null"]},
            "n": {"type": ["integer", "null"]},
            "b": {"type": ["boolean", "null"]},
            "s": {"type": ["string", "null"]},
        })
        got = call({"i": "42", "n": "null", "b": "True", "s": "1015"}, t)
        self.assertEqual(got, {"i": 42, "n": None, "b": True, "s": "1015"})

    def test_typed_scalars(self):
        t = tools_for({"gpu_index": {"type": "integer"}, "include_ram": {"type": "boolean"}, "acct": {"type": "string"}})
        self.assertEqual(call({"gpu_index": "1", "include_ram": "False", "acct": "0107"}, t),
                         {"gpu_index": 1, "include_ram": False, "acct": "0107"})

    def test_object_requires_dict(self):
        t = tools_for({"o": {"type": "object"}})
        self.assertEqual(call({"o": '{"a": 1}'}, t), {"o": {"a": 1}})
        self.assertEqual(call({"o": "123"}, t), {"o": "123"})
        self.assertEqual(call({"o": "[1, 2]"}, t), {"o": "[1, 2]"})
        self.assertEqual(call({"o": '"text"'}, t), {"o": '"text"'})

    def test_array_requires_list(self):
        t = tools_for({"a": {"type": "array"}})
        self.assertEqual(call({"a": "[1, 2]"}, t), {"a": [1, 2]})
        self.assertEqual(call({"a": '{"a": 1}'}, t), {"a": '{"a": 1}'})
        self.assertEqual(call({"a": "123"}, t), {"a": "123"})

    def test_nullable_object_and_array(self):
        t = tools_for({"o": {"type": ["object", "null"]}, "a": {"type": ["array", "null"]}})
        self.assertEqual(call({"o": "null", "a": "[3]"}, t), {"o": None, "a": [3]})
        self.assertEqual(call({"o": "7"}, t), {"o": "7"})

    def test_untyped_fallback(self):
        got = call({"z": "0107", "n": "-42", "f": "3.14", "b": "False", "nul": "null", "l": "[1, 2, 3]"})
        self.assertEqual(got, {"z": "0107", "n": -42, "f": 3.14, "b": False, "nul": None, "l": [1, 2, 3]})


if __name__ == "__main__":
    unittest.main()
