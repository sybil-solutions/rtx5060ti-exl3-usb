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


class UnionCoercionTests(unittest.TestCase):
    def check_values(self, schema, conversions, unchanged=(), **definitions):
        tools = tools_for({"x": schema})
        tools[0]["function"]["parameters"].update(definitions)
        for raw, expected in [*conversions.items(), *((v, v) for v in unchanged)]:
            with self.subTest(schema=schema, raw=raw):
                value = call({"x": raw}, tools)["x"]
                self.assertIs(type(value), type(expected))
                self.assertEqual(value, expected)

    def test_nullable_strings(self):
        for schema in ({"type": ["string", "null"]},
                       {"anyOf": [{"type": "string"}, {"type": "null"}]}):
            self.check_values(schema, {"null": None, " NULL ": None},
                              ["1015", "true", "false", "3.14", '{"a":1}', "[1,2]", "", "None", " 42 "])

    def test_string_integer(self):
        for schema in ({"type": ["string", "integer"]},
                       {"anyOf": [{"type": "string"}, {"type": "integer"}]},
                       {"oneOf": [{"type": "integer"}, {"type": "string"}]}):
            self.check_values(schema, {"42": 42, " -7 ": -7, "1": 1, "0": 0},
                              ["true", "false", "3.14", "1e2", '{"a":1}', "[1,2]", "null", "0107", "abc"])

    def test_integer_boolean(self):
        self.check_values({"type": ["integer", "boolean"]},
                          {"42": 42, "1": 1, "0": 0, "true": True, " False ": False},
                          ["3.14", '{"a":1}', "[1,2]", "null"])
        self.check_values({"type": ["boolean", "integer", "null"]},
                          {"1": 1, "false": False, "null": None}, ["3.14", "[1]"])

    def test_nullable_integer(self):
        self.check_values({"anyOf": [{"type": "integer"}, {"type": "null"}], "default": None},
                          {"-42": -42, "NULL": None}, ["true", "false", "3.14", "[1]", "{}", ""])

    def test_numbers(self):
        self.check_values({"type": ["number", "null"]},
                          {"42": 42, "-3.14": -3.14, " 1e2 ": 100.0, "null": None},
                          ["true", "false", "1e999", "{}", "[1]"])
        self.check_values({"anyOf": [{"type": "number"}, {"type": "boolean"}]},
                          {"1": 1, "0": 0, "true": True, "false": False, "3.14": 3.14},
                          ["null", "[1]", "{}"])

    def test_containers(self):
        for types, valid, excluded in [
            (["object", "null"], {'{"a":1}': {"a": 1}}, ["[1,2]"]),
            (["array", "null"], {"[1,2]": [1, 2]}, ['{"a":1}']),
            (["object", "array", "null"], {"[]": [], "{}": {}}, []),
        ]:
            self.check_values({"type": types}, {**valid, "null": None},
                              ["42", "true", "false", "3.14", "{bad}", "[1,", *excluded])

    def test_nested_alternatives(self):
        schema = {"anyOf": [{"oneOf": [{"type": ["string", "boolean"]}, {"const": None}]},
                            {"enum": [1, 2]}]}
        self.check_values(schema, {"TRUE": True, "null": None, "1": 1}, ["3.14", "[]", "{}"])
        self.check_values({"oneOf": [{"properties": {}}, {"items": {"type": "integer"}}]},
                          {"{}": {}, "[1]": [1]}, ["1", "true", "null"])
        self.check_values({"enum": [True, False]}, {"true": True}, ["1", "0", "null"])

    def test_sibling_constraints(self):
        self.check_values({"type": ["string", "boolean"], "oneOf": [{"type": "string"}, {"type": "integer"}]},
                          {}, ["true", "1", "null"])
        self.check_values({"type": "integer", "anyOf": [{"type": "number"}, {"type": "boolean"}]},
                          {"42": 42}, ["true", "3.14", "null"])

    def test_local_references(self):
        self.check_values({"anyOf": [{"$ref": "#/$defs/Id"}, {"type": "null"}]},
                          {"null": None}, ["1015", "true", "[]"],
                          **{"$defs": {"Id": {"$ref": "#/definitions/Code"}},
                             "definitions": {"Code": {"type": "string"}}})

    def test_cyclic_and_missing_references(self):
        schema = {"oneOf": [{"$ref": "#/$defs/Loop"}, {"$ref": "#/$defs/Missing"},
                            {"type": "boolean"}]}
        self.check_values(schema, {}, ["false", "0", "1", "null", "[]"],
                          **{"$defs": {"Loop": {"$ref": "#/$defs/Loop"}}})
        binary = {"$ref": "#/$defs/Tree"}
        self.check_values(binary, {}, ["1", "true", "null"],
                          **{"$defs": {"Tree": {"anyOf": [{"$ref": "#/$defs/Tree"}, {"$ref": "#/$defs/Tree"}]}}})

    def test_one_of_numeric_overlap(self):
        numeric = [{"type": "number"}, {"type": "integer"}]
        for branches in (numeric, numeric + [{"type": "string"}]):
            self.check_values({"oneOf": branches}, {"3.14": 3.14}, ["42", "42.0", "1e2"])
        self.check_values({"oneOf": [{"type": "boolean"}, {"type": "boolean"}]}, {}, ["true"])

    def test_all_of_intersection(self):
        self.check_values({"allOf": [{"type": "string"}]}, {}, ["42"])
        self.check_values({"allOf": [{"type": ["string", "integer"]}, {"type": ["integer", "null"]}]},
                          {"42": 42}, ["null", "true", "3.14"])
        self.check_values({"allOf": [{"type": "string"}, {"type": "integer"}]}, {}, ["42"])
        self.check_values({"type": "number", "allOf": [{"type": "integer"}]}, {"42": 42}, ["3.14"])

    def test_depth_exhaustion(self):
        schema = {"type": "string"}
        for i in range(65):
            schema = {"oneOf" if i % 2 else "anyOf": [schema]}
        self.check_values(schema, {}, ["1015"])
        self.check_values({"anyOf": [schema, {"type": "integer"}]}, {}, ["1015"])
        deep_a, deep_b = 1, 2
        for _ in range(500):
            deep_a, deep_b = [deep_a], [deep_b]
        deep_schema = {"oneOf": [{"const": deep_a}, {"type": "string"}]}
        self.check_values(deep_schema, {json.dumps(deep_a): deep_a}, [json.dumps(deep_b)])

    def test_one_of_literal_alternatives(self):
        self.check_values({"oneOf": [{"const": 1}, {"const": 2}]}, {"1": 1, "2": 2}, ["3", "true", "null"])
        self.check_values({"oneOf": [{"enum": [1, 2]}, {"enum": [3, 4]}]}, {"1": 1, "3": 3}, ["5", "true"])
        self.check_values({"oneOf": [{"enum": [1, 2]}, {"enum": [2, 3]}]}, {"1": 1, "3": 3}, ["2"])
        self.check_values({"oneOf": [{"type": "integer"}, {"const": 0}]}, {"42": 42, "-7": -7}, ["0", "true"])
        self.check_values({"oneOf": [{"const": True}, {"const": False}]}, {"true": True, "false": False}, ["1", "0"])
        self.check_values({"oneOf": [{"const": True}, {"const": 1}]}, {"true": True, "1": 1}, ["false", "0"])
        self.check_values({"oneOf": [{"const": 1}, {"const": 1}]}, {}, ["1"])
        self.check_values({"oneOf": [True, {"const": 1}]}, {"2": 2, "true": True}, ["1"])
        self.check_values({"anyOf": [{"const": 1}, {"type": "string"}]}, {"1": 1}, ["2", "true"])

    def test_any_of_unconstrained_vs_unresolved(self):
        missing = {"$ref": "#/$defs/Missing"}
        self.check_values({"anyOf": [{"type": "string"}, {}]}, {"42": 42, "null": None})
        self.check_values({"anyOf": [{"type": "string"}, missing]}, {}, ["42"])
        self.check_values({"anyOf": [{"type": "integer"}, missing]}, {}, ["42"])
        self.check_values(missing, {}, ["42", "true", "null", "[]"])
        for schema in ({}, {"description": "no type"}):
            self.check_values(schema, {"true": True, "-42": -42, "3.14": 3.14, "null": None,
                                       "[1]": [1], "{}": {}}, ["0107"])
        self.assertIs(call({"unknown": "false"}, tools_for({"x": {"type": "string"}}))["unknown"], False)


if __name__ == "__main__":
    unittest.main()
