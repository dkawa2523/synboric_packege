"""Readable equations retain the saved meaning and render entirely offline."""

import shutil
import xml.etree.ElementTree as ET
from copy import deepcopy

import numpy as np
import pytest
from ml_platform_symbolic import math_render
from ml_platform_symbolic.equation_output import equation_outputs, latex_name
from ml_platform_symbolic.expressions import evaluate, inspect_equation, parse_expression
from ml_platform_symbolic.figure_output import method_color
from ml_platform_symbolic.report_data import _model_summaries


def equation_example():
    context = {"variables": [{"id": "x0", "column": "圧力 [%]", "unit": "1"}],
               "target": {"column": "応答", "unit": "1"}}
    parameters = {"係数_a": {"value": 1.2345678901234567, "trainable": True, "unit": "1"},
                  "共有": {"value": 1.2345678901234567, "trainable": False, "unit": "1", "tied_to": "係数_a"}}
    equation = parse_expression("係数_a*x0/(x0+共有)", context["variables"], parameters=parameters)
    return equation, context


def test_display_aliases_keep_names_ties_full_precision_and_invalid_values():
    equation, context = equation_example()
    original = deepcopy(equation)
    before = inspect_equation(equation, context["variables"])
    output = equation_outputs(equation, context)
    readable = output["readable"]
    assert readable["coordinates"] == "public"
    assert readable["precision"] == 6 and "1.23457" in readable["approximate_latex"]
    assert "1.2345678901234567" not in readable["approximate_latex"]
    assert "圧力" in readable["symbolic_latex"] and "係数" in readable["symbolic_latex"]
    assert [s["name"] for s in readable["symbols"] if s["kind"] == "input"] == ["圧力 [%]"]
    coefficients = [s for s in readable["symbols"] if s["kind"] == "parameter"]
    assert [s["symbol"] for s in coefficients] == ["係数_a", "共有"]
    assert [s["symbol_latex"] for s in coefficients] == [r"\text{係数\_a}", r"\text{共有}"]
    assert coefficients[1]["role"] == "tied" and coefficients[1]["tied_to"] == "係数_a"
    assert coefficients[0]["value"] == 1.2345678901234567
    assert equation == original == output["equation"]
    assert inspect_equation(equation, context["variables"]) == before
    holes = parse_expression("x0/x0", context["variables"], trainable=False)
    displayed = equation_outputs(holes, context)
    assert r"\frac{\text{圧力 [\%]}}{\text{圧力 [\%]}}" in displayed["readable"]["symbolic_latex"]
    assert np.isnan(evaluate(holes, np.array([[0.0]]), context["variables"])[0])


def test_public_numeric_view_keeps_frozen_conversion_and_full_equation():
    equation, context = equation_example()
    context["unit_coordinates"] = {"columns": {
        "圧力 [%]": {"scale": 0.01, "offset": 0., "source_unit": "pct", "problem_unit": "1"},
        "応答": {"scale": 1., "offset": 273.15, "source_unit": "degC", "problem_unit": "K"}}}
    context["target"]["unit"] = "K"
    output = equation_outputs(equation, context)
    math = output["readable"]
    assert "0.01" in " ".join(math["symbolic_lines"])
    assert "273.15" in " ".join(math["symbolic_lines"])
    assert math["exact_text"] == output["public_text"]
    assert next(s for s in math["symbols"] if s["kind"] == "input")["unit"] == "pct"
    assert next(s for s in math["symbols"] if s["kind"] == "target")["unit"] == "degC"


def test_readable_power_math_keeps_precedence_and_real_power_guard():
    variables = [{"id": "x", "column": "x", "unit": "1"}, {"id": "z", "column": "z", "unit": "1"}]
    context = {"variables": variables, "target": {"column": "y", "unit": "1"}}
    equation = parse_expression("(-x)**1.4 + (x**2)**3 + (x + (z - x))", variables, trainable=False)
    output = equation_outputs(equation, context)
    standard = output["readable"]["symbolic_latex"]
    assert standard == (r"\text{y} = \left(-\text{x}\right)^{1.4} + \left(\text{x}^{2}\right)^{3}"
                        r" + \left(\text{x} + \left(\text{z} - \text{x}\right)\right)")
    assert output["equation"] == equation
    assert "pow(" in output["public_text"]
    np.testing.assert_allclose(evaluate(equation, np.array([[-1., 2.], [1., 2.]]), variables), [4., np.nan])

    fitted = parse_expression("-x**2 + (x + z)*a**2", variables, trainable=False,
                              parameters={"a": {"value": -2., "unit": "1", "trainable": False}})
    shown = equation_outputs(fitted, context)["readable"]
    assert r"-\text{x}^{2} + \left(\text{x} + \text{z}\right) \cdot \text{a}^{2}" in shown["symbolic_latex"]
    assert r"\left(-2\right)^{2}" in shown["approximate_latex"]


def test_long_display_names_every_subtree_without_losing_operations():
    equation, context = equation_example()
    equation = parse_expression("+".join(["x0/(x0+1)"] * 60), context["variables"], trainable=False)
    output = equation_outputs(equation, context)
    lines = output["readable"]["symbolic_lines"]
    assert len(lines) > 10
    assert " + " in lines[0]
    assert sum(line.count(r"\frac") for line in lines) == 60
    assert sum(line.count(" + ") for line in lines) == 119
    assert max(map(len, lines)) < 260
    assert output["equation"] == equation
    locations = output["readable"]["subexpressions"]
    assert [line.split(" = ")[0] for line in lines[1:]] == [rf"s_{{{location['symbol'][1:]}}}" for location in locations]
    assert len({tuple(location["ast_path"]) for location in locations}) == len(locations)
    for location in locations:
        *parent_path, index = location["ast_path"]
        parent = equation["ast"]
        for step in parent_path:
            parent = parent["args"][step]
        assert location["parent_operator"] == parent["op"] == "add"
        assert location["argument_role"] == ("left operand", "right operand")[index]

    # The complete quotient is wide even though its operands individually fit.
    numerator = "+".join(["x0/(x0+1)"] * 3)
    denominator = "+".join(["x0/(x0+2)"] * 3)
    quotient = parse_expression(f"({numerator})/({denominator})", context["variables"], trainable=False)
    shown = equation_outputs(quotient, context)
    symbolic = shown["readable"]["symbolic_latex"]
    assert symbolic.startswith(r"\text{応答} = \frac{") and "s_{" in symbolic
    assert shown["readable"]["subexpressions"]
    for location in shown["readable"]["subexpressions"]:
        operand, = location["ast_path"]
        assert location["parent_operator"] == "div"
        assert location["argument_role"] == ("numerator", "denominator")[operand]
    assert shown["readable"]["exact_text"] == shown["public_text"] and "s_" not in shown["public_text"]

    repeated = parse_expression("+".join(["係数_a*x0/(x0+共有)"] * 24), context["variables"],
                                parameters=equation_example()[0]["parameters"])
    readable = equation_outputs(repeated, context)["readable"]
    assert [line.split(" = ")[0] for line in readable["symbolic_lines"][1:]] == [
        line.split(" = ")[0] for line in readable["approximate_lines"][1:]]


def test_renderer_missing_runtime_does_not_affect_data_only_equations(monkeypatch):
    equation, context = equation_example()
    monkeypatch.setattr(math_render.shutil, "which", lambda _: None)
    assert equation_outputs(equation, context)["readable"]["symbolic_lines"]
    with pytest.raises(RuntimeError, match="Node 24.18.0.*text/CSV"):
        math_render.render_math_equations([{"id": "missing", "latex": "x"}])


@pytest.mark.parametrize("mutation", ["changed", "extra", "missing"])
def test_vendor_bytes_are_verified_before_starting_node(tmp_path, monkeypatch, mutation):
    vendor = tmp_path / "vendor"
    shutil.copytree(math_render.RENDERER_DIRECTORY / "vendor", vendor)
    if mutation == "changed":
        with (vendor / "mathjax.mjs").open("ab") as stream:
            stream.write(b"\nmodified\n")
    elif mutation == "extra":
        (vendor / "unlisted.mjs").write_text("throw Error('unlisted')", encoding="utf-8")
    else:
        (vendor / "mathjax.mjs").unlink()
    monkeypatch.setattr(math_render, "RENDERER_DIRECTORY", tmp_path)
    monkeypatch.setattr(math_render.subprocess, "run", lambda *a, **k: pytest.fail("must reject before Node"))
    with pytest.raises(ValueError, match="pinned manifest"):
        math_render.render_math_equations([{"id": "tamper", "latex": "x"}])


@pytest.mark.parametrize("invalid", [
    '<svg xmlns="http://www.w3.org/2000/svg"><text>missing font</text></svg>',
    '<svg xmlns="http://www.w3.org/2000/svg"><image href="https://example.com/font.svg"/></svg>',
    '<svg xmlns="http://www.w3.org/2000/svg"><g data-mml-node="merror"/></svg>',
    '<svg xmlns="http://www.w3.org/2000/svg"><style>@import url(https://example.com/style.css)</style></svg>',
    '<svg xmlns="http://www.w3.org/2000/svg"><use href="#outside-svg"/></svg>',
    '<svg xmlns="http://www.w3.org/2000/svg"><animate attributeName="href" to="https://example.com"/></svg>',
])
def test_nonportable_svg_is_not_accepted(invalid):
    with pytest.raises(ValueError):
        math_render.validate_math_svg(invalid, "invalid")


def test_revalidated_identical_equation_images_share_one_owner_without_losing_local_references():
    import json
    import math

    from ml_platform_symbolic.reporting import _html_assets

    source = '<svg xmlns="http://www.w3.org/2000/svg" width="20px" height="10px" aria-labelledby="label"><title id="label">a</title><metadata>{"signed_zero":-0.0}</metadata><defs><path id="glyph" d="M 0 0 L 1 1"/></defs><use href="#glyph" fill="red" transform="translate(2,3)"/></svg>'
    first = math_render.validate_math_svg(source, "first")
    second = math_render.validate_math_svg(first, "another-subject")
    stable = math_render.validate_math_svg(first, "first")
    assert stable == first and first.startswith('<svg ')
    view, chunks = _html_assets({"attachments": [], "subjects": [{"readable": {"symbolic_svg": [first, second]}}]})
    references = view["subjects"][0]["readable"]["symbolic_asset_ids"]
    assert references[0] == references[1] and len(view["math_assets"]) == 1
    saved = dict(chunks)
    closed = math_render.materialize_math_asset(saved[view["math_assets"][references[0]]], saved[view["math_glyphs_element"]])
    root = ET.fromstring(closed)
    assert math_render.svg_dimensions(closed) == (20., 10.)
    uses = [element for element in root.iter() if element.tag.endswith('}use')]
    assert any(element.get("fill") == "red" and element.get("transform") == "translate(2,3)" for element in uses)
    identifiers = {element.get("id") for element in root.iter() if element.get("id")}
    assert all(element.get("href", "#")[1:] in identifiers for element in uses)
    assert root.get("aria-labelledby") in identifiers
    metadata = next(element.text for element in root.iter() if element.tag.endswith('}metadata'))
    assert math.copysign(1, json.loads(metadata)["signed_zero"]) == -1


def test_method_color_survives_candidate_order_and_selection():
    colors = {name: method_color(name) for name in ("pysr", "parfam", "torchsisso", "e2e", "physo", "linear", "mean")}
    assert len(set(colors.values())) == len(colors)
    assert method_color("pysr") == method_color("PySR")
    assert method_color("external_method") == method_color("external_method")
    cards = [{"id": "first", "label": "式12345678", "method": "pysr"},
             {"id": "second", "label": "式87654321", "method": "pysr"},
             {"id": "third", "label": "式12345678", "method": "parfam"}]
    models = _model_summaries(cards)
    assert models["first"]["color"] == models["second"]["color"] == colors["pysr"]
    assert models["third"]["color"] == colors["parfam"]
    assert _model_summaries(cards[::-1])["first"]["color"] == colors["pysr"]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node 24.18.0 is an explicit math-output prerequisite")
def test_real_svg_batch_keeps_public_equation_names():
    names = {"response": "response_mm", "time": "time_ms", "length": "length_cm",
             "slot": "__slot_parameter", "reserved": "A\\{}_%&#$^~", "cjk": "圧力_応答"}
    result = math_render.render_math_equations([
        {"id": "a", "latex": r"y=\frac{\theta_{1}x_{1}}{1+x_{1}^{2}}"},
        {"id": "b", "latex": r"y=\operatorname{rootn}(x_{1},3)"},
        *[{"id": identifier, "latex": latex_name(name)} for identifier, name in names.items()],
    ])
    assert set(result) == {"a", "b", *names}
    assert all("<path" in item["svg"] and "<text" not in item["svg"] for item in result.values())
    assert result["a"]["renderer"]["node"] == "24.18.0"
    for identifier, name in names.items():
        root = ET.fromstring(result[identifier]["svg"])
        glyphs = [int(element.attrib["data-c"], 16) for element in root.iter() if "data-c" in element.attrib]
        if identifier != "cjk":
            assert glyphs == [ord(char) for char in name], "TeX escapes must not add visible slashes or lose genuine reserved characters"
        else:
            assert 0x5C not in glyphs and 0x5F in glyphs
            assert {"圧", "力", "応", "答"} <= set(result[identifier]["renderer"]["outlined_text_font"]["characters"])
    with pytest.raises(RuntimeError, match="broken.*MathJax TeX error"):
        math_render.render_math_equations([{"id": "broken", "latex": r"\undefinedcommand{x}"}])


@pytest.mark.skipif(shutil.which("node") is None, reason="Node 24.18.0 is an explicit math-output prerequisite")
def test_report_keeps_all_symbolic_lines_and_coefficient_evidence():
    from ml_platform_symbolic.reporting import prepare_math_view

    equation, context = equation_example()
    equation = parse_expression("+".join(["x0/(x0+1)"] * 60), context["variables"], trainable=False)
    output = equation_outputs(equation, context)
    card = dict(id="long", kind="explicit", method="parfam", equation_output=output)
    before = deepcopy(card)
    view = prepare_math_view({"subjects": [card]})
    assert card == before
    rendered = view["subjects"][0]["equation_output"]
    assert rendered["public_text"] == output["public_text"]
    readable = rendered["readable"]
    assert len(readable["parts"]) == 60
    assert len(readable["symbolic_svg"]) == len(readable["symbolic_lines"]) > 1
    assert all("<path" in svg for svg in readable["symbolic_svg"])
    assert "approximate_svg" not in readable


def test_part_display_uses_its_own_quantity_symbol_with_original_target_name():
    equation, context = equation_example()
    output = equation_outputs(equation, context)
    assert "応答" in output["readable"]["symbolic_lines"][0]
    for part in output["readable"]["parts"]:
        assert part["readable"]["symbolic_lines"][0].startswith(part["symbol_latex"] + " = ")
        assert all(not line.startswith(r"\text{応答}") for line in part["readable"]["symbolic_lines"])


def test_different_math_equations_share_glyph_paths_and_export_closed_svg():
    images = {key: item["svg"] for key, item in math_render.render_math_equations([
        {"id": "one", "latex": r"f(x)=\frac{x+1}{x-1}"},
        {"id": "two", "latex": r"g(x)=\frac{x+2}{x-1}"},
    ]).items()}
    assets, glyphs = math_render.compile_math_atlas(images)
    shared = set(assets["one"]["glyph_ids"]) & set(assets["two"]["glyph_ids"])
    assert shared and len(glyphs) < sum(len(item["glyph_ids"]) for item in assets.values())
    for key, asset in assets.items():
        svg = math_render.materialize_math_asset(asset, glyphs, key)
        root = ET.fromstring(svg)
        identifiers = [node.get("id") for node in root.iter() if node.get("id")]
        assert len(identifiers) == len(set(identifiers))
        references = [value[1:] for node in root.iter() for name, value in node.attrib.items()
                      if name.rsplit("}", 1)[-1] == "href"]
        assert set(references) <= set(identifiers)
        assert math_render.svg_dimensions(svg) == math_render.svg_dimensions(images[key])


def test_all_lines_survive_process_reset_with_the_same_standalone_geometry():
    items = [{"id": f"line-{index}", "latex": rf"f_{{{index}}}(x)=\frac{{x+{index}}}{{x+1}}"} for index in range(67)]
    result = math_render.render_math_equations(items)
    assert list(result) == [item["id"] for item in items]
    alone = math_render.render_math_equations([items[-1]])
    assert result[items[-1]["id"]] == alone[items[-1]["id"]]
    for item in result.values():
        root = ET.fromstring(item["svg"])
        identifiers = {node.get("id") for node in root.iter() if node.get("id")}
        references = [value[1:] for node in root.iter() for key, value in node.attrib.items()
                      if key.rsplit("}", 1)[-1] == "href"]
        assert set(references) <= identifiers
        assert math_render.svg_dimensions(item["svg"]) == pytest.approx((item["width"], item["height"]), rel=0, abs=1e-6)


def test_explicit_deadline_covers_all_processes_and_returns_no_partial_result(monkeypatch):
    import json
    import subprocess
    from types import SimpleNamespace

    now, timeouts = [0.], []

    def run(command, **kwargs):
        timeouts.append(kwargs["timeout"])
        if kwargs["timeout"] < .6:
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        now[0] += .6
        rows = [json.loads(line) for line in kwargs["input"].splitlines()]
        svg = '<svg xmlns="http://www.w3.org/2000/svg" width="1px" height="1px"><path d="M 0 0 L 1 1"/></svg>'
        return SimpleNamespace(returncode=0, stderr="", stdout="\n".join(json.dumps({
            "id": row["id"], "width": 1, "height": 1, "svg": svg}) for row in rows))

    monkeypatch.setattr(math_render.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(math_render, "subprocess", SimpleNamespace(run=run, TimeoutExpired=subprocess.TimeoutExpired))
    with pytest.raises(RuntimeError, match="did not complete"):
        math_render.render_math_equations([{"id": f"line-{index}", "latex": "x"} for index in range(65)], max_wall_seconds=1.)
    assert len(timeouts) == 2 and timeouts[1] < timeouts[0]
