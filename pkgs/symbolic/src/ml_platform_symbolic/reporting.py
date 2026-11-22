"""Readable files and optional interactive reports from saved calculation evidence."""

import csv
import html
import json
import math
import tempfile
from copy import deepcopy
from pathlib import Path

from .equation_output import condition_text
from .report_data import build_report_view


def load_report_view(
    comparison_dir,
    *,
    decision_dir=None,
    representative_ids=None,
    prediction_interval=None,
    coverage=None,
    audit_dir=None,
    supplemental_comparison=None,
    display_units=None,
):
    """Read the existing evidence boundary, without loading predictor runtimes."""
    if (Path(comparison_dir) / "result_manifest.json").is_file():
        if any(
            value is not None
            for value in (
                decision_dir,
                representative_ids,
                prediction_interval,
                coverage,
                audit_dir,
                supplemental_comparison,
                display_units,
            )
        ):
            raise ValueError("A detached result keeps its frozen evidence; do not mix new decision/audit sources")
        from .portable_results import load_result

        return load_result(comparison_dir, load_predictors=False)["view"]
    # Presentation bundles are replayable without loading original data or runtimes.
    root = Path(comparison_dir).resolve()
    index_name, report_name = "metadata/output_index.json", "metadata/report.json"
    if (root / index_name).is_file():
        if any(value is not None for value in (decision_dir, representative_ids, prediction_interval,
                                               coverage, audit_dir, supplemental_comparison, display_units)):
            raise ValueError("A saved output keeps its frozen evidence; do not mix new decision/audit sources")
        from .data import digest, read_json

        index = read_json(root / index_name)
        if index.get("layout_version") != 3 or report_name not in index.get("files", {}):
            raise ValueError("Saved output index does not identify its report data")
        for name, expected in index["files"].items():
            path = (root / name).resolve()
            if not path.is_relative_to(root) or not path.is_file() or digest(path) != expected:
                raise ValueError(f"Saved output artifact changed or missing: {name}")
        return read_json(root / report_name)
    return build_report_view(
        comparison_dir,
        decision_dir=decision_dir,
        representative_ids=representative_ids,
        prediction_interval=prediction_interval,
        coverage=coverage,
        audit_dir=audit_dir,
        supplemental_comparison=supplemental_comparison,
        display_units=display_units,
    )


def render_report(comparison_dir, *, output, **view_options):
    output = Path(output)
    if output.exists():
        raise ValueError("Report output already exists; preserve earlier readout")
    return render_report_data(load_report_view(comparison_dir, **view_options), output=output)


def normalize_report_data(value):
    """JSON display convention only; validity/evidence remains explicitly stored."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: normalize_report_data(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [normalize_report_data(item) for item in value]
    return value


def render_report_data(view, *, output):
    """Render an already materialized view without opening data/model sources."""
    output = Path(output)
    if output.exists():
        raise ValueError("Report output already exists; preserve earlier readout")
    # Data cannot terminate the script element or inject markup.

    payload = (
        json.dumps(normalize_report_data(view), ensure_ascii=False, allow_nan=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    template = Path(__file__).with_name("report_template.html").read_text(encoding="utf-8")
    result = template.replace("@@QUESTION@@", html.escape(view["question"])).replace("@@DATA@@", payload)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(result, encoding="utf-8")
    return output


def csv_cell(value):
    """Spreadsheet-safe display cell; exact original values stay in JSON."""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    if isinstance(value, str) and (value.startswith(("\t", "\r", "\n")) or
                                   value.lstrip().startswith(("=", "+", "-", "@"))):
        return "'" + value
    return value


def _write_csv(path, rows, fields):
    """Nested evidence stays JSON; blanks mean missing, never numeric zero."""
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: csv_cell(value) for key, value in row.items()})


def _pair_rows(evidence, forecasts, unit, distance):
    distance_rows = (distance or {}).get("rows")
    if distance_rows is not None and [row["sample_id"] for row in distance_rows] != evidence.get("sample_id"):
        raise ValueError("Saved input distances and paired observations do not align")
    groups = evidence.get("group")
    strata = evidence.get("strata")
    ranges = evidence.get("train_range")
    regions = evidence.get("regions", {})
    for pair in evidence.get("pairs", []):
        left, right = pair["left"], pair["right"]
        left_scatter, right_scatter = forecasts[left], forecasts[right]
        for scatter in (left_scatter, right_scatter):
            if "sample_id" in scatter and scatter["sample_id"] != evidence["sample_id"]:
                raise ValueError("Saved paired predictions and observations do not align")
        for i, sample_id in enumerate(evidence["sample_id"]):
            row = {
                "left": left, "right": right, "sample_id": sample_id, "group": groups[i] if groups is not None else None,
                "stratum": strata[i] if strata is not None else None,
                "train_range": ranges[i] if ranges is not None else None,
                "regions": [name for name, member in regions.items() if member[i]],
                "inputs": {name: values[i] for name, values in evidence["inputs"].items()},
                "observed": evidence["observed"][i],
                "left_prediction": left_scatter["predicted"][i], "right_prediction": right_scatter["predicted"][i],
                "left_valid": left_scatter["valid"][i], "right_valid": right_scatter["valid"][i],
                "unit": unit, "left_minus_right": pair["difference"][i],
                "joint_prediction_valid": pair["joint_prediction_valid"][i],
                "working_difference_valid": pair["working_difference_valid"][i],
                "difference_valid": pair["difference_valid"][i],
                **({k: v for k, v in distance_rows[i].items() if k not in {"sample_id", "group"}}
                   if distance_rows is not None else {}),
            }
            if "squared_error_difference" in pair:
                row.update(squared_error_difference=pair["squared_error_difference"][i],
                           working_squared_error_difference_valid=pair["working_squared_error_difference_valid"][i],
                           squared_error_difference_valid=pair["squared_error_difference_valid"][i],
                           paired_mse_difference_unit=f"({unit})^2" if unit is not None else None)
            for quantity in ("difference", "squared_error_difference"):
                if row.get(f"{quantity}_valid") is False:
                    row[f"{quantity}_reason"] = (
                        "Both saved predictions must be valid" if not row["joint_prediction_valid"]
                        else "Saved contrast is unavailable" if not row[f"working_{quantity}_valid"]
                        else "Saved contrast cannot be represented in the public unit"
                    )
            yield row


def _source_budget(card, cards):
    """Resolve the saved owner or its shared presentation reference."""
    source = card.get("source") or {}
    if reference := source.get("source_complexity_budget_ref"):
        owner = cards.get(reference)
        if owner is None or "source_complexity_budget" not in (owner.get("source") or {}):
            raise ValueError("Saved source-family evidence reference is missing")
        return owner["source"]["source_complexity_budget"] or {}
    return source.get("source_complexity_budget") or {}


def export_output_data(view, *, output_dir, figures=True, include_html=False, representatives_only=False):
    """Publish views beside an existing calculation, without changing its evidence.

    A calculation-only directory is allowed. Existing presentation files are never
    overwritten. All rendering finishes first; failed publication rolls back only
    the newly published files, leaving calculation records untouched.
    """
    if representatives_only:
        view = deepcopy(view)
        selected = set(view.get("display_ids", []))
        represented = {(c.get("method"), c.get("seed")) for c in view["candidates"] if c["id"] in selected}
        original_count = len(view["candidates"])
        original_cards = {card["id"]: card for card in view["candidates"]}
        view["candidates"] = [c for c in view["candidates"] if c["id"] in selected
                              or c["kind"] == "native_result"
                              or (not c.get("eligible") and (c.get("method"), c.get("seed")) not in represented)]
        retained = {c["id"] for c in view["candidates"]}
        relocated = {}
        for card in view["candidates"]:
            source = card.get("source") or {}
            reference = source.get("source_complexity_budget_ref")
            if reference and reference not in retained:
                if reference in relocated:
                    source["source_complexity_budget_ref"] = relocated[reference]
                else:
                    source["source_complexity_budget"] = _source_budget(card, original_cards)
                    source.pop("source_complexity_budget_ref")
                    relocated[reference] = card["id"]
        view["simpler_alternatives"] = [row for row in view.get("simpler_alternatives", [])
                                        if row["representative_id"] in selected]
        view["pairs"] = [pair for pair in view.get("pairs", [])
                         if pair.get("left") in retained and pair.get("right") in retained]
        if evidence := view.get("selection_pair_evidence"):
            evidence["pairs"] = [pair for pair in evidence["pairs"] if {pair["left"], pair["right"]} <= retained]
        if slice_rows := view.get("slice_pair_rows"):
            view["slice_pair_rows"] = [row for row in slice_rows if {row["left"], row["right"]} <= retained]
        view["analysis_comparisons"] = [pair for pair in view.get("analysis_comparisons", [])
                                        if pair.get("left") in retained and pair.get("right") in retained]
        if view.get("audit", {}).get("rows"):
            # Explicit audit pairs are frozen independently of display subjects.
            audit_pairs = {pair[key] for pair in view["audit"].get("pairs", []) for key in ("left", "right")}
            view["audit"]["rows"] = {key: value for key, value in view["audit"]["rows"].items() if key in retained | audit_pairs}
        view["export_scope"] = {"candidates": "Explicit display representatives and failed/unrepresented method rows",
                                "original_count": original_count, "retained_count": len(retained),
                                "omitted_candidates": "Unchanged in the source study; not re-evaluated or deleted"}
        view["display_rule"] = "Frozen display representatives only; failed/unrepresented methods retained. Full candidate pool remains in the source study."
    directory = Path(output_dir)
    def check_destination():
        if directory.exists() and (not directory.is_dir() or directory.is_symlink() or
                                   any(p.name not in {"calculation", "comparisons"} or
                                       not p.is_dir() or p.is_symlink() for p in directory.iterdir())):
            raise ValueError("Output directory already exists with result files; preserve earlier readout")
    check_destination()
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".result-", dir=directory.parent) as temporary:
        staged = Path(temporary) / "result"
        _write_output_data(view, output_dir=staged, figures=figures, include_html=include_html)
        check_destination()
        if not directory.exists():
            staged.rename(directory)
        else:
            published = []
            try:
                for path in staged.iterdir():
                    target = directory / path.name
                    if target.exists():
                        raise ValueError("Output file already exists; preserve earlier readout")
                    path.rename(target)
                    published.append(target)
            except BaseException:
                for path in reversed(published):
                    path.rename(staged / path.name)
                raise
    return directory


def _write_equation_tables(view, equations, candidate_numbers, card_by_id, tables):
    """Project saved equation, coefficient, family and quantity rows."""
    equation_fields = ["candidate_id", "method", "kind", "component", "member_index", "member_id", "weight",
                       "eligible", "reason", "variant", "display_status", "text", "public_text", "display_text", "public_display_text", "latex",
                       "public_latex", "arithmetic", "operators", "semantic_notes", "subject", "execution_view", "fixed_normalizations",
                       "uncertainty_scope", "branch", "prediction_unavailable_reason", "native_result", "coefficient_unit_inference"]
    _write_csv(tables / "equations.csv", [{**row, "candidate_number": candidate_numbers[row["candidate_id"]]} for row in equations], [*equation_fields, "candidate_number"])
    search_rows, seen_searches = [], set()
    for card in view["candidates"]:
        budget = _source_budget(card, card_by_id)
        key = (card.get("method"), card.get("seed"), json.dumps(budget, sort_keys=True))
        if key in seen_searches:
            continue
        seen_searches.add(key)
        for index, family in enumerate(budget.get("families", [])):
            search_rows.append({"source_candidate_id": card["id"], "method": card.get("method"),
                                "seed": card.get("seed"), "family_index": index,
                                "max_source_nodes": budget.get("max_nodes"),
                                "source_nodes": family.get("nodes") if family.get("node_count_kind") == "expanded_source_ast" else None,
                                "recorded_gate_value": family.get("nodes") if "node_count_kind" not in family else None,
                                "exclusion_reason": family.get("exclusion_reason"),
                                "slot_nodes": family.get("slot_nodes"), "slot_max_nodes": family.get("slot_max_nodes"),
                                "disallowed_slot_operators": family.get("disallowed_slot_operators"),
                                "included_before_fit": family.get("included"),
                                "origin": family.get("origin"), "degrees": family.get("degrees"),
                                "parameters": family.get("parameters"),
                                "declared_functions": [budget.get("function_aliases", {}).get(name, name)
                                                       for name in (family.get("parameters") or {}).get("function_names", [])],
                                "fit_status": family.get("fit_status", "not_recorded"),
                                "native_training_loss": family.get("native_training_loss"),
                                "native_internal_validation_loss": family.get("native_internal_validation_loss"),
                                "native_evaluations": family.get("native_evaluations")})
    if search_rows:
        _write_csv(tables / "search_families.csv", search_rows, list(search_rows[0]))
    parameters = [{**{key: row.get(key) for key in equation_fields[:8]}, **parameter,
                   "dimensionally_implied_unit": (row.get("coefficient_unit_inference") or {}).get("units", {}).get(parameter["name"]),
                   "unit_inference_status": (row.get("coefficient_unit_inference") or {}).get("status"),
                   "unit_inference_basis": (row.get("coefficient_unit_inference") or {}).get("basis")}
                  for row in equations for parameter in row["parameters"]]
    _write_csv(tables / "parameters.csv", parameters,
               [*equation_fields[:8], "name", "value", "unit", "unit_origin", "coordinate_role", "role",
                "tied_to", "bounds", "origin", "native_value", "normalization_group", "normalization_norm",
                "dimensionally_implied_unit", "unit_inference_status", "unit_inference_basis"])
    quantities = [{**question, "candidate_id": card["id"], "details": question}
                  for card in view["candidates"] for question in card.get("questions", [])]
    if quantities:
        _write_csv(tables / "quantities.csv", quantities,
                   ["candidate_id", "quantity", "kind", "definition", "estimand", "status", "endpoints", "unit",
                    "numerical_endpoints", "endpoint_error_bounds", "coordinate_role", "confidence_level",
                    "scope", "inference_policy_version", "request", "quantity_binding", "assumptions", "endpoint_kinds",
                    "fit_artifact", "fit_sha256", "inference_validation", "meaning",
                    "data_role", "n_rows", "n_points", "n_valid", "values", "details"])
    return parameters, quantities


def _write_equation_details(view, equations, templates, details):
    """Render exact saved working/public equations and coefficient provenance."""
    from .equation_output import latex_name, template_lines

    text = [str(view["question"]), "", "Stored equations and coefficients; presentation only.",
            "All candidates are retained. Eligibility, display order and scientific adoption are distinct.",
            "Missing values remain missing. No metrics, responses, uncertainty or predictions were recomputed.", ""]
    tex = ["% LaTeX fragments require amsmath; labels are escaped text.",
           "% Equations are display only. See equations.json for exact AST, units and arithmetic semantics.",
           "% Parameters refer to working coordinates. Unknown units are not dimensionless."]
    for row in equations:
        identity = f"{row['candidate_id']} / {row['component']}"
        if row["member_index"] is not None:
            identity += f" / member {row['member_index']} (weight={row['weight']!r})"
        text.extend([identity, f"Method: {row['method']}; eligible: {row['eligible']}; {row['display_status']}",
                     "Public: " + (row.get("public_text") or "unavailable"),
                     "Working: " + (row.get("text") or "unavailable")])
        for field in ("execution_view", "subject", "uncertainty_scope", "branch", "prediction_unavailable_reason"):
            if row.get(field) is not None:
                text.append(f"{field}: " + json.dumps(row[field], ensure_ascii=False, allow_nan=False))
        tex.append(r"\[" + latex_name(identity) + r"\]")
        for field in ("execution_view", "uncertainty_scope", "branch", "prediction_unavailable_reason"):
            if row.get(field) is not None:
                tex.append(r"\noindent " + latex_name(field + ": " + json.dumps(row[field], ensure_ascii=False)) + r"\par")
        for coordinate in ("public_latex", "latex"):
            if row.get(coordinate):
                tex.append(r"\[" + row[coordinate] + r"\]")
        if not row.get("latex"):
            tex.append(r"\[" + latex_name(row["display_status"]) + r"\]")
        for parameter in row["parameters"]:
            line = (f"  {parameter['name']} = {parameter['value']!r}; unit={parameter.get('unit') or 'unknown'}; "
                    f"role={parameter.get('role')}; tied_to={parameter.get('tied_to')}; "
                    f"bounds={parameter.get('bounds')}; origin={parameter.get('origin')}")
            for field in ("native_value", "normalization_group", "normalization_norm"):
                if field in parameter:
                    line += f"; {field}={parameter[field]!r}"
            text.append(line)
            tex.append(r"\[" + latex_name(line.strip()) + r"\]")
        text.extend(template_lines(templates.get(row["candidate_id"])))
        text.extend([*row["semantic_notes"], ""])
        tex.extend(r"\noindent " + latex_name(note) + r"\par" for note in row["semantic_notes"])
    (details / "equations.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    (details / "equations.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def _write_readme(view, tables, parameters, figures, include_html):
    """Describe the saved evidence actually emitted into the staged tables."""
    directory = tables.parent
    shown = set(view.get("display_ids", []))
    card_by_id = {card["id"]: card for card in view["candidates"]}
    pairs = view.get("pairs", [])

    readme = [str(view["question"]), f"Purpose: {view.get('purpose') or 'not recorded'}",
              f"Selection rows: {view.get('selection_rows', 'not recorded')} (saved observations)",
              view.get("display_rule", "Stored display subjects"), "", "Methods and Selection representatives"]
    attempts = {}
    for card in view["candidates"]:
        key = (card.get("method"), card.get("seed"))
        if key not in attempts or card["id"] in shown:
            attempts[key] = card
    for (method, seed), card in attempts.items():
        source = card.get("source") or {}
        lead = f"  {method}, seed {seed}: {source.get('status', 'not recorded')}"
        if source.get("requested_max_nodes") is not None:
            readme.append(f"  {method}, seed {seed}: source-input AST limit={source['requested_max_nodes']} nodes; not native token count or slot-local size.")
        budget = _source_budget(card, card_by_id)
        families = budget.get("families", [])
        if families:
            counts = {}
            for family in families:
                status = family.get("fit_status", "not_recorded")
                counts[status] = counts.get(status, 0) + 1
            admitted = sum(row.get("included") is True for row in families)
            readme.append(f"  {method}: {admitted}/{len(families)} family occurrences admitted before fit; fit states={counts}. "
                          "Details: tables/search_families.csv. Admission is not a completed fit; a finite result is not solver convergence.")
            if budget.get("function_aliases"):
                readme.append(f"  Native function names: {budget['function_aliases']}")
        if card["id"] not in shown:
            readme.append(lead + "; no displayed representative" + (f" ({source['reason']})" if source.get("reason") else ""))
            continue
        metrics = card.get("selection") or {}
        score = metrics.get("rmse")
        score_text = f"{score:.6g}" if score is not None else "unavailable"
        group_count = len(card.get("selection_groups", {}))
        readme.append(f"{lead}; {card['id']}; eligible={card.get('eligible')}; RMSE={score_text}; "
                      f"nodes={(card.get('complexity') or {}).get('nodes')}; groups={group_count or 'not declared'}")
    if (tables / "paired_response.csv").is_file():
        readme.extend(["", "Observed paired changes: tables/paired_response.csv shows level and change RMSE with pair coverage."])
    if (tables / "quantities.csv").is_file():
        readme.extend(["", "Saved question results: tables/quantities.csv and equations.txt. The details column retains each complete question.",
                       "Status, actual scope, request, assumptions and fit identity are saved evidence; "
                       "missing scope is unrecorded."])
    if any(parameter.get("normalization_group") is not None for parameter in parameters):
        readme.extend(["", "Native normalization columns in parameters.csv describe export history, "
                       "not new physical constraints or a refit of current coefficients."])
    if (tables / "interpretation_conditions.csv").is_file():
        readme.extend(["", "Formula conditions on frozen Train and Selection rows: tables/interpretation_conditions.csv.",
                       "Operand validity and whole-prediction validity are separate. Boundary distances are sampled in operand units."])
    if (tables / "interpretation_terms.csv").is_file():
        readme.append("Requested formula-part evaluations: tables/interpretation_terms.csv.")
    if (tables / "rational_intervals.csv").is_file():
        readme.extend(["", "Requested exact rational interval audit: tables/rational_intervals.csv.",
                       "The certificate concerns frozen equations in exact real arithmetic. "
                       "IEEE finiteness, conditioning, target bounds and observational support are separate."])
    mismatched = sum((card.get("constraint_application") or {}).get("search_conditions_match") is False
                     for card in view["candidates"])
    if mismatched:
        readme.extend(["", f"{mismatched} candidates used other search conditions. Comparable Selection values use the common study conditions. "
                       "See search and evaluation requirement references in tables/candidates.csv."])
    if view.get("selection_pair_evidence"):
        readme.extend(["", "Representative differences: tables/selection_pair_rows.csv gives signed prediction differences, "
                       "observations and group/row IDs on the same Selection rows."])
    if (tables / "slice_pair_rows.csv").is_file():
        readme.extend(["", "Declared slice predictions: tables/slice_pair_rows.csv gives the saved left-minus-right difference "
                       "at each requested input point, with domain, prediction and difference validity.",
                       "Left and right prediction validity comes from the saved working-coordinate predictions. "
                       "Difference validity also accounts for public unit representation.",
                       "The rows describe formula disagreement at fixed inputs. Observed errors are reported separately."])
    if (tables / "input_distances.csv").is_file():
        readme.extend(["", "Nearest Train inputs by observation ID: tables/input_distances.csv.",
                       "Distances are dimensionless in Train-range-scaled public coordinates; "
                       "constant-axis changes and unavailable distances have separate fields. "
                       "Train scales and duplicate-design counts are in metadata/report.json."])
    if any(pair.get("selection_groups") or pair.get("selection_segments") for pair in pairs):
        readme.extend(["", "Tables selection_pair_groups.csv and selection_pair_segments.csv, when present, "
                       "give prediction RMS differences and left-minus-right MSE on the same Selection rows. "
                       "Positive MSE differences mean larger loss for the left equation. Groups, strata, "
                       "named regions and marginal Train ranges give descriptive subsets."])
    if view.get("simpler_alternatives"):
        readme.extend(["", "Tables simpler_alternatives.csv shows eligible lower-node Selection alternatives "
                       "on the same method/seed and applicable schema, with the error/size trade-off. "
                       "Rows are a descriptive Pareto front relative to the display representative."])
    if external := (view.get("audit") or {}).get("external_observations"):
        readme.extend(["", "External observation audit of frozen hypotheses",
                       f"  Source: {external['source']}",
                       f"  {external['n_rows']} observation rows, {external['n_groups']} groups; declared history: {external['history']}",
                       "  Recorded units, table hash and saved audit evidence: metadata/report.json"])
    if ranges := (view.get("audit") or {}).get("train_ranges"):
        counts = ranges["n_rows"]
        readme.append(f"  Audit rows by frozen Train ranges: within={counts['in_range']}, outside={counts['out_of_range']}, "
                      f"invalid input coordinates={counts['invalid_inputs']}. Marginal bounds in working inputs.")
    if (tables / "audit_metrics.csv").is_file():
        readme.extend(["", "Table audit_metrics.csv contains stored observation audit metrics by frozen hypothesis and subset."])
    if (tables / "audit_pair_metrics.csv").is_file():
        readme.extend(["", "Table audit_pair_metrics.csv compares the fixed pairs on the same observations within each recorded subset.",
                       "Signed contrasts use left minus right. Positive squared-error differences mean larger loss for the left equation."])
    if (tables / "audit_pair_rows.csv").is_file():
        readme.append("Table audit_pair_rows.csv contains the observation IDs, saved predictions and signed contrasts for those pairs.")
    readme.extend(["", "Results",
              "  equations.txt  Representative equations, terms and applicability",
              "  tables/  Candidate scores, constraints and graph data"]
    )
    if figures:
        readme.append("  figures/  Method folders with separate graphs and equation sheets")
    readme.append("Constraint columns project stored checks; empty means unrecorded, unknown is not safe. Domain proof safe concerns only declared-interval intermediate denominators, not monotonicity or IEEE finiteness; full evidence remains in native_check.")
    if include_html:
        readme.append("  report.html  Optional interactive view")
    readme += ["", "Reproduce or inspect",
               "  calculation/  Computation records, when generated in this run",
               "  comparisons/  Additional evaluations, when requested",
               "  metadata/  Machine-readable display data and file integrity index", "",
               f"Candidates: {len(view['candidates'])}", f"Output unit: {view.get('unit') or 'not recorded'}",
               f"Decision: {(view.get('decision') or {}).get('status') or 'not selected'}"]
    readme += ["", "Graphs and tables display saved calculation values without refitting or reselection.",
               "response_checks.csv: prepared/additional point checks, violation rates and units. Additional checks affect Selection, not independent Test.",
               "Invalid points are counted separately; absent evaluation points mean not evaluated, never globally valid."]
    readme += ["candidates.csv: Selection scores compare candidates; they are not independent Final scores.",
               "response_enforcement is the search-time effective mode, not permission to violate final admissibility checks.",
                 "Different adapter defaults/stages are not equivalent guarantees; not_recorded is not inferred.",
                 "run_status describes execution, not equation quality. run_wall_seconds is the entire discovery run",
               "including worker startup, search, export and recovery, excluding common Selection evaluation.",
               "It repeats for candidates from the same run: do not sum candidate rows. Blank means not recorded."]
    (directory / "README.txt").write_text("\n".join(readme) + "\n", encoding="utf-8")


def _write_output_data(view, *, output_dir, figures=True, include_html=False):
    """Export a materialized readout to reusable files, never to a new model.

    Same view as HTML/detached results. Adding a renderer does not change the
    evaluator, comparison, decision or persisted predictor contract.
    """
    from .data import digest, write_json
    from .equation_output import equation_rows, template_lines, template_rows

    directory = Path(output_dir)
    if directory.exists():
        raise ValueError("Output directory already exists; preserve earlier readout")
    view = normalize_report_data(view)
    equations = equation_rows(view)
    card_by_id = {card["id"]: card for card in view["candidates"]}
    shown = set(view.get("display_ids", []))
    candidate_numbers = {card["id"]: index for index, card in enumerate(view["candidates"], 1)}
    plot_data = None
    if figures:
        from .figure_output import build_plot_data

        plot_data = build_plot_data(view)
    directory.mkdir(parents=True, exist_ok=False)
    tables = directory / "tables"
    details = directory / "metadata"
    tables.mkdir()
    details.mkdir()
    write_json(details / "report.json", view, indent=None)
    if include_html:
        render_report_data(view, output=directory / "report.html")
    write_json(details / "equations.json", equations)
    parameters, quantities = _write_equation_tables(view, equations, candidate_numbers, card_by_id, tables)
    candidates = []
    constraints = []
    for card in view["candidates"]:
        metrics = card.get("selection") or {}
        conditions = card.get("constraint_application") or {}
        admission = (card.get("native_check") or {}).get("rational_domain_admission")
        proof = admission.get("proof") if isinstance(admission, dict) else None
        proof_status = proof.get("status") if isinstance(proof, dict) else None
        proof_stage = admission.get("stage") if isinstance(proof, dict) else None
        candidates.append({
            **{key: card.get(key) for key in ("id", "method", "kind", "variant", "seed", "eligible", "reason",
                                             "native_check", "source", "complexity", "syntax", "hypothesis")},
            "candidate_number": candidate_numbers[card["id"]],
            "run_status": (card.get("source") or {}).get("status"),
            "run_wall_seconds": (card.get("source") or {}).get("wall_seconds"),
            "response_enforcement": ((card.get("source") or {}).get("response_enforcement") or {}).get("effective", "not_recorded"),
            "response_enforcement_requested": ((card.get("source") or {}).get("response_enforcement") or {}).get("requested"),
            "response_enforcement_stage": ((card.get("source") or {}).get("response_enforcement") or {}).get("stage"),
            "partition": "Selection", "unit": view.get("unit"), "rmse": metrics.get("rmse"),
            "search_conditions_match": conditions.get("search_conditions_match"),
            "search_requirements_ref": conditions.get("search_requirements_ref"),
            "search_response_mode": conditions.get("search_response_mode"),
            "evaluation_requirements_ref": conditions.get("requirements_ref"),
            "mae": metrics.get("mae"), "r2": metrics.get("r2"),
            "metric_reason": metrics.get("reason"), "metrics": metrics,
            "selected": card["id"] == (view.get("decision") or {}).get("selected_id"),
            "decision_status": (view.get("decision") or {}).get("status"),
            "domain_proof_status": proof_status if isinstance(proof_status, str) else None,
            "domain_proof_stage": proof_stage if isinstance(proof_status, str) and isinstance(proof_stage, str) else None,
        })
        for index, check in enumerate(card.get("checks", [])):
            constraints.append(dict(candidate_id=card["id"], check_index=index, evidence=check,
                                    **{key: check.get(key) for key in ("name", "status", "required", "method")}))
    _write_csv(tables / "candidates.csv", candidates,
               ["id", "method", "kind", "variant", "seed", "eligible", "reason", "native_check", "source",
                "complexity", "syntax", "hypothesis", "partition", "unit", "rmse", "mae", "r2",
                "metric_reason", "metrics", "selected", "decision_status", "candidate_number",
                "search_conditions_match", "search_requirements_ref", "search_response_mode", "evaluation_requirements_ref",
                "run_status", "run_wall_seconds", "response_enforcement", "response_enforcement_requested", "response_enforcement_stage", "domain_proof_status", "domain_proof_stage"])
    _write_csv(tables / "constraints.csv", constraints, ["candidate_id", "check_index", "evidence", "name", "status", "required", "method"])
    response_rows = [{"candidate_id": card["id"], "engine": card.get("method"), **check}
                     for card in view["candidates"] for check in card.get("response_evaluation", [])]
    _write_csv(tables / "response_checks.csv", response_rows,
               ["candidate_id", "engine", "method", "point_origin", "name", "status", "reason", "data_role",
                "independence", "coordinates", "point_units", "response_bounds", "feature", "direction", "working_direction", "path_unit", "order", "sign", "bounds_scope", "n_points", "n_valid", "n_violating",
                "n_invalid", "violation_rate", "failure_rate", "rate_denominator", "max_violation",
                "max_finite_violation", "response_unit", "overlap_with_prepared_points", "points",
                "worst_point", "worst_response", "worst_prediction", "step", "tolerance"])
    templates = {card["id"]: card.get("template") for card in view["candidates"]}
    named_rows = [{"candidate_id": card["id"], "method": card.get("method"), **row}
                  for card in view["candidates"] for row in template_rows(card.get("template"))]
    if named_rows:
        _write_csv(tables / "template_parts.csv", named_rows,
                   ["candidate_id", "method", "section", "name", "formula", "declared_formula", "arguments",
                    "unit", "value", "parameters", "knowledge", "description", "coordinates", "status", "reason"])

    condition_rows, term_rows, interval_rows = [], [], []
    for card in view["candidates"]:
        for analysis in card.get("interpretations", []):
            identity = dict(candidate_id=card["id"], method=card.get("method"),
                            analysis_sha256=analysis.get("analysis_sha256"))
            for condition in analysis.get("conditions", []):
                fields = {key: value for key, value in condition.items() if key != "sample"}
                fields.setdefault("condition_text", condition_text(condition))
                if condition.get("source_formula"):
                    fields.setdefault("source_condition_text", condition_text(condition, source=True))
                if condition["sample"]:
                    condition_rows.extend(
                        {**identity, **fields, "partition": partition, **sample}
                        for partition, sample in condition["sample"].items()
                    )
                else:
                    condition_rows.append({**identity, **fields})
            term_rows.extend({**identity, **term} for term in analysis.get("terms", []))
            interval_rows.extend(
                {**item, **identity, "proof_method": item.get("method")}
                for item in analysis.get("rational_interval", [])
            )
    if condition_rows:
        _write_csv(tables / "interpretation_conditions.csv", condition_rows,
                   ["candidate_id", "method", "analysis_sha256", "equation_index", "operator_path", "path", "operator", "relation", "lower",
                    "upper", "formula", "coordinates", "condition_text", "source_formula", "source_condition_text",
                    "source_coordinates", "source_unavailable_reason", "unit", "dependency", "inputs", "parameters", "free_parameters",
                    "partition", "n_rows", "n_operand_finite", "n_guard_pass", "n_prediction_valid", "n_nonfinite_operand",
                    "n_violating", "minimum", "maximum", "nearest_boundary", "nonfinite_operand_sample_id",
                    "guard_violation_sample_id", "unavailable_reason"])
    if term_rows:
        _write_csv(tables / "interpretation_terms.csv", term_rows,
                   ["candidate_id", "method", "analysis_sha256", "name", "formula", "formula_coordinates", "reference_value",
                    "min", "max", "n_valid", "n_rows", "unit", "meaning"])
    if interval_rows:
        _write_csv(tables / "rational_intervals.csv", interval_rows,
                   ["candidate_id", "method", "proof_method", "analysis_sha256", "equation_index", "stage", "request",
                    "coordinates", "fixed_input_units", "output_unit", "status", "reason", "scope", "witness",
                    "checked_divisors", "monotonicity", "working_equation_sha256", "source_slice_equation_sha256",
                    "budgets", "arithmetic_operations", "detail"])

    pairs = view.get("pairs", [])
    _write_csv(tables / "pair_comparisons.csv", pairs,
               list(dict.fromkeys(["left", "right", *[key for pair in pairs for key in pair]])))
    if alternatives := view.get("simpler_alternatives"):
        _write_csv(tables / "simpler_alternatives.csv", alternatives,
                   ["representative_id", "alternative_id", "representative_n_nodes", "alternative_n_nodes",
                    "nodes_saved", "representative_rmse", "alternative_rmse", "rmse_increase", "unit",
                    "alternative_formula"])
    geometry_parts = [part for part in (
        view.get("selection_input_distance"), (view.get("audit") or {}).get("input_distance"),
    ) if part is not None]
    geometry_fields = ["input_distance", "input_distance_status", "outside_train_marginal_range",
                       "changed_train_constant_input"]
    if geometry_parts:
        _write_csv(
            tables / "input_distances.csv",
            ({"partition": part["partition"], **row} for part in geometry_parts for row in part["rows"]),
            ["partition", "sample_id", "group", *geometry_fields],
        )
    pair_fields = ["left", "right", "sample_id", "group", "inputs", "observed", "left_prediction",
                   "right_prediction", "left_valid", "right_valid", "unit", "left_minus_right",
                   "joint_prediction_valid", "working_difference_valid", "difference_valid", "difference_reason",
                   "squared_error_difference", "working_squared_error_difference_valid", "squared_error_difference_valid",
                   "squared_error_difference_reason", "paired_mse_difference_unit"]
    if selection_pairs := view.get("selection_pair_evidence"):
        forecasts = {cid: card["prediction_scatter"] for cid, card in card_by_id.items() if "prediction_scatter" in card}
        distance = view.get("selection_input_distance")
        _write_csv(tables / "selection_pair_rows.csv", _pair_rows(selection_pairs, forecasts, view.get("unit"), distance),
                   [*pair_fields, *(geometry_fields if distance is not None else [])])
    if slice_rows := view.get("slice_pair_rows"):
        _write_csv(tables / "slice_pair_rows.csv", slice_rows,
                   ["left", "right", "slice", "point_index", "feature", "inputs", "input_coordinates", "input_units",
                    "input_valid", "unit", "left_prediction", "right_prediction", "left_valid", "right_valid",
                    "joint_prediction_valid", "left_minus_right", "working_difference_valid", "difference_valid"])
    for key, label_fields in (("groups", ["group"]), ("segments", ["kind", "label"])):
        subsets = f"selection_{key}"
        if any(pair.get(subsets) for pair in pairs):
            _write_csv(tables / f"selection_pair_{key}.csv",
                       ({"left": pair["left"], "right": pair["right"], "unit": view.get("unit"), **subset}
                        for pair in pairs for subset in pair.get(subsets, [])),
                       ["left", "right", *label_fields, "n_rows", "n_prediction_valid", "n_difference_valid",
                        "prediction_rms_difference", "unit", "n_left_valid", "n_right_valid", "reason",
                        "paired_mse_difference", "paired_mse_difference_unit", "paired_mse_difference_reason"])
    if any(card.get("selection_groups") for card in view["candidates"]):
        _write_csv(tables / "selection_groups.csv",
                   ({"candidate_id": card["id"], "group": group, "unit": view.get("unit"), **metrics}
                    for card in view["candidates"] for group, metrics in card.get("selection_groups", {}).items()),
                   ["candidate_id", "group", "n_rows", "rmse", "mae", "r2", "reason", "unit"])
    audit = view.get("audit") or {}
    audit_rows = []
    partition = audit.get("partition") or ("External" if audit.get("external_observations") else "Final")
    for candidate_id, candidate in audit.get("rows", {}).items():
        identity = {"candidate_id": candidate_id, "partition": partition, "history": audit.get("history"),
                    "role": audit.get("role"), "unit": view.get("unit")}
        for scope, subsets in (
            ("all", {"all": candidate["target_metrics"]} if candidate.get("target_metrics") is not None else {}),
            *((key, candidate.get(key, {})) for key in ("strata", "train_range", "regions")),
        ):
            for label, metrics in subsets.items():
                support = (candidate.get("prediction_support") if scope == "all"
                           else candidate.get(f"{scope}_prediction_support", {}).get(label)) or {}
                audit_rows.append({
                    **identity, "scope": scope, "subset": label,
                    **({"coverage": candidate.get("coverage")} if scope == "all" else {}), **metrics,
                    "prediction_support": support.get("established"), "support_reason": support.get("reason"),
                })
    if audit_rows:
        _write_csv(tables / "audit_metrics.csv", audit_rows,
                   ["candidate_id", "partition", "history", "role", "scope", "subset", "unit", "n_rows", "n_valid",
                    "coverage", "rmse", "mae", "r2", "reason", "prediction_support", "support_reason"])
    audit_identity = {"partition": partition, "history": audit.get("history"), "role": audit.get("role"), "unit": view.get("unit")}
    if audit_pairs := audit.get("pairs"):
        pair_metrics = (
            {**audit_identity, "left": pair["left"], "right": pair["right"], "scope": scope, "subset": label, **values}
            for pair in audit_pairs for scope, label, values in [
                ("all", "all", pair),
                *(("group", subset["group"], subset) for subset in pair.get("groups", [])),
                *((subset["kind"], subset["label"], subset) for subset in pair.get("segments", [])),
            ]
        )
        _write_csv(tables / "audit_pair_metrics.csv", pair_metrics,
                   ["left", "right", "partition", "history", "role", "scope", "subset", "unit", "n_rows",
                    "n_left_valid", "n_right_valid", "n_prediction_valid", "n_difference_valid", "n_squared_error_difference_valid",
                    "coverage_left", "coverage_right", "common_coverage", "difference_coverage",
                    "prediction_rms_difference", "maximum_prediction_difference", "maximum_difference_sample_id", "maximum_difference_group",
                    "reason", "difference_reason",
                    "paired_mse_difference", "paired_mse_difference_unit", "paired_mse_difference_reason", "squared_error_difference_reason"])
    if audit_pairs_on_rows := audit.get("pair_evidence"):
        forecasts = {cid: row["prediction_scatter"] for cid, row in audit["rows"].items() if "prediction_scatter" in row}
        distance = audit.get("input_distance")
        _write_csv(tables / "audit_pair_rows.csv", ({**audit_identity, **row} for row in
                   _pair_rows(audit_pairs_on_rows, forecasts, view.get("unit"), distance)),
                   ["partition", "history", "role", "stratum", "regions", "train_range", *pair_fields,
                    *(geometry_fields if distance is not None else [])])
    response_cards = [card for card in view["candidates"] if card.get("response_validation")]
    if response_cards:
        _write_csv(tables / "paired_response.csv", (
            {"candidate_id": card["id"], "level_rmse": (card.get("selection") or {}).get("rmse"),
             "change_rmse": (card["response_validation"].get("metrics") or {}).get("rmse"),
             "reason": (card["response_validation"].get("metrics") or {}).get("reason"),
             **card["response_validation"]} for card in response_cards),
            ["candidate_id", "level_rmse", "change_rmse", "max_rmse", "unit", "n_valid_pairs", "n_pairs",
             "pairs", "observed_difference", "predicted_difference", "valid", "scope", "reason"])
    _write_equation_details(view, equations, templates, details)
    if plot_data is not None:
        from .figure_output import _render_figures

        # This directory is unpublished, so each finished figure can be written directly.
        _render_figures(plot_data, directory / "figures", table_dir=tables, metadata_dir=details,
                        per_method=True, staged=True)
    concise = [str(view["question"]), "", view.get("display_rule", "Stored display subjects"), ""]
    columns = view.get("columns", [])
    if (view.get("geometry") or {}).get("map") or any(
        column.get("scale", 1.0) != 1.0 or column.get("offset", 0.0) != 0.0 for column in columns
    ) or view.get("unit") != view.get("working_unit"):
        mappings = view.get("mappings", [])
        if mappings:
            concise.extend(["Frozen coordinate transformations", *mappings, ""])
    if not shown:
        concise.extend(["No eligible display equation for this comparison. See README.txt and tables/candidates.csv.", ""])
    for row in equations:
        if row["candidate_id"] not in shown:
            continue
        card = card_by_id[row["candidate_id"]]
        concise.extend([f"{row['method']} | {row['candidate_id']} | {row['component']}",
                        row.get("public_display_text") or row.get("public_text") or row.get("display_text") or row.get("text") or "Equation unavailable"])
        if row["member_index"] is not None:
            concise.append(f"Member {row['member_index']}; weight = {row['weight']!r}")
        if "active_inputs" in row:
            concise.append("Inputs used: " + (", ".join(row["active_inputs"]) or "constant expression"))
        for normalization in row.get("fixed_normalizations", []):
            center_role = f" ({normalization['center_role']})" if normalization["center_role"] else ""
            concise.append(
                f"Fixed Train input transform {normalization['formula']} "
                f"(center {normalization['center']!r} [{normalization['center_unit'] or 'unknown'}]{center_role}; "
                f"scale {normalization['scale']!r} [{normalization['scale_unit'] or 'unknown'}] as an increment)"
            )
        if row.get("domain_conditions"):
            concise.append("Applicability: " + ". ".join(row["domain_conditions"]) + ".")
        for analysis in card.get("interpretations", []):
            for proof in analysis.get("rational_interval", []):
                if row["component"] == "implicit_residual" or (
                    row["member_index"] is not None and row["member_index"] != proof["equation_index"]
                ):
                    continue
                request = proof["request"]
                monotonic = proof.get("monotonicity") or {}
                concise.append(
                    f"  Declared rational interval {request['column']} {request['interval']} "
                    f"[{request['unit'] or 'unit unverified'}]; divisor check {proof['status']} ({proof['reason']})"
                )
                if request.get("at"):
                    concise.append(f"    Fixed public inputs {request['at']}")
                if monotonic:
                    concise.append(
                        f"    Monotonicity {monotonic['direction']} {monotonic['status']} ({monotonic['reason']})"
                    )
            for condition in analysis.get("conditions", []):
                index = condition["equation_index"]
                if row["component"] == "implicit_residual" or (
                    row["member_index"] is not None and row["member_index"] != index
                ):
                    continue
                sample = condition["sample"].get("selection")
                if sample is None:
                    concise.append(
                        f"  {condition['operator']} operand {condition['path']} unavailable. {condition['unavailable_reason']}"
                    )
                    continue
                boundary = sample["nearest_boundary"]
                evidence = f", nearest boundary distance {boundary['distance']:.6g} at {boundary['sample_id']}" if boundary else ""
                concise.append(
                    f"  {condition['operator']} operand {condition['path']} {condition.get('source_condition_text') or condition.get('condition_text') or condition_text(condition)} "
                    f"[{condition['unit'] or 'unit unverified'}], {condition['dependency']}; "
                    f"Selection {sample['n_guard_pass']}/{sample['n_rows']} pass, "
                    f"finite range {sample['minimum']} to {sample['maximum']}{evidence}"
                )
        bounds = [f"{v['column']} {v['domain']} [{v.get('unit') or 'unknown'}]"
                  for v in (card.get("applicable_schema") or {}).get("variables", []) if v.get("domain") is not None]
        if bounds:
            concise.append("Declared working input bounds: " + ", ".join(bounds))
        if row["parameters"]:
            roles = sorted({str(p.get("role", "unknown")) for p in row["parameters"]})
            concise.append("Coefficients: " + ", ".join(f"{sum(str(p.get('role', 'unknown')) == role for p in row['parameters'])} {role}" for role in roles))
        dimensions = row.get("coefficient_unit_inference") or {}
        if dimensions.get("unknown_parameters"):
            concise.append("Coefficient dimensions remain unknown: " + ", ".join(dimensions["unknown_parameters"]))
        for relation in dimensions.get("unit_relations", []):
            concise.append(f"Coefficient-product dimension: powers={relation['powers']}; unit={relation['unit']}. "
                           "This does not identify individual coefficient units or physical parameters.")
        concise.extend(template_lines(templates.get(row["candidate_id"])))
        if row.get("reason"):
            concise.append("Status: " + str(row["reason"]))
        concise.append("")
    concise.append("Coefficient values use the saved working coordinates. Details: metadata/equations.txt")
    if quantities:
        concise.extend(["", "Saved question results; numerical completion and scientific support are separate."])
        for quantity in quantities:
            if quantity.get("kind") != "conditional_interval":
                concise.extend([
                    f"{quantity['candidate_id']} / {quantity.get('quantity', quantity.get('kind'))}: "
                    f"{quantity.get('status', 'not_recorded')} [{quantity.get('unit') or 'unknown'}]",
                    "  Saved result: " + json.dumps(quantity["details"], ensure_ascii=False),
                ])
                continue
            concise.extend([
                f"{quantity['candidate_id']} / {quantity.get('quantity')}: {quantity.get('status', 'not_recorded')}; "
                f"endpoints={quantity.get('endpoints')} [{quantity.get('unit') or 'unknown'}]; "
                f"confidence={quantity.get('confidence_level')}; estimand={quantity.get('estimand')}",
                "  Actual scope: " + json.dumps(quantity.get("scope", "not_recorded"), ensure_ascii=False)
                + "; inference policy: " + str(quantity.get("inference_policy_version", "not_recorded")),
                "  Request: " + json.dumps(quantity.get("request", "not_recorded"), ensure_ascii=False),
                f"  Assumptions: {quantity.get('assumptions', 'not_recorded')}; "
                f"fit={quantity.get('fit_artifact', 'not_recorded')}; sha256={quantity.get('fit_sha256', 'not_recorded')}",
            ])
            if "numerical_endpoints" in quantity:
                concise.append(f"  Feasible numerical endpoints: {quantity['numerical_endpoints']}; "
                               f"outer error bounds: {quantity.get('endpoint_error_bounds', 'not_recorded')}")
    (directory / "equations.txt").write_text("\n".join(concise) + "\n", encoding="utf-8")
    _write_readme(view, tables, parameters, figures, include_html)
    files = {path.relative_to(directory).as_posix(): digest(path) for path in sorted(directory.rglob("*"))
             if path.is_file()}
    write_json(details / "output_index.json", dict(
        layout_version=3,
        scope="Presentation files from one saved readout; not a new evaluation, selection or predictor bundle.",
        study_sha256=view.get("study_sha256"), comparison_sha256=view.get("comparison_sha256"),
        decision_sha256=view.get("decision_sha256"), files=files,
        unavailable=(plot_data or {}).get("unavailable", []),
        coefficient_scope="Values, bounds and units are the original working-coordinate coefficients.",
        latex_scope="Native results without an explicit formula retain their saved output and reason.",
        csv_scope="Potential spreadsheet-formula text is apostrophe-prefixed; exact original strings remain in JSON.",
        formula_size_scope="Display expands bounded local definitions/polynomial blocks; large formulas may need manual layout in TeX.",
    ))
    return directory


def export_outputs(comparison_dir, *, output_dir, figures=True, include_html=False, representatives_only=False, **view_options):
    """Comparison or verified detached result to text/LaTeX/tables/plot files."""
    return export_output_data(load_report_view(comparison_dir, **view_options), output_dir=output_dir,
                              figures=figures, include_html=include_html, representatives_only=representatives_only)
