"""Frozen prediction validation and atomic CSV inference output."""

from __future__ import annotations

import json
import os
from copy import deepcopy
from pathlib import Path

import numpy as np

from .constraints import dimensions
from .data import input_variables, validate_model_coordinates
from .expressions import inspect_equation
from .parameters import validate_coefficient_values
from .units import (
    UNIT_RESOLVER,
    declared_unit_labels,
    freeze_unit_definitions,
    output_difference,
    quantity_conversion,
    quantity_role,
    unit_policy,
)

EQUATION_CHECK_POLICY = "unit-relations-and-roles/v6"


def _frozen_units(schema, equation, *, reading=False):
    """Freeze saved coordinates and domain code; readers never add runtime bindings."""
    # Reading validates the frozen object without copying or changing shared
    # provenance. A new writer owns an editable, data-only schema projection.
    result = schema if reading else json.loads(json.dumps(schema, allow_nan=False))
    if not reading:
        from .domains import freeze_region

        if result.get("input_geometry") is not None:
            result["input_geometry"]["domain"] = freeze_region(result["input_geometry"]["domain"])
        if result.get("execution_domain") is not None:
            result["execution_domain"] = freeze_region(result["execution_domain"])
    coordinates = result.get("unit_coordinates") or {}
    if not reading:
        result["unit_coordinates"] = coordinates
    labels = set(declared_unit_labels({"schema": schema, "equation": equation}))
    if reading:
        from .domains import check_region_definition

        pending = [(result.get("input_geometry") or {}).get("domain"), result.get("execution_domain")]
        while pending:
            region = pending.pop()
            if region is None:
                continue
            if region["kind"] == "extension":
                if "implementation" not in region:
                    raise ValueError("Saved extension domain requires frozen implementation fingerprints")
                check_region_definition(region, region["columns"])
            elif region["kind"] == "intersection":
                pending.extend(region["regions"])
            elif region["kind"] == "pullback":
                pending.append(region["source_domain"])
        if (coordinates.get("unit_resolver") != UNIT_RESOLVER
                or not isinstance(coordinates.get("unit_definitions"), dict)
                or labels - coordinates["unit_definitions"].keys()):
            raise ValueError("Saved quantities require the current frozen unit resolver and definitions")
    else:
        coordinates.setdefault("unit_resolver", UNIT_RESOLVER)
        with unit_policy(result):
            coordinates["unit_definitions"] = {
                **coordinates.get("unit_definitions", {}), **freeze_unit_definitions(labels),
            }
    with unit_policy(result):
        # A new raw declaration may name public units without prepared maps.
        # Freeze its actual conversion here, before saving/binding; readers and
        # equation output must use the same saved map as numerical execution.
        for definition in [*input_variables(result), result.get("target", {})]:
            column = definition.get("column")
            public = result.get("public_units", {}).get(column, definition.get("unit"))
            role = quantity_role(definition)
            if not reading and role is not None:
                # Explicit difference-unit declarations already fix this role.
                # Keep it with the frozen definition for every later consumer.
                definition["coordinate_role"] = role
            record = coordinates.get("columns", {}).get(column)
            if record is not None and not reading:
                record.setdefault("origin", "unit")
            if (column is not None and public != definition.get("unit")
                    and column not in coordinates.get("columns", {})):
                if reading:
                    raise ValueError("Saved source coordinate conversion is not frozen: " + column)
                scale, offset = quantity_conversion(public, definition.get("unit"), role)
                coordinates.setdefault("columns", {})[column] = {
                    "source_unit": public, "problem_unit": definition.get("unit"), "scale": scale, "offset": offset,
                    "coordinate_role": role, "origin": "unit",
                }
    return result


def _bound_schema(record, schema, equations, *, metadata=None, reading=False):
    """Resolve a declaration identically for binding and saved-data comparison.

    Reading validates existing frozen units/domain fingerprints; only the
    fresh resolved schema receives the execution policy used by the writer.
    No extension is initialized and no Prediction is constructed here.
    """
    from .coordinates import _affine_array, resolve_prediction_schema
    from .domains import check_region_definition

    resolved = resolve_prediction_schema(record, schema)
    # An explicitly declared working-domain restriction is additional to the
    # geometry's derived execution region. Rebinding must retain both without
    # nesting the same restriction again at every declaration/Prediction hop.
    regions = []

    def contains(region, restriction):
        return region == restriction or (region.get("kind") == "intersection"
            and any(contains(child, restriction) for child in region["regions"]))

    source = record.get("applicable_schema") or record.get("source_schema") or record
    declared = (resolved.get("execution_domain"), source.get("execution_domain"), schema.get("execution_domain"))
    pending = [(region, [v["column"] for v in resolved["variables"]]) for region in declared if region is not None]
    while pending:
        region, columns = pending.pop()
        if not isinstance(region, dict) or region.get("columns") != columns:
            raise ValueError("Execution domain needs a region with the exact working column order")
        if region.get("kind") == "intersection":
            children = region.get("regions")
            if not isinstance(children, list) or not children:
                raise ValueError("Execution-domain intersection needs nonempty regions")
            pending.extend((child, columns) for child in children)
        elif region.get("kind") == "pullback":
            original = region.get("source_domain")
            if not isinstance(original, dict) or not isinstance(original.get("columns"), list):
                raise ValueError("Execution-domain pullback needs its original source region")
            _affine_array(region.get("inverse"), len(columns), len(original["columns"]))
            pending.append((original, original["columns"]))
        else:
            check_region_definition(region, columns)
    for region in declared:
        if region is None or any(contains(saved, region) for saved in regions):
            continue
        regions = [saved for saved in regions if not contains(region, saved)]
        regions.append(deepcopy(region))
    if len(regions) > 1:
        resolved["execution_domain"] = {
            "kind": "intersection", "columns": [v["column"] for v in resolved["variables"]], "regions": regions}
    else:
        resolved["execution_domain"] = regions[0] if regions else None
    resolved = _frozen_units(resolved, {"equations": equations, "metadata": metadata or {}}, reading=reading)
    if resolved.get("equation_check_policy") is None:
        resolved["equation_check_policy"] = EQUATION_CHECK_POLICY
    if resolved["equation_check_policy"] != EQUATION_CHECK_POLICY:
        raise ValueError("Unsupported saved equation check policy: " + repr(resolved["equation_check_policy"]))
    return resolved


def validate_prediction(schema, equations, *, subject=None, reading=False):
    """Validate frozen coordinates, quantity roles and every prediction equation."""
    from .equation_templates import validate_template_binding

    if not equations:
        raise ValueError("Saved output has no X-only prediction")
    if not isinstance(schema.get("target"), dict):
        raise ValueError("Prediction requires an explicit target quantity, with unknown unit declared as null")
    policy = schema.get("equation_check_policy")
    if not reading and policy is None:
        schema["equation_check_policy"] = policy = EQUATION_CHECK_POLICY
    if policy != EQUATION_CHECK_POLICY:
        raise ValueError(f"Unsupported saved equation check policy: {policy!r}")
    validate_model_coordinates(schema)
    record = subject.get("prediction", {}) if subject is not None else {}
    if record and schema != record.get("applicable_schema"):
        raise ValueError("Saved prediction schema differs from its frozen applicable_schema")
    with unit_policy(schema):
        for field in ("variables", "target"):
            if field not in record:
                continue
            original = record[field] if field == "variables" else [record[field]]
            execution = schema[field] if field == "variables" else [schema[field]]
            if (len(original) != len(execution) or any(
                a.get("column") != b.get("column") or (field == "variables" and a.get("id") != b.get("id"))
                for a, b in zip(original, execution, strict=True)
            )):
                raise ValueError("Saved prediction schema differs from its bound input/target order")
            for a, b in zip(original, execution, strict=True):
                role = quantity_role(a)
                if role != quantity_role(b):
                    raise ValueError("Saved prediction schema differs from its bound quantity roles")
                scale, offset = quantity_conversion(a.get("unit"), b.get("unit"), role)
                if not np.isclose(scale, 1., rtol=1e-14, atol=0) or offset != 0:
                    raise ValueError("Saved prediction schema differs from its bound unit coordinates")
    ids = [v["id"] for v in schema["variables"]]
    columns = [v["column"] for v in schema["variables"]]
    if len(set(ids)) != len(ids) or len(set(columns)) != len(columns):
        raise ValueError("Invalid model feature schema")
    if schema.get("feature_ranges") is not None:
        ranges = np.asarray(schema["feature_ranges"], dtype=float)
        if (ranges.shape != (len(ids), 2) or not np.isfinite(ranges).all()
                or (ranges[:, 0] > ranges[:, 1]).any()):
            raise ValueError("Invalid model feature ranges")
    with unit_policy(schema):
        for equation in equations:
            inspect_equation(equation, schema["variables"])
            validate_coefficient_values(equation)
            validate_template_binding(equation, schema["variables"])
            status, reasons = dimensions(equation, schema["variables"], schema.get("target", {}))
            if status == "fail":
                prefix = "Stored model has a" if reading else "Cannot save a"
                raise ValueError(prefix + " known unit-coordinate mismatch: " + "; ".join(reasons))


def _prediction_readme(info, rows):
    """Read the saved execution evidence; never predict, fit or audit again."""
    from .equation_output import equation_outputs
    from .hypotheses import prediction_equations

    operation = info["operation"]
    names = {"point_prediction": "新入力のtarget点予測", "response_difference": "新入力の二点間のtarget予測差",
             "relation_residual": "観測targetを含む陰関係のraw残差", "observation_interval": "校正済みの新観測区間"}
    consumed, record = info["consumed_inputs"], info.get("record") or {}
    lines = [names[operation], "", "このREADMEは保存infoと行結果の読解案内です。予測・fit・採点・採用を追加実行しません。",
             "受渡しは README.txt・inputs.csv・predictions.csv・prediction_info.json の4fileを一組にします。",
             "", "計算した対象と状態:",
             "選んだ持出し名: " + str(info["input_artifact"]["selected_subject"] or "個別の保存ファイル"),
             "対象の保存参照: " + json.dumps(info.get("subject") or {"artifact_sha256": info["input_artifact"]["sha256"]}, ensure_ascii=False),
             "実行view: " + json.dumps(record.get("execution_view") or {"name": "residual" if operation == "relation_residual" else "value"}, ensure_ascii=False)]
    equations = [info["equation"]] if info.get("equation") is not None else prediction_equations(record)
    for index, equation in enumerate(equations[:10]):
        output = equation_outputs(equation, info["schema"], residual=operation == "relation_residual", include_parts=False)
        lines.append("保存式" + (" " + str(index) if len(equations) > 1 else "") + ": " + str(output["public_text"] or output["text"]))
        for parameter in output["parameters"]:
            lines.append("  係数 " + parameter["name"] + " = " + str(parameter.get("value")) + " [" + str(parameter.get("unit")) +
                         "] / " + str(parameter.get("role")) + "（保存working係数座標）")
        guards = output["public_domain_conditions"] or output["domain_conditions"]
        if guards:
            lines.append("  元の演算guard [" + ("public" if output["public_domain_conditions"] else "working") + "]: " + "; ".join(guards))
    if record.get("kind") == "ensemble":
        lines.append("各成分の重みと全ASTはinfo.record.membersを参照します。保存viewを実行し、成分を再選択していません。")
    if len(equations) > 10:
        lines.append("10式まで表示。残りの保存成分・重み・係数はprediction_info.jsonに保持します。")
    lines.extend(["", "実際に使った入力:", "公開入力の値と全行順: inputs.csv / " + str(consumed["n_rows"]) + "行",
                  "保存列順: " + json.dumps(consumed["columns"], ensure_ascii=False),
                  "公開入力の実単位: " + json.dumps(consumed["input_units"], ensure_ascii=False),
                  "観測target: " + (str(consumed["target_column"]) + " [" + str(consumed["target_unit"]) + "]" if consumed["target_column"] else "使っていません（未使用target/extra列は同梱しません）"),
                  "識別子列: " + (json.dumps(consumed["identifier_columns"], ensure_ascii=False) + "（入力の文字列を保持）"
                                  if consumed["identifier_columns"] else "入力になし。観測IDを作成していません"),
                  "位置専用列: " + str(consumed["row_position_column"] or "なし") + "（あれば特徴や観測IDではありません）",
                  "行対応: inputs.csvのデータ行を0から数えた順序を保持。点値/残差/区間の出力行iは入力行i、pairのleft_row_index/right_row_indexは入力行位置です。",
                  "inputs.csv SHA256: " + consumed["sha256"],
                  "元入力の由来: " + str(info["input_observations"]["path"]) + " / SHA256 " + info["input_observations"]["sha256"],
                  "", "計算結果:", "全値・mask・理由: predictions.csv / " + str(info["n_output_rows"]) + "行",
                  "predictions.csv SHA256: " + info["predictions_sha256"],
                  "出力量の単位: " + str(info["output_unit"]) + " / role: " + str(info["output_quantity_role"]),
                  "working_predictionの単位: " + str(info["working_prediction_unit"]) + "（公開点の単位とは区別）"])
    if operation == "response_difference":
        lines.extend(["差の向き: 第2点−第1点（right−left）。", "左右の公開点の単位: " + str(info["response_operand_unit"]),
                      "差の計算: " + info["response_calculation"], "用途: " + info["response_meaning"]])
    elif operation == "relation_residual":
        quantity = info["residual_quantity"]
        lines.extend([info["residual_meaning"], info["residual_unit_meaning"],
                      "残差単位の状態: " + str(quantity["unit_status"]) + " / 理由: " + str(quantity["unit_reason"]),
                      "raw値に対応する単位定義: " + json.dumps(quantity["unit_definition"], ensure_ascii=False)])
    elif operation == "observation_interval":
        calibration = info["interval"]
        lines.extend(["観測区間の条件: " + str(info["interval_meaning"]),
                      "保存校正: " + json.dumps({key: calibration.get(key) for key in (
                          "calibration_sha256", "alpha", "exchangeability", "observation_model", "coverage_scope",
                          "calibration_support", "limits")}, ensure_ascii=False),
                      "interval_validは保存校正に基づく端点の有限実行です。新入力の交換可能性や被覆を確認した値ではありません。"])
    lines.extend(["", "結果の先頭10行（全値はCSV）:"])
    preview = [key for key in (*consumed["identifier_columns"], "pair_index", "left_sample_id", "right_sample_id", "left_row_index", "right_row_index",
                               "prediction", "difference", "residual", "lower", "upper", "valid", "interval_valid", "invalid_reason") if key in rows]
    lines.append(rows.loc[:, preview].head(10).to_csv(index=False).rstrip())
    reasons = {}
    for index, reason in enumerate(rows.invalid_reason if "invalid_reason" in rows else []):
        if isinstance(reason, str) and reason:
            reasons.setdefault(reason, []).append(index)
    labels = {"outside_declared_input_domain": "元の宣言入力域外",
              "outside_declared_execution_input_domain": "保存された実行入力域外",
              "input_domain_membership_unresolved": "元の宣言入力域への所属を確定できない",
              "input_coordinate_unrepresentable": "入力または座標変換の数値表現不能",
              "input_chart_cannot_preserve_source": "計算座標で元の入力を保持できない",
              "outside_frozen_experiment_group": "凍結実験ラベルと一致しない行",
              "frozen_prediction_view_undefined_or_unrepresentable": "凍結した式/viewが未定義または数値表現不能",
              "observed_target_coordinate_unavailable": "観測targetが非有限、または座標変換不能",
              "target_domain_membership_unresolved": "元の宣言目的値域への所属を確定できない",
              "frozen_residual_undefined_or_unrepresentable": "凍結した残差が未定義または数値表現不能",
              "outside_declared_target_domain": "保存target域外", "public_output_coordinate_unrepresentable": "公開出力座標へ変換不能",
              "invalid_pair_operand_or_unrepresentable_difference": "左右公開点が無効、または差の数値表現不能",
              "interval_endpoints_unrepresentable": "区間端点の数値表現不能"}
    lines.extend(["", "無効な出力行の理由:"] + (["保存された無効理由なし。これは精度・用途適合の合格ではありません。"] if not reasons else
        [labels.get(reason, reason) + " / " + reason + ": " + str(len(indices)) + "行 / 出力0-based行 " + str(indices[:10]) + (" ..." if len(indices) > 10 else "") for reason, indices in reasons.items()]))
    decision = info.get("use_decision") or {}
    lines.extend(["", "判断の限界:", "valid=Trueは凍結した対象の有限実行だけです。精度・共同支持・科学的妥当性・用途採用の合格ではありません。",
                  "先行段階が無効なら、未到達の後段は未実施のままです。Train各軸範囲の内側でも共同観測支持や精度を示しません。",
                  info["valid_meaning"], info["unknown_stages"], info["training_range_meaning"],
                  "保存された元判断: " + (json.dumps({key: decision.get(key) for key in ("status", "purpose", "reason", "use_scope")}, ensure_ascii=False) if decision else "同梱なし"),
                  "新入力の精度・共同支持・用途採用は未監査です。元の用途判断や校正条件は新入力の支持へ自動転用しません。",
                  "この4fileは計算結果と実使用入力の受渡しです。再計算にはinfo.input_artifactの同じ実行物と対応runtimeを別途保持します。元観測の推論再実行には元problem/観測/split/要求も必要です。",
                  "実行runtime: " + json.dumps(info["execution_runtime"], ensure_ascii=False)])
    return "\n".join(lines) + "\n"


def predict_csv(source, data, *, run_dir, subject=None, interval=False, units=None, output_unit=None, pairs=None,
                residual=False, target_unit=None, id_columns=(), unit_definitions=None):
    """Execute one frozen input and atomically save rows with their provenance.

    Explicit sample-ID pairs request second-minus-first point predictions only;
    they neither repeat an observed-response audit nor subtract marginal intervals.
    Present sample_id and every declared id_columns retain literal strings in
    both row files. Declared identifier columns must exist in the input CSV.
    """
    import tempfile

    from ._version import runtime_identity
    from .data import digest, input_variables, public_unit, read_observations, write_json
    from .execution_views import execution_group
    from .hypotheses import load_prediction
    from .implicit import load_relation
    from .prediction_intervals import COVERAGE_OBSERVATIONS, load_prediction_interval
    from .units import resolve_unit_definitions

    execution_runtime = runtime_identity()
    source, data, directory = Path(source).resolve(), Path(data).resolve(), Path(run_dir).resolve()
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(f"Prediction output already exists: {directory}")
    if (not isinstance(id_columns, (list, tuple))
            or any(not isinstance(column, str) or not column for column in id_columns)
            or len(set(id_columns)) != len(id_columns)):
        raise ValueError("id_columns must contain distinct nonempty names")
    if interval and pairs is not None:
        raise ValueError("Response pairs use point predictions; marginal intervals cannot define a difference interval")
    if residual and (interval or pairs is not None or output_unit is not None):
        raise ValueError("Relation residuals use their declared quantity, not prediction intervals or point differences")
    if target_unit is not None and not residual:
        raise ValueError("target_unit is for observed relation residuals only")
    if interval and subject is not None:
        raise ValueError("Choose one named point subject or the calibrated interval")
    reference = source / "result_manifest.json" if source.is_dir() and (source / "result_manifest.json").is_file() else (
        source / "interval.json" if source.is_dir() else source)
    files = {reference: digest(reference)}
    producer, integrity_scope = None, None
    if source.is_dir() and reference.name == "result_manifest.json":
        from .portable_results import _load_result_execution

        if subject is None and not interval:
            raise ValueError("Choose an executable named subject with subject=NAME or the packaged interval")
        model, producer, members = _load_result_execution(source, subject=subject, interval=interval, residual=residual)
        files.update({source / name: checksum for name, checksum in members.items()})
        integrity_scope = {"kind": "selected_execution_closure", "files": [reference.name, *members],
            "meaning": "Byte integrity and frozen bindings of the requested operation. Complete package verification uses load_result."}
    elif source.is_dir():
        if subject is not None or residual:
            raise ValueError("subject selects from a named result package")
        members = [source / name for name in ("prediction.json", COVERAGE_OBSERVATIONS)]
        files.update({member: digest(member) for member in members if member.is_file()})
        model, interval = load_prediction_interval(source), True
        if pairs is not None:
            raise ValueError("Response pairs require a point prediction, not an observation interval")
        integrity_scope = {"kind": "selected_execution_closure", "files": [path.name for path in files],
            "meaning": "Frozen interval, point rule and packaged observation-use history"}
    else:
        if subject is not None or interval:
            raise ValueError("subject/interval select from a named result package")
        model = load_relation(source) if residual else load_prediction(source)
    point = model.model if interval else model
    point_schema = point.schema
    definitions = None
    if unit_definitions is not None:
        definitions = resolve_unit_definitions(unit_definitions, existing=point_schema["unit_coordinates"]["unit_definitions"])
    group = execution_group(getattr(point, "record", {}) or {})
    group_columns = (group["column"],) if group is not None else ()
    features = input_variables(point_schema)
    feature_columns = [variable["column"] for variable in features]
    observed_target = point_schema["target"]["column"] if residual else None
    required_columns = (*group_columns, *feature_columns)
    target_columns = (observed_target,) if residual else ()
    frame, input_sha = read_observations(
        data, identifiers=id_columns, optional_identifiers=("sample_id",),
        columns=(*id_columns, *required_columns), optional_columns=target_columns,
        literal_columns=(*required_columns, *target_columns), checksum=True,
    )
    identifiers = [column for column in dict.fromkeys(("sample_id", *id_columns)) if column in frame]
    with unit_policy(point_schema, definitions=definitions):
        if residual:
            rows = model.residual_rows(frame, units=units, target_unit=target_unit)
        else:
            rows = model.evaluate_rows(frame, units=units, output_unit=None if pairs is not None else output_unit)
        execution_unit_definitions = freeze_unit_definitions([*(units or {}).values(), target_unit, output_unit])
    operation = "relation_residual" if residual else "observation_interval" if interval else "point_prediction"
    if pairs is not None:
        if (not isinstance(pairs, list) or not pairs or any(not isinstance(pair, (list, tuple)) or len(pair) != 2
                or any(not isinstance(value, str) or not value for value in pair) for pair in pairs)):
            raise ValueError("Response pairs need a nonempty list of two sample IDs")
        if "sample_id" not in frame or not frame.sample_id.is_unique:
            raise ValueError("Response pairs require unique sample_id values in the input CSV")
        positions = {value: i for i, value in enumerate(frame.sample_id)}
        if any(value not in positions for pair in pairs for value in pair):
            raise ValueError("Response pair sample IDs must occur in the input CSV")
        with unit_policy(point_schema, definitions=definitions):
            output_difference(np.empty(0), point_schema, output_unit)
        operand_unit = public_unit(point.schema, point.schema["target"])
        difference_unit = output_unit if output_unit is not None else operand_unit
        working_unit = point.schema["target"].get("unit")
        paired = []
        for index, (left, right) in enumerate(pairs):
            a, b = positions[left], positions[right]
            with np.errstate(over="ignore", invalid="ignore"):
                working_difference = rows.working_prediction.iloc[b] - rows.working_prediction.iloc[a]
            difference = np.nan
            if rows.valid.iloc[a] and rows.valid.iloc[b] and np.isfinite(working_difference):
                try:
                    with unit_policy(point_schema, definitions=definitions):
                        difference = float(output_difference(working_difference, point_schema, output_unit))
                except ValueError:
                    pass
            valid = bool(rows.valid.iloc[a] and rows.valid.iloc[b] and np.isfinite(difference))
            paired.append({"pair_index": index, "left_sample_id": left, "right_sample_id": right,
                "left_row_index": a, "right_row_index": b, "left_prediction": rows.prediction.iloc[a],
                "right_prediction": rows.prediction.iloc[b], "left_valid": bool(rows.valid.iloc[a]),
                "right_valid": bool(rows.valid.iloc[b]), "left_invalid_reason": rows.invalid_reason.iloc[a],
                "left_working_prediction": rows.working_prediction.iloc[a],
                "right_working_prediction": rows.working_prediction.iloc[b], "working_difference": working_difference,
                "working_unit": working_unit, "operand_unit": operand_unit, "difference_unit": difference_unit,
                "right_invalid_reason": rows.invalid_reason.iloc[b], "difference": float(difference) if valid else None,
                "valid": valid, "invalid_reason": None if valid else "invalid_pair_operand_or_unrepresentable_difference"})
        import pandas as pd

        rows, operation = pd.DataFrame(paired), "response_difference"
    else:
        for column in reversed(identifiers):
            if column in rows:
                raise ValueError(f"Identifier column conflicts with a computed output: {column}")
            rows.insert(0, column, frame[column].to_numpy())
    consumed_columns = list(dict.fromkeys([*identifiers, *group_columns, *feature_columns, *([observed_target] if residual else [])]))
    consumed = frame.loc[:, consumed_columns].copy()
    position_column = None
    if not consumed_columns:
        position_column, suffix = "row_position", 0
        while position_column in frame.columns:
            suffix += 1
            position_column = "row_position_" + str(suffix)
        consumed[position_column] = np.arange(len(frame))
    consumed_info = {"file": "inputs.csv", "columns": list(consumed.columns), "feature_columns": feature_columns,
        "input_units": {variable["column"]: (units or {}).get(variable["column"], public_unit(point.schema, variable))
                        for variable in features},
        "unit_definitions": execution_unit_definitions,
        "target_column": observed_target,
        "target_unit": (target_unit if target_unit is not None else public_unit(point.schema, point.schema["target"])) if residual else None,
        "identifier_columns": identifiers, "row_position_column": position_column,
        **({"execution_group": group} if group is not None else {}),
        "n_rows": len(frame), "coordinates": "Original parsed input values and supplied units, before working-coordinate or geometry conversion",
        "row_mapping": "Zero-based parsed data-row order is preserved. Point/interval/residual row i uses input row i; pair left_row_index/right_row_index select these input positions. A row_position_column is positional metadata, not an observed sample ID or a feature"}
    if any(digest(path) != checksum for path, checksum in files.items()):
        raise ValueError("Prediction input artifacts changed during execution")
    if runtime_identity() != execution_runtime:
        raise ValueError("Prediction runtime payload changed during execution")
    residual_quantity = model.residual_quantity if residual else None
    record = getattr(point, "record", None)
    if residual:
        from .execution_views import bind_view

        record = bind_view(record, {"name": "residual", "settings": {}})
    info = {"operation": operation, "subject": (record or {}).get("subject"), "schema": point.schema,
        "record": record, "equation": getattr(point, "equation", None),
        "metadata": point.metadata,
        "prediction_unavailable_reason": getattr(point, "prediction_unavailable_reason", None),
        "requested_input_units": units, "requested_output_unit": output_unit,
        "requested_target_unit": target_unit, "requested_id_columns": list(id_columns),
        "output_unit": residual_quantity["unit"] if residual else output_unit if output_unit is not None else public_unit(point.schema, point.schema["target"]),
        "working_prediction_unit": None if residual else point.schema["target"].get("unit"),
        "output_quantity_role": residual_quantity["coordinate_role"] if residual else "difference" if pairs is not None else quantity_role(point.schema["target"]),
        "output_quantity_kind": None if residual else point_schema["target"].get("quantity_kind"),
        "residual_quantity": residual_quantity,
        "input_artifact": {"path": str(reference), "sha256": files[reference], "selected_subject": subject,
                           "files": [{"path": str(path), "sha256": checksum} for path, checksum in files.items()],
                           "integrity_scope": integrity_scope},
        "input_observations": {"path": str(data), "sha256": input_sha, "n_rows": len(frame)}, "n_output_rows": len(rows),
        "consumed_inputs": consumed_info,
        "response_pairs": pairs, "response_definition": "second minus first" if pairs is not None else None,
        "response_operand_unit": operand_unit if pairs is not None else None,
        "response_calculation": "Subtract the same execution's working values, then convert the signed difference; public operands retain their original unit and can round to the same value. Both public operands must be valid" if pairs is not None else None,
        "interval": model.metadata if interval else None, "source_runtime": producer, "execution_runtime": execution_runtime,
        "use_decision": point.metadata.get("decision"),
        "valid_meaning": "Finite frozen execution of this output only; not accuracy, joint support, adopted use or coverage",
        "residual_meaning": "Declared R(X,y) on supplied observed targets. Invalid rows retain their reasons and row positions" if residual else None,
        "residual_unit_meaning": residual_quantity["scale_meaning"] if residual else None,
        "use_meaning": "Saved decisions and calibration remain conditional on their original purpose/data; new execution adds no support",
        "training_range_meaning": "Working-coordinate marginal Train ranges only; not joint support",
        "unknown_stages": "Dependent stages after an invalid input or prediction view are untested",
        "interval_meaning": "Calibrated observation bounds, not coefficient intervals or conditional new-input coverage" if interval else None,
        "response_meaning": "Explicit new-input pair calculation; not a replay of the original observed-response audit or a causal effect" if pairs is not None else None}
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{directory.name}-", dir=directory.parent) as temporary:
        staged = Path(temporary) / "prediction"
        staged.mkdir()
        consumed.to_csv(staged / "inputs.csv", index=False)
        consumed_info["sha256"] = digest(staged / "inputs.csv")
        rows.to_csv(staged / "predictions.csv", index=False)
        info["predictions_sha256"] = digest(staged / "predictions.csv")
        write_json(staged / "prediction_info.json", info)
        with unit_policy(point.schema):
            (staged / "README.txt").write_text(_prediction_readme(info, rows), encoding="utf-8")
        os.replace(staged, directory)
    return directory
