"""Named, data-only equation handoff, independent of operational adoption.

The verified report owns the frozen subject collection. Export selects from that
collection; it never reconstructs a predictor from a rounded display equation.
"""

import csv
import io
import os
import tempfile
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path

from ._version import package_identity, runtime_identity
from .data import digest, read_json, value_digest, write_json
from .execution_views import verify_subject
from .hypothesis_storage import (
    bundle_subject_id,
    execution_record,
    read_hypotheses,
    record_state_digest,
    relation_subject_id,
    unpack_hypotheses,
    write_hypotheses,
)

MAX_RESULT_ENTRY_BYTES = 100_000_000
RESULT_SCHEMA = 12


def _runtime_requirements(schema):
    """Describe frozen execution dependencies without importing extension code."""
    extensions = {}
    pending = [(schema.get("input_geometry") or {}).get("domain"), schema.get("execution_domain")]
    while pending:
        region = pending.pop()
        if region is None:
            continue
        if region["kind"] == "intersection":
            pending.extend(region["regions"])
        elif region["kind"] == "pullback":
            pending.append(region["source_domain"])
        elif region["kind"] == "extension":
            from .domains import check_region_definition

            check_region_definition(region, region["columns"])
            implementation = region.get("implementation")
            if implementation is None:
                raise ValueError("Reusable extension domain has no frozen implementation")
            module = implementation["module"]
            if module in extensions and extensions[module] != implementation:
                raise ValueError("One reusable subject requires conflicting extension implementations")
            extensions[module] = deepcopy(implementation)
    return {"package": {"name": "ml-platform-symbolic", "version": package_identity()["version"]},
            "unit_resolver": (schema.get("unit_coordinates") or {}).get("unit_resolver"),
            "extensions": [extensions[module] for module in sorted(extensions)]}


def _reuse_operations():
    return {
        "read": "完成したreport.htmlは元project・Python・Node・native・ネットワークなしで閲覧できます。",
        "execute": "対象別・操作別の必要列、入力単位、guardと無効時の扱いを確認し、新CSVを計算します。README.txt・inputs.csv・predictions.csv・prediction_info.jsonを一組で保持します。二点差は元観測の応答監査の再実行ではなく、未値式は数値利用前に明示bindが必要です。",
        "new_study": "新しい観測・単位・分割を明示し、sourcesとrequest_templatesを新Studyへ渡します。元の支持は引き継ぎません。",
        "repeat_inference": "元観測での同じ推論には元problem・観測・split/Train・要求と該当解析環境が別途必要です。結果packageはそれらをすべて含みません。",
    }


def _reuse_runtime(producer=None):
    producer = runtime_identity() if producer is None else deepcopy(producer)
    if (not isinstance(producer, dict) or set(producer) != {"version", "payload_sha256", "runtime_files"}
            or producer["version"] != package_identity()["version"]
            or not isinstance(producer["payload_sha256"], str) or len(producer["payload_sha256"]) != 64
            or any(char not in "0123456789abcdef" for char in producer["payload_sha256"])
            or type(producer["runtime_files"]) is not int or producer["runtime_files"] <= 0):
        raise ValueError("Result needs its producer runtime fingerprint")
    return {"package": {"name": "ml-platform-symbolic", "version": package_identity()["version"]},
            "producer_runtime": producer,
            "installation": "結果を作成したruntimeのpayload SHA256は " + producer["payload_sha256"] +
                " です。送信者から同じruntimeのローカルsource/wheel配布物を取得し、SOURCE_MANIFEST.json.runtime または MANIFEST.json.runtimeをproducer_runtimeと照合します。"
                "導入後は python -m ml_platform_symbolic._version で実行payloadを確認できます。"
                "通常core Docker profileも使用できます。結果packageにPython環境・native資産は同梱しません。",
            "rendering": "新しいHTML/数式画像の生成にはマニュアル指定のNodeも必要です。完成HTMLの閲覧・保存式の実行には不要です。",
            "extensions": "対象別extensionsにある実装を信頼して明示導入・初期化します。読込は拡張codeを自動導入しません。"}


def _extension_initialization(runtime):
    extensions = runtime["extensions"]
    return ("from ml_platform_symbolic.domains import initialize_runtime_extensions\n"
            "# 下記の実装を信頼して別途導入した後、明示的に初期化します。\n"
            f"initialize_runtime_extensions({extensions!r})\n") if extensions else ""


def _formula_runtime(runtime, options):
    """Dependencies of the frozen mathematical request, including its right operands."""
    from .formula import _validate_declaration

    runtime = deepcopy(runtime)
    extensions = {value["module"]: value for value in runtime["extensions"]}
    for comparison in options.get("compare", []):
        if (not isinstance(comparison, dict) or set(comparison) - {"source", "tolerance", "domain"}
                or not isinstance(comparison.get("source"), dict)):
            raise ValueError("Formula replay needs the verified inline comparison declaration")
        _validate_declaration(comparison["source"])
        for implementation in _runtime_requirements(comparison["source"]["schema"])["extensions"]:
            module = implementation["module"]
            if module in extensions and extensions[module] != implementation:
                raise ValueError("Formula comparison requires conflicting extension implementations")
            extensions[module] = implementation
    runtime["extensions"] = [extensions[module] for module in sorted(extensions)]
    return runtime


def _interval_artifact(metadata, schema, view, *, catalog):
    """The calibrated interval is an execution artifact even without named points."""
    from .coordinates import input_variables
    from .data import public_unit

    decision = view.get("decision")
    if not isinstance(decision, dict) or not decision.get("selected_id"):
        raise ValueError("A packaged calibrated interval needs its frozen selected decision")
    card = _selected_subject(catalog, metadata["candidate_id"])
    if metadata["candidate_id"] != decision["selected_id"] or card.get("subject") != decision.get("subject"):
        raise ValueError("Packaged calibration differs from the displayed frozen subject")
    runtime = _runtime_requirements(schema)
    inputs = {variable["column"]: public_unit(schema, variable) for variable in input_variables(schema)
              if public_unit(schema, variable) is not None}
    next_action = ("from ml_platform_symbolic import predict_csv\n" + _extension_initialization(runtime) +
                   "# 新CSVの実際の入力単位へ変更し、未作成の保存先を指定します。\n"
                   f"input_units = {inputs!r}\n"
                   "result = predict_csv('received-result', 'new-input.csv', interval=True, units=input_units, "
                   "run_dir='interval-predictions')\nprint(result)\n")
    next_action += ("# README.txt・inputs.csv・predictions.csv・prediction_info.jsonを一組で保持します。\n"
                    "# 保存された校正条件に限る観測区間です。新CSVだけから精度・交換可能性は認定しません。")
    operation = _operation_guide("observation_interval", schema, card, view)
    operation.update(next_action=next_action, calibration={key: deepcopy(metadata.get(key)) for key in (
        "alpha", "exchangeability", "observation_model", "calibration_sha256", "coverage_scope", "limits")})
    return {"file": "interval/interval.json", "prediction_file": "interval/prediction.json",
            "subject_id": metadata["candidate_id"], "runtime": runtime, "input_units": inputs,
            "conditions": {key: deepcopy(metadata.get(key)) for key in (
                "alpha", "exchangeability", "group_column", "observation_model", "n_calibration_units",
                "calibration_sha256", "coverage_scope", "limits", "decision_sha256")},
            "next_action": next_action, "operation": operation}


def _subject_kind(record):
    """Use the same saved format for publication and not-yet-included actions."""
    from .hypotheses import prediction_equations

    if record.get("kind") == "formula_declaration":
        return "formula"
    if prediction_equations(record) and record.get("native_check", {}).get("passed") is not False:
        return "prediction"
    return "relation" if record.get("kind") == "implicit" else "record"


def _formula_subject(record, kind):
    """Resolve mathematical ability through its owner, within the saved loader."""
    from .formula import mathematical_declaration

    if kind not in {"formula", "prediction"} and not (kind == "record" and record.get("kind") == "native_result"):
        return None, "The saved format has no formula-analysis input"
    try:
        return mathematical_declaration(record), None
    except ValueError as error:
        return None, str(error)


def _subject_capabilities(record, kind):
    declaration, _ = _formula_subject(record, kind)
    formal = declaration is not None
    native_non_admission = formal and (declaration.get("source") or {}).get("native_admission") is not None
    return {"prediction": kind == "prediction",
            "formula_analysis": formal, "numerical_binding": formal and not native_non_admission,
            "relation_residual": kind == "relation" or (kind == "prediction" and record.get("kind") == "implicit")}


def _operation_guide(operation, schema, card, view, *, pairs=None):
    """Receiving instructions for one actual operation; no numerical execution."""
    from .coordinates import input_variables
    from .data import public_unit

    titles = {"point_prediction": "新しい入力でtargetの点値を計算する",
              "response_difference": "明示した二点のtarget予測差を計算する",
              "relation_residual": "観測targetを含めて陰関係の残差を計算する",
              "observation_interval": "同梱した校正で新観測の区間を計算する",
              "formula_analysis": "保存した式宣言で数学要求を解析する",
              "saved_record": "保存宣言を読む（数値実行物なし）"}
    csv_input = operation not in {"formula_analysis", "saved_record"}
    required = [{"column": v["column"], "role": "公開入力", "unit": public_unit(schema, v),
                 "declared_working_domain": deepcopy(v.get("domain")), "working_unit": v.get("unit"),
                 "domain_coordinates": "canonical source inputs before input geometry"} for v in input_variables(schema)] if csv_input else []
    if operation == "response_difference":
        required.insert(0, {"column": "sample_id", "role": "一意な文字列ID（pairの左右を指定）", "unit": None})
    if operation == "relation_residual":
        target = schema["target"]
        required.append({"column": target["column"], "role": "実際に観測したtarget", "unit": public_unit(schema, target),
                         "declared_working_domain": deepcopy(target.get("domain")), "working_unit": target.get("unit"),
                         "domain_coordinates": "canonical target"})
    columns = list(dict.fromkeys(row["column"] for row in required))
    example = io.StringIO()
    writer = csv.writer(example, lineterminator="\n")
    if csv_input:
        writer.writerow(columns or ["row_position"])
        ids = list(dict.fromkeys(identifier for pair in (pairs or [["before", "after"]]) for identifier in pair)) if operation == "response_difference" else [None]
        for i, identifier in enumerate(ids):
            writer.writerow([identifier if column == "sample_id" else "<" + column + "の実値>" for column in columns] if columns else [i])
    output = (card.get("residual") or {}).get("equation_output", {}) if operation == "relation_residual" else card.get("equation_output") or {}
    guards = output.get("public_domain_conditions") or output.get("domain_conditions") or []
    guard_rows = {(row.get("coordinates"), row.get("text")) for row in output.get("domain_condition_rows", [])}
    ensemble = card.get("kind") == "ensemble"
    if ensemble:
        guard_rows.update((row.get("coordinates"), row.get("text")) for member in card.get("members", [])
                          for row in (member.get("equation_output") or {}).get("domain_condition_rows", []))
    guard_role = "ensemble_member" if ensemble else "residual" if operation == "relation_residual" else "prediction"
    condition_refs = []
    for section in view["sections"]:
        for table in section["tables"]:
            if table["id"] != "subject_conditions":
                continue
            indices = [i for i, row in enumerate(table["rows"]) if row.get("subject_id") == card["id"] and
                       (row.get("condition_kind") != "式の実行guard" or not csv_input or
                        row.get("equation_role") == guard_role and (row.get("coordinates"), row.get("text")) in guard_rows)]
            if indices:
                condition_refs.append({"table_id": table["id"], "row_indices": indices})
    decision = view.get("decision") or {}
    same_decision = decision.get("selected_id") == card["id"]
    support = ("元の判断: " + str(decision.get("status")) + " / 目的: " + str(decision.get("purpose")) +
               " / 範囲: " + str(decision.get("use_scope") or decision.get("reason"))) if same_decision else "この対象の運用採用は同梱されていません。"
    support += " 新入力の有限実行は精度・共同支持・用途適合を確認しません。元観測の再推論・応答監査・因果効果の再現ではありません。"
    invalid = ("不正な列・文字列・ID・単位は操作全体を拒否します。数値の空欄/非有限、凍結domain・guard外、未定義の式は行を残してvalid=Falseと理由を保存し、後段未実施は空欄です。")
    if operation == "relation_residual":
        invalid = "観測target列も必須です。入力/targetの不正・非有限・凍結domain外・未定義残差があれば操作全体を拒否します。行を削除せず、target予測へ代用しません。"
    elif operation == "response_difference":
        invalid += " sample_idは全行で一意な非空文字列とし、指定した両IDが必要です。片側の公開点が無効なら差も無効です。"
    elif operation == "observation_interval":
        invalid += " 点が無効なら区間判定は未実施です。点が有限でも端点が非有限ならinterval_valid=Falseです。pairとの併用は拒否します。"
    elif not csv_input:
        invalid = "CSVは使いません。数値要求に必要な係数は明示bindし、未指定値や観測fitを補いません。" if operation == "formula_analysis" else "portableな数値予測器はありません。保存宣言の読取だけです。"
        declaration = (card.get("record") or {}).get("formal_declaration") or card.get("record") or {}
        if operation == "formula_analysis" and (declaration.get("source") or {}).get("native_admission") is not None:
            invalid = "CSVの数値Predictionはありません。nativeでの数値非受理を保つformal実数解釈の数学解析です。未値係数を仮値で補わず、bind_formulaや空のbindでも数値受理へ変更しません。"
    meanings = {"point_prediction": "保存した同じ係数状態・実行viewのtarget点値。working_predictionは同じ実行の変換前値です。",
                "response_difference": "第2点−第1点の点予測差。同じ実行のworking値で差を取り、差の単位へ変換します。左右点は元public単位です。周辺区間の差ではありません。",
                "relation_residual": "宣言したR(X,y)のraw残差。target誤差ではなく、Rの定数倍で尺度が変わるため別式の残差を無条件比較しません。",
                "observation_interval": "同梱した固定予測式と校正による新観測の区間。係数区間・構造確率・新入力条件付き被覆ではありません。",
                "formula_analysis": "保存式と明示した数学要求への回答。記号関係・数値点・係数族の命題を区別します。",
                "saved_record": "元の凍結宣言と保存根拠。数値実行や採用を付与しません。"}
    return {"id": operation, "title": titles[operation], "input_kind": "csv" if csv_input else "saved_formula" if operation == "formula_analysis" else "saved_record",
            "required_columns": required, "csv_header": example.getvalue().splitlines()[0] if csv_input else None,
            "csv_example": example.getvalue() if csv_input else None,
            "input_meaning": "<>を実際の値へ置き換える書式例です。列値は上の実単位で準備し、別単位ならコードのunits/target_unitも実単位へ変更します。未使用extra列は保存しません。入力列0の場合のrow_positionは行位置だけで、特徴や観測IDではありません。" if csv_input else "保存宣言と数学要求を使います。新しい観測CSVによるfitや元観測の再推論は実行しません。",
            "identifier": {"column": "sample_id", "required": operation == "response_difference",
                           "meaning": "pairの両端を選ぶ必須の一意文字列ID" if operation == "response_difference" else "CSVに含める場合だけ保存する任意の非空文字列ID。観測IDを自動生成しません。"},
            "guard_summary": ("単一ASTのguardではなく、保存した実行viewと各memberの元guardに依存します。各memberの式・重み・guardを確認します。重み0のmemberも無効値を隠しません。" if ensemble else
                              "; ".join(guards) or "演算の全中間値と結果が有限であること。追加の演算guardは保存されていません。"),
            "guard_coordinates": "各memberの保存座標" if ensemble else "public" if output.get("public_domain_conditions") else "working",
            "condition_refs": condition_refs,
            "domain_meaning": "列ごとの宣言域だけで適用域を決めません。この対象の凍結schemaのexecution_domain・入力geometry・target域と上の演算guardを保持します。元の探索/事後検査/推論条件は関連する条件表で段階別に確認します。",
            "selection_meaning": "保存された要求適格性: " + {True: "適格", False: "不適格", None: "判定なし"}[card.get("eligible")] +
                (" / 理由: " + str(card["reason"]) if card.get("reason") else "") + "。数値実行能力や運用採用とは別です。",
            "invalid_meaning": invalid, "output_meaning": meanings[operation], "support_meaning": support,
            "missing_parameters": [p["name"] for p in card.get("parameters", []) if p.get("value_status") == "unspecified"]}


def _catalog(view):
    from .report_data import REPORT_SCHEMA

    if view.get("schema_version") != REPORT_SCHEMA or not isinstance(view.get("subjects"), list):
        raise ValueError("Current result needs a verified report subject catalog")
    catalog = view["subjects"]
    if len({card["id"] for card in catalog}) != len(catalog):
        raise ValueError("Duplicate report subject identity")
    records, state_digests = unpack_hypotheses(view.get("hypotheses"), with_digests=True)
    indices = [card.get("record_index") for card in catalog]
    if (any(type(index) is not int for index in indices) or len(indices) != len(records)
            or set(indices) != set(range(len(records))) or any("record" in card for card in catalog)):
        raise ValueError("Report subjects must reference every frozen record exactly once")
    resolved = []
    for card in catalog:
        record = records[card["record_index"]]
        if (card.get("record_sha256") != state_digests[card["record_index"]]
                or card.get("subject") != record.get("subject")):
            raise ValueError("Report subject state differs from its frozen indexed record")
        resolved.append({**card, "record": record})
    return resolved


def _selected_subject(catalog, selector):
    matches = [card for card in catalog if selector in {card["id"], card.get("label")}]
    if len(matches) != 1:
        raise ValueError("Choose one displayed subject ID or unique stable label: " + str(selector))
    card = matches[0]
    if not isinstance(card.get("record"), dict):
        raise ValueError("Subject has no frozen declaration; no predictor is reconstructed from display text")
    return card


def _subject_record(card, view, *, evidence_digests=None):
    """Close the saved mathematical conditions without rewriting native state."""
    from .formula import coefficient_condition_metadata

    record = (deepcopy(card["record"]) if card["record"].get("kind") == "formula_declaration"
              else execution_record(card["record"], evidence_digests=evidence_digests))
    context = view.get("context") or {}
    if record.get("kind") == "native_result" and "constraint_application" in context:
        origin = record.setdefault("origin", {})
        origin["metadata"] = coefficient_condition_metadata(record, {
            **origin.get("metadata", {}), "constraint_application": deepcopy(context["constraint_application"])})
    return record


def _write_subject(directory, index, card, view, *, evidence_digests=None):
    from .formula import _validate_declaration, coefficient_condition_metadata
    from .hypotheses import Prediction, save_prediction

    record = _subject_record(card, view, evidence_digests=evidence_digests)
    kind = _subject_kind(record)
    path = directory / "subjects" / f"s{index:04d}.json"
    path.parent.mkdir(exist_ok=True)
    if kind == "formula":
        _validate_declaration(record)
        write_json(path, record, indent=None, max_bytes=20_000_000)
        receiving_id = None
    else:
        verify_subject(record)
        if kind == "prediction":
            metadata = {"source_id": card["id"], "source_record_sha256": card["record_sha256"],
                        "handoff": "Frozen scientific subject; inclusion is not operational adoption"}
            context = view.get("context") or {}
            if "constraint_application" in context:
                metadata["constraint_application"] = deepcopy(context["constraint_application"])
            metadata = coefficient_condition_metadata(record, metadata)
            if (view.get("decision") or {}).get("selected_id") == card["id"]:
                metadata.update(decision=deepcopy(view["decision"]), decision_sha256=view.get("decision_sha256"))
            save_prediction(path, Prediction(record, metadata))
            receiving_id = bundle_subject_id(path)
        else:
            write_hypotheses(path, [record], max_bytes=20_000_000 if kind == "relation" else MAX_RESULT_ENTRY_BYTES)
            receiving_id = relation_subject_id(path, record["id"]) if kind == "relation" else None
    return {
        "file": path.relative_to(directory).as_posix(), "kind": kind,
        "source_id": card["id"], "source_label": card.get("label"),
        "source_subject": deepcopy(record.get("subject")), "record_sha256": record_state_digest(record),
        "source_record_sha256": card["record_sha256"],
        "receiving_id": receiving_id, "capabilities": _subject_capabilities(record, kind),
        "runtime": _runtime_requirements(record.get("applicable_schema") or record["schema"]),
    }


def _next_action(alias, entry, inputs, target, *, individual=False, formula_options=None, response_pairs=None):
    """Complete examples for the actual saved unit; no second execution path."""
    kind, name = entry["kind"], repr(alias)
    filename = repr(Path(entry["file"]).name)
    if kind == "record" and formula_options is None:
        return ("from ml_platform_symbolic import load_result\n"
                f"record = load_result('received-result', load_predictors=False)['records'][{name}]\n"
                "print(record)  # 保存宣言の閲覧。portableな数値予測器はありません。")
    if kind == "formula" or formula_options is not None:
        loader = f"source = Path({filename})\n" if individual else (
            "package = Path('received-result')\n"
            "received = load_result(package, load_predictors=False)\n"
            f"source = package / received['manifest']['subjects'][{name}]['file']\n")
        return ("from pathlib import Path\n"
                "from ml_platform_symbolic import analyze_formula, load_result\n"
                + _extension_initialization(_formula_runtime(entry["runtime"], formula_options or {}))
                + loader
                + f"options = {formula_options or {}!r}\n"
                "analysis = analyze_formula({'source': str(source), 'options': options}, run_dir='new-formula-analysis')\n"
                "print(analysis)\n"
                "# 保存した式に上の数学要求を適用します。新しい数量/比較/pathの要求はoptionsへ明示します。\n"
                "# options未指定では構造解析だけです。元観測を使う推論の再実行ではありません。\n"
                + ("# 数値予測には未値係数をbind_formulaで明示束縛します。仮値やfitは補いません。"
                   if entry["capabilities"]["numerical_binding"] else
                   "# nativeで数値非受理のformal実数解釈です。数学解析専用でPredictionはありません。\n"
                   "# 未値係数は解析の宣言条件として明示します。bind_formulaや空のbindで数値受理へ変更できません。"))
    units = {row["column"]: row["public_unit"] for row in inputs
             if row.get("public_unit") is not None and (kind != "relation" or row["column"] != target["column"])}
    source = filename if individual else repr("received-result")
    selection = "" if individual else f", subject={name}"
    operation = f"predict_csv({source}, 'new-input.csv', run_dir='predictions', units=input_units{selection}"
    if kind == "relation":
        operation += f", residual=True, target_unit={target.get('unit')!r}"
    if response_pairs is not None:
        operation += ", pairs=pairs"
    return ("from ml_platform_symbolic import predict_csv\n"
            + _extension_initialization(entry["runtime"])
            + "# 新CSVの数値は下の入力単位で準備します。別単位なら実際の単位へ変更します。\n"
            f"input_units = {units!r}\n"
            + (f"# 新CSVのsample_id対へ明示的に変更します。元観測の応答監査・因果の再現ではありません。\npairs = {response_pairs!r}\n"
               if response_pairs is not None else "")
            + f"result = {operation})\nprint(result)\n"
            "# predictions/のREADME.txt・inputs.csv・predictions.csv・prediction_info.jsonを一組で保持します。\n"
            + ("# validは有限実行だけを表し、精度・共同支持・用途採用を保証しません。" if kind == "prediction" else
               f"# 観測target列{target['column']!r}も必要です。無効行があれば全体を拒否し、行を削除しません。"))


def _subject_operations(alias, entry, card, view):
    """Generate only the operation-specific instructions for this saved subject."""
    from .data import public_unit

    schema = card["record"].get("applicable_schema") or card["record"].get("schema") or view["context"]
    inputs = [row for section in view["sections"] for table in section["tables"] if table["id"] == "subject_inputs"
              for row in table["rows"] if row["subject_id"] == card["id"]]
    target = {**schema["target"], "unit": public_unit(schema, schema["target"])}
    options = next((deepcopy(item["request"]["options"]) for item in view.get("requests", [])
                    if item["request"].get("kind") == "formula" and item["request"].get("source_id") == card["id"]), None)
    response = ((view.get("decision") or {}).get("criteria") or {}).get("response_validation") or (
        view.get("context") or {}).get("response_validation") or {}
    pairs = deepcopy(response.get("pairs")) or [["before", "after"]]
    operations = []
    if entry["capabilities"]["prediction"]:
        operations.extend(["point_prediction", "response_difference"])
    if entry["capabilities"]["relation_residual"]:
        operations.append("relation_residual")
    if entry["capabilities"]["formula_analysis"]:
        operations.append("formula_analysis")
    if not operations:
        operations.append("saved_record")
    result = []
    for operation in operations:
        guide = _operation_guide(operation, schema, card, view, pairs=pairs)
        target_entry = {**entry, "kind": "relation"} if operation == "relation_residual" else entry
        kwargs = {"formula_options": (options or {}) if operation == "formula_analysis" else None,
                  "response_pairs": pairs if operation == "response_difference" else None}
        guide["next_action"] = _next_action(alias, target_entry, inputs, target, **kwargs)
        if entry["kind"] != "record" or operation == "formula_analysis":
            guide["file_next_action"] = _next_action(alias, target_entry, inputs, target, individual=True, **kwargs)
        result.append(guide)
    return result


def _quantity_actions(view, entries, *, catalog):
    """Link saved quantity answers to their actual frozen state and explicit files."""
    from .question_results import declared_quantities

    catalog = catalog if isinstance(catalog, dict) else {card["id"]: card for card in catalog}
    aliases = {entry["source_id"]: alias for alias, entry in entries.items()}
    requests = {item["id"]: item["request"] for item in view.get("requests", [])}
    tables = {table["id"]: table for section in view["sections"] for table in section["tables"]}
    actions, seen = [], set()
    for section in view["sections"]:
        for item in section["answer_items"]:
            for reference in item["answer_refs"]:
                table = tables[reference["table_id"]]
                for index in reference["row_indices"]:
                    row = table["rows"][index]
                    identifier, definition = row.get("quantity_id"), row.get("definition")
                    key = table["id"], index
                    if not isinstance(identifier, str) or not isinstance(definition, dict) or key in seen:
                        continue
                    seen.add(key)
                    source_id = row.get("subject_id")
                    if source_id is None:
                        sources = {requests[request_id].get("source_id") for request_id in section.get("request_ids", [])
                                   if request_id in requests and requests[request_id].get("kind") == "formula"}
                        source_id = next(iter(sources)) if len(sources) == 1 else None
                    target_id = row.get("fit_subject_id") or source_id
                    alias = aliases.get(target_id)
                    action = {"answer_ref": {"table_id": table["id"], "row_index": index},
                              "quantity_id": identifier, "source_subject_id": source_id, "target_subject_id": target_id,
                              "included_alias": alias, "file": entries[alias]["file"] if alias is not None else None,
                              "status": "unavailable", "reason": None, "next_action": None, "include_action": None,
                              "scope": "この保存係数状態で同じQの点値を式のみ再計算します。元観測のfit・区間推論や採用判断を再実行しません。"}
                    actions.append(action)
                    card = catalog.get(target_id)
                    if card is None:
                        action["reason"] = "この数量回答に単一の凍結対象状態が保存されていません。対象を推測しません。"
                        continue
                    record = card["record"]
                    kind = entries[alias]["kind"] if alias is not None else _subject_kind(record)
                    declaration, reason = _formula_subject(record, kind)
                    if declaration is None:
                        action["reason"] = "この保存対象の数学再解析は利用できません: " + reason
                        continue
                    quantity = {"definition": deepcopy(definition), "unit": row.get("unit")}
                    if row.get("coordinate_role") is not None:
                        quantity["coordinate_role"] = row["coordinate_role"]
                    quantities = declared_quantities({identifier: quantity})
                    runtime = _runtime_requirements(declaration["schema"])
                    preamble = ("from pathlib import Path\nfrom ml_platform_symbolic import analyze_formula, export_result, load_result\n"
                                + _extension_initialization(runtime))
                    if alias is None:
                        action.update(status="not_included", reason="回答に使ったこの状態の名前付き実行物は未同梱です。元の式を代用せず、下の明示選択で保存状態を持ち出します。")
                        preamble += (f"package = export_result('received-result', subjects={{'quantity_state': {target_id!r}}}, "
                                     "run_dir='quantity-state')\n")
                        selected = repr("quantity_state")
                    else:
                        action.update(status="included", reason=None)
                        preamble += "package = Path('received-result')\n"
                        selected = repr(alias)
                    code = (preamble + "received = load_result(package, load_predictors=False)\n"
                            + f"source = Path(package) / received['manifest']['subjects'][{selected}]['file']\n"
                            + f"quantities = {quantities!r}\n"
                            "analysis = analyze_formula({'source': str(source), 'options': {'quantities': quantities}}, "
                            "run_dir='new-quantity-values')\nprint(analysis)\n"
                            "# Qの式のみの点値計算です。元fit・CI・観測支持を作り直しません。\n"
                            "# 数学宣言を保ったQ解析です。未値は未値のまま、nativeの数値非受理も変えません。")
                    action["next_action" if alias is not None else "include_action"] = code
    return actions


def _safe_entries(directory, manifest, *, hash_files=None):
    from .reporting import OUTPUT_LAYOUT

    index_name, report_name = "metadata/output_index.json", "metadata/report.json"
    expected = {report_name, "report.html", index_name, "README.txt", "equations.txt", "tables/subjects.csv",
                "metadata/tables.json", "metadata/analysis_evidence.json", "metadata/analysis_evidence.txt",
                "metadata/equations.json", "metadata/equations.tex"}
    subjects = manifest.get("subjects")
    if not isinstance(subjects, dict):
        raise ValueError("Result needs an explicitly named subject collection")
    allowed = {f"subjects/s{index:04d}.json" for index in range(1, len(subjects) + 1)}
    for alias, item in subjects.items():
        if not isinstance(alias, str) or not alias.strip() or "\n" in alias:
            raise ValueError("Result subject aliases must be nonempty single-line names")
        if set(item) != {"file", "kind", "source_id", "source_label", "source_subject", "record_sha256", "source_record_sha256",
                         "receiving_id", "capabilities", "runtime", "operations"}:
            raise ValueError("Result subject fields differ from the current operation-based receiving interface")
        if item.get("file") not in allowed or item.get("file") in expected or item.get("kind") not in {
            "prediction", "formula", "relation", "record",
        }:
            raise ValueError("Unsupported named subject layout")
        expected.add(item["file"])
    if manifest.get("interval") not in {None, "interval"}:
        raise ValueError("Unsupported result interval layout")
    if manifest.get("interval"):
        expected.update({"interval/interval.json", "interval/prediction.json"})
    files = manifest.get("files")
    if not isinstance(files, dict) or not expected <= files.keys():
        raise ValueError("Result package has missing output or subject references")
    index = read_json(directory / index_name)
    if index.get("layout_version") != OUTPUT_LAYOUT or not isinstance(index.get("files"), dict):
        raise ValueError("Result package needs the current complete output inventory")
    if index["files"] != {name: sha for name, sha in files.items() if name != index_name}:
        raise ValueError("Result output inventory differs from its package")
    actual = {path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()}
    if actual != set(files) | {"result_manifest.json"}:
        raise ValueError("Result package file inventory differs")
    for name, fingerprint in files.items():
        path = directory / name
        if path.is_symlink() or not path.resolve().is_relative_to(directory):
            raise ValueError("Result entry escapes its owned data boundary: " + name)
        subject_kind = next((entry["kind"] for entry in subjects.values() if entry["file"] == name), None)
        limit = 20_000_000 if subject_kind in {"prediction", "formula", "relation"} or name == "interval/prediction.json" else MAX_RESULT_ENTRY_BYTES
        if path.stat().st_size > limit:
            raise ValueError(f"Result entry {name} has {path.stat().st_size} bytes; its {subject_kind or 'data'} reader limit is {limit} bytes")
        if (hash_files is None or name in hash_files) and digest(path) != fingerprint:
            raise ValueError(f"Result artifact changed: {name}")


def _read_subject(path, entry, view, *, catalog, load_predictors, evidence_digests=None):
    """Check the same frozen data in readout-only and executable loading."""
    from .formula import _validate_declaration, coefficient_condition_metadata
    from .hypotheses import load_prediction, read_prediction_evidence

    matches = [catalog[entry["source_id"]]] if entry["source_id"] in catalog else []
    if len(matches) != 1 or not isinstance(matches[0].get("record"), dict):
        raise ValueError("Packaged subject has no unique frozen report source")
    card = matches[0]
    kind = entry["kind"]
    if kind == "prediction":
        record, _, metadata = read_prediction_evidence(path)
        context = view.get("context") or {}
        expected_metadata = coefficient_condition_metadata(record,
            {"constraint_application": context["constraint_application"]} if "constraint_application" in context else {})
        if any((key in metadata) != (key in expected_metadata) or metadata.get(key) != expected_metadata.get(key)
               for key in ("constraint_application", "inherited_constraint_applications")):
            raise ValueError("Packaged admissibility differs from the displayed frozen subject")
        receiving_id = bundle_subject_id(path)
    elif kind == "formula":
        record = _validate_declaration(read_json(path))
        receiving_id = None
    elif kind == "relation":
        from .implicit import read_relation_evidence

        record, _, _ = read_relation_evidence(path, entry["source_id"])
        receiving_id = relation_subject_id(path, record["id"])
    else:
        records = read_hypotheses(path)
        if len(records) != 1:
            raise ValueError("A packaged subject file contains exactly one frozen record")
        record = records[0]
        verify_subject(record)
        receiving_id = None
    expected_record = _subject_record(card, view, evidence_digests=evidence_digests)
    if (record_state_digest(record) != entry["record_sha256"]
            or card["record_sha256"] != entry["source_record_sha256"]
            or record_state_digest(expected_record) != entry["record_sha256"]
            or record.get("subject") != entry.get("source_subject")
            or entry.get("receiving_id") != receiving_id or card.get("label") != entry.get("source_label")
            or entry.get("capabilities") != _subject_capabilities(record, kind)
            or entry.get("runtime") != _runtime_requirements(record.get("applicable_schema") or record["schema"])):
        raise ValueError("Packaged equation/state/schema differs from the displayed frozen subject")
    aliases = [alias for alias, candidate in (view.get("reuse") or {}).get("subjects", {}).items()
               if candidate.get("source_id") == card["id"]]
    if len(aliases) != 1 or entry.get("operations") != _subject_operations(aliases[0], entry, card, view):
        raise ValueError("Result operation instructions differ from the actual packaged subject")
    model = load_prediction(path) if kind == "prediction" and load_predictors else None
    return record, model


def _request_templates(view, entries, directory):
    """Rebind copied requests explicitly; never reclassify stored old answers."""
    from .question_results import declared_quantities

    mapping = {item["source_id"]: item["receiving_id"] for item in entries.values() if item["receiving_id"]}
    templates, unavailable, formula_templates = {}, {}, {}

    def subject_ids(values):
        if not isinstance(values, list) or any(source not in mapping for source in values):
            raise ValueError("Request refers to subjects not included as reusable inputs")
        return [mapping[source] for source in values]

    def quantities(values):
        rebound = deepcopy(values)
        for declaration in rebound.values():
            if "definitions" in declaration:
                definitions = declaration["definitions"]
                if not isinstance(definitions, dict) or any(source not in mapping for source in definitions):
                    raise ValueError("Quantity definitions refer to subjects not included as reusable inputs")
                declaration["definitions"] = {mapping[source]: definition for source, definition in definitions.items()}
        return rebound

    for item in view.get("requests", []):
        identifier, request = item["id"], item["request"]
        if value_digest(request) != identifier:
            raise ValueError("Stored request identity differs from its frozen definition")
        try:
            if request.get("kind") == "formula":
                matches = [(alias, entry) for alias, entry in entries.items()
                           if entry["source_id"] == request.get("source_id")]
                if len(matches) != 1 or not matches[0][1]["capabilities"]["formula_analysis"]:
                    raise ValueError("Original formula was not included as a reusable explicit formula")
                alias, entry = matches[0]
                options = deepcopy(request["options"])
                runtime = _formula_runtime(entry["runtime"], options)
                item = {"subject": alias, "source": directory / entry["file"], "options": options,
                        "runtime": runtime, "initialization": _extension_initialization(runtime),
                        "quantity_request": None, "quantity_unavailable_reason": None}
                if options.get("quantities"):
                    if entry["kind"] == "prediction":
                        item["quantity_request"] = {"kind": "quantity", "ids": [entry["receiving_id"]],
                                                    "quantities": quantities(options["quantities"])}
                    else:
                        item["quantity_unavailable_reason"] = (
                            "Quantity definitions remain available through analyze_formula options; "
                            "no Prediction-backed quantity request is supplied for this formula.")
                formula_templates[identifier] = item
                continue
            if not mapping:
                raise ValueError("No reusable subjects were included")
            rebound = deepcopy(request)
            if "ids" in rebound:
                rebound["ids"] = subject_ids(rebound["ids"])
            if "quantities" in rebound:
                rebound["quantities"] = quantities(rebound["quantities"])
            if rebound.get("kind") == "interpretation":
                if "quantities" in rebound.get("math", {}):
                    rebound["math"]["quantities"] = quantities(rebound["math"]["quantities"])
                for comparison in rebound.get("math", {}).get("compare", []):
                    original = comparison.get("subject")
                    if original not in mapping:
                        raise ValueError("Mathematical comparison refers to a subject not included as a reusable input")
                    comparison["subject"] = mapping[original]
            if rebound.get("kind") == "measurement":
                for measurement in rebound["requests"].values():
                    measurement["ids"] = subject_ids(measurement["ids"])
            if "ids" not in rebound and rebound.get("kind") != "measurement":
                targets = []
                owners = {owner["id"]: owner["result"] for owner in view.get("attachments", [])}
                for reference in item.get("owner_refs", []):
                    owner = owners.get(reference["attachment_id"], {})
                    requested = owner.get("request_subjects")
                    if not isinstance(requested, dict):
                        raise ValueError("Saved request does not identify its original target collection")
                    targets.extend(requested)
                targets = list(dict.fromkeys(targets))
                if not targets or any(target not in mapping for target in targets):
                    raise ValueError("The complete original request target collection was not included as reusable inputs")
                rebound["ids"] = [mapping[target] for target in targets]
            if "quantities" in rebound:
                declared_quantities(rebound["quantities"])
            # These are new-input templates, not the old job or scientific support.
            templates[identifier] = rebound
        except ValueError as exc:
            unavailable[identifier] = str(exc)
    return templates, unavailable, formula_templates


def export_result(
    source,
    *,
    run_dir,
    subjects=None,
    decision_dir=None,
    audit_dir=None,
    prediction_interval=None,
    coverage=None,
    show_ids=None,
    supplemental_comparison=None,
    figures=True,
):
    """Publish saved answers, complete tables/figures and named reusable subjects.

    subjects maps receiving aliases to catalog IDs or stable labels. Including
    an unadopted subject never implies scientific or operational approval.
    """
    import shutil

    from .prediction_intervals import load_prediction_interval
    from .reporting import _write_output_data, load_report_view

    subjects = {} if subjects is None else subjects
    if (not isinstance(subjects, dict)
            or any(not isinstance(alias, str) or not alias.strip() or "\n" in alias
                   or not isinstance(selector, str) for alias, selector in subjects.items())):
        raise ValueError("subjects maps single-line receiving aliases to frozen report IDs or stable labels")
    directory = Path(run_dir).resolve()
    if directory.exists():
        raise ValueError(f"Output must be new: {directory}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    view = load_report_view(
        source, decision_dir=decision_dir, audit_dir=audit_dir, prediction_interval=prediction_interval,
        coverage=coverage, show_ids=show_ids, supplemental_comparison=supplemental_comparison,
    )
    catalog = _catalog(view)
    if (prediction_interval is None and (Path(source) / "result_manifest.json").is_file()
            and (view.get("reuse") or {}).get("interval") == "interval"):
        prediction_interval = Path(source).resolve() / "interval"
    view["detached_result"] = {
        "created_at": datetime.now(UTC).isoformat(),
        "scope": "Stored answers and explicit subjects; source paths/exposure are historical references.",
    }
    if (view.get("decision") or {}).get("interval_sha256") and prediction_interval is None:
        raise ValueError("Calibrated-use handoff must include its assessed prediction_interval explicitly")
    with tempfile.TemporaryDirectory(prefix=f".{directory.name}-", dir=directory.parent) as temporary:
        staged = Path(temporary) / "result"
        staged.mkdir()
        entries, evidence_digests = {}, {}
        included = set()
        for index, (alias, selector) in enumerate(subjects.items(), 1):
            card = _selected_subject(catalog, selector)
            if card["id"] in included:
                raise ValueError("Include each source subject once so quantity identity has one receiving binding")
            included.add(card["id"])
            entries[alias] = _write_subject(staged, index, card, view, evidence_digests=evidence_digests)
            entry = entries[alias]
            entry["operations"] = _subject_operations(alias, entry, card, view)
        if show_ids is None:
            displayed = list(view.get("display_ids", []))
            view["display_ids"] = list(dict.fromkeys([*view.get("display_ids", []),
                                                    *(entry["source_id"] for entry in entries.values())]))
            if view["display_ids"] != displayed:
                view["display_rule"] = "Saved display subjects plus explicitly packaged inputs; display is not comparison or adoption"
        if prediction_interval is not None:
            interval_dir = staged / "interval"
            interval_dir.mkdir()
            for name in ("prediction.json", "interval.json"):
                shutil.copy2(Path(prediction_interval) / name, interval_dir / name)
            interval = load_prediction_interval(
                interval_dir, decision=view.get("decision"), decision_sha256=view.get("decision_sha256"),
                displayed=view.get("interval"),
            )
        view["reuse"] = {
            "subjects": entries, "interval": "interval" if prediction_interval is not None else None,
            "runtime": _reuse_runtime(), "operations": _reuse_operations(),
            "interval_artifact": _interval_artifact(interval.metadata, interval.model.schema, view, catalog=catalog)
                                 if prediction_interval is not None else None,
            "quantity_actions": _quantity_actions(view, entries, catalog=catalog),
            "scope": "Explicit named frozen inputs. Inclusion is not adoption; requests are new-input templates.",
            "next_action": "受け取ったフォルダー一式をreceived-resultとして保持し、対象別のコードで新CSVを処理します。"
                           "個別ファイルだけを使う場合は、その専用手順を選びます。入力単位と保存先は実際の利用に合わせます。",
        }
        _write_output_data(view, output_dir=staged, figures=figures, include_html=True)
        files = {}
        for path in staged.rglob("*"):
            if path.is_file():
                if path.stat().st_size > MAX_RESULT_ENTRY_BYTES:
                    raise ValueError(f"Result entry {path.relative_to(staged).as_posix()} has {path.stat().st_size} bytes; reader limit is {MAX_RESULT_ENTRY_BYTES} bytes")
                files[path.relative_to(staged).as_posix()] = digest(path)
        manifest = {
            "schema_version": RESULT_SCHEMA, "kind": "frozen_equation_result", "files": files,
            "artifact_kind": view.get("artifact_kind"), "artifact_source": view.get("artifact_source"),
            "subjects": entries, "interval": view["reuse"]["interval"],
            "study_sha256": view.get("study_sha256"), "comparison_sha256": view.get("comparison_sha256"),
            "decision_sha256": view.get("decision_sha256"),
            "scope": "Named scientific inputs and stored answers; operational decisions stay separately bound.",
            "omitted": ["source observation files", "native binaries/assets", "extension code", "live source bindings"],
        }
        write_json(staged / "result_manifest.json", manifest)
        _safe_entries(staged, manifest)
        # Exercise the same kind owners and closure checks as the recipient
        # before publishing anything. The complete catalog is verified once.
        catalog_index = {card["id"]: card for card in catalog}
        for entry in entries.values():
            _read_subject(staged / entry["file"], entry, view, catalog=catalog_index,
                          load_predictors=False, evidence_digests=evidence_digests)
        os.replace(staged, directory)
    return directory


def _load_result(directory, *, load_predictors=True, selected_subject=None, selected_interval=False):
    """Read saved answers without runtime initialization, or load named inputs.

    Returned request_templates target a NEW Study; they do not carry the old
    support or Final status to newly observed data.
    """
    from .implicit import ImplicitRelation
    from .prediction_intervals import load_prediction_interval, read_interval_evidence

    directory = Path(directory).resolve()
    manifest = read_json(directory / "result_manifest.json")
    if manifest.get("kind") != "frozen_equation_result" or manifest.get("schema_version") != RESULT_SCHEMA:
        raise ValueError("Unsupported result package")
    selected = selected_subject is not None or selected_interval
    hash_files = None
    if selected:
        hash_files = {"metadata/report.json", "metadata/output_index.json"}
        if selected_interval:
            if manifest.get("interval") != "interval":
                raise ValueError("Result has no packaged calibrated interval")
            hash_files.update({"interval/interval.json", "interval/prediction.json"})
        elif selected_subject in manifest.get("subjects", {}):
            hash_files.add(manifest["subjects"][selected_subject]["file"])
        else:
            raise ValueError("Choose an executable named result subject")
    _safe_entries(directory, manifest, hash_files=hash_files)
    from .report_data import resolve_report_view

    view = resolve_report_view(read_json(directory / "metadata/report.json"))
    catalog = {card["id"]: card for card in _catalog(view)}
    if any(view.get(key) != manifest.get(key) for key in (
        "study_sha256", "comparison_sha256", "decision_sha256", "artifact_kind", "artifact_source",
    )):
        raise ValueError("Result readout identity differs from its manifest")
    reuse = view.get("reuse") or {}
    if reuse.get("subjects") != manifest["subjects"] or reuse.get("interval") != manifest.get("interval"):
        raise ValueError("Result reuse instructions differ from the packaged artifacts")
    producer = (reuse.get("runtime") or {}).get("producer_runtime")
    if producer is None or reuse.get("runtime") != _reuse_runtime(producer) or reuse.get("operations") != _reuse_operations():
        raise ValueError("Result runtime or operation requirements differ from the current receiving interface")
    if reuse.get("quantity_actions") != _quantity_actions(view, manifest["subjects"], catalog=catalog):
        raise ValueError("Quantity reuse actions differ from their saved answers and packaged states")
    predictions, formulas, relations, records, sources, receiving_ids = {}, {}, {}, {}, [], {}
    evidence_digests = {}
    for alias, entry in manifest["subjects"].items():
        if selected and alias != selected_subject:
            continue
        path = directory / entry["file"]
        record, model = _read_subject(path, entry, view, catalog=catalog, load_predictors=load_predictors,
                                      evidence_digests=evidence_digests)
        records[alias] = record
        if model is not None:
            predictions[alias] = model
        if entry["kind"] == "prediction":
            sources.append({"bundle": str(path)})
        elif entry["kind"] == "formula":
            formulas[alias] = path
        elif entry["kind"] == "relation":
            sources.append({"relation": str(path), "candidate_id": record["id"]})
        if load_predictors and entry["capabilities"]["relation_residual"]:
            relations[alias] = ImplicitRelation(record, {"source_id": entry["source_id"]})
        if entry["receiving_id"]:
            receiving_ids[alias] = entry["receiving_id"]
    interval = None
    if (view.get("decision") or {}).get("interval_sha256") and not manifest.get("interval"):
        raise ValueError("Calibrated-use handoff is missing its assessed interval")
    if manifest.get("interval") and (not selected or selected_interval):
        if view.get("interval") is None:
            raise ValueError("Packaged interval has no displayed evidence")
        interval_metadata, interval_point, _ = read_interval_evidence(
            directory / "interval", decision=view.get("decision"),
            decision_sha256=view.get("decision_sha256"), displayed=view["interval"],
        )
        if reuse.get("interval_artifact") != _interval_artifact(interval_metadata, interval_point["schema"], view,
                catalog=list(catalog.values())):
            raise ValueError("Interval reuse requirements differ from the packaged calibration/prediction")
        if load_predictors:
            interval = load_prediction_interval(
                directory / "interval", decision=view.get("decision"), decision_sha256=view.get("decision_sha256"),
            )
    elif not manifest.get("interval") and reuse.get("interval_artifact") is not None:
        raise ValueError("Result describes an interval artifact that was not packaged")
    templates, unavailable, formula_templates = (_request_templates(view, manifest["subjects"], directory)
                                                 if not selected else ({}, {}, {}))
    return {
        "manifest": manifest, "view": view, "predictions": predictions, "formulas": formulas,
        "relations": relations, "records": records, "sources": sources, "subject_ids": receiving_ids,
        "request_templates": templates, "unavailable_requests": unavailable,
        "formula_templates": formula_templates,
        "interval": interval, "predictors_loaded": load_predictors,
        "integrity_scope": {"kind": "selected_execution_closure" if selected else "complete_package",
            "files": sorted(hash_files if selected else manifest["files"]),
            "meaning": "Byte integrity and frozen execution bindings; not scientific validation of all saved answers"},
    }


def load_result(directory, *, load_predictors=True):
    """Verify the complete current package and read its saved inputs and answers."""
    return _load_result(directory, load_predictors=load_predictors)
