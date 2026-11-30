"""Read the saved NIST fit and render its two observation diagnostics."""

import hashlib
import html
import json
import math
from pathlib import Path


def escape(value):
    return html.escape(str(value))


def observation_figure(x, y, *, identifier, kind, partition, source_sha256):
    from ml_platform_symbolic.figure_render import prepare_axes, render_figure

    rows = [{"x": a, "y": b, "valid": True, "point_index": i, "plotted": True, "series": "Saved observations"}
            for i, (a, b) in enumerate(zip(x, y, strict=True))]
    parity = kind == "observed_prediction"
    title = "Observed vs predicted · Full-data fit" if parity else "Residuals · Full-data fit"
    figure = {
        "id": identifier, "kind": kind, "collection": "request", "partition": partition, "title": title,
        "x_label": "Observed" if parity else "Predicted",
        "y_label": "Predicted" if parity else "Observed − predicted",
        "reference": "identity" if parity else "zero",
        "axes": {"x": {"quantity": "observed" if parity else "predicted"},
                 "y": {"quantity": "predicted" if parity else "residual"}},
        "scope": partition, "models": [], "rows": rows,
    }
    axes = prepare_axes([figure], {})
    svg = render_figure(figure, None, source_sha256, width=580, axes=axes.get(identifier))
    return f"<figure>{svg}<figcaption>描画 {len(rows)} / 保存 {len(rows)} 行</figcaption></figure>"


def _table(headers, rows):
    head = "".join(f"<th>{escape(item)}</th>" for item in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(item)}</td>" for item in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _attempt(row, case, source_sha256, tolerances):
    identifier = f"{case['dataset']}-start-{row['start']}"
    body = f"<article><h3>公式開始点 {escape(row['start'])} · {escape(row['status'])}</h3>"
    if "reason" in row:
        body += f"<p>{escape(row['reason'])}</p>"
    status = row["status"]
    if status not in {"agreement", "disagreement", "failed"}:
        raise ValueError("Unknown NIST comparison status")
    fitted = None if status == "failed" else row["parameters"]
    body += _table(("係数", "開始値", "推定値", "公表認証値"), [
        (name, row["initial"][name], fitted[name] if fitted is not None else "未確定", certified)
        for name, certified in case["certified"].items()
    ])
    if status == "failed":
        return body + "</article>"
    body += _table(("指標", "全観測へのfit", "照合上限"), [
        ("certified_rss", case["certified_rss"], "—"), ("rss", row["rss"], "—"),
        *((key, row[key], limit) for key, limit in tolerances.items()),
    ])
    saved = row["prediction_rows"]
    observed, predicted, residual = (saved[key] for key in ("observed", "predicted", "residual"))
    count = case["rows"]
    if (saved["valid"] != [True] * count
            or any(len(values) != count or not all(math.isfinite(value) for value in values)
                   for values in (observed, predicted, residual))):
        raise ValueError("A scored NIST fit requires complete finite predictions for every published observation")
    shared = {"partition": saved["partition"], "source_sha256": source_sha256}
    body += '<div class="figures">'
    body += observation_figure(observed, predicted, identifier=identifier + "-parity", kind="observed_prediction", **shared)
    body += observation_figure(predicted, residual, identifier=identifier + "-residual", kind="residual", **shared)
    return body + "</div></article>"


def write_report(directory):
    directory = Path(directory)
    raw = (directory / "results.json").read_bytes()
    evidence = json.loads(raw)
    source_sha256 = hashlib.sha256(raw).hexdigest()
    case = evidence["case_context"]
    section = f"<section><h2>{escape(case['dataset'])}</h2><p><code>{escape(case['reference_formula'])}</code></p>"
    section += "".join(f"<p>{escape(case[key])}</p>" for key in ("variables", "scope", "truth_status", "target_unit"))
    section += f"<p>出典 <code>{escape(case['source'])}</code></p>"
    section += "".join(_attempt(row, case, source_sha256, evidence["tolerances"]) for row in evidence["attempts"]) + "</section>"
    rendered = (
        '<!doctype html><html lang="ja"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>NIST係数推定の照合</title><style>{CSS}</style><main>"
        '<h1>NIST係数推定の照合</h1><p>全観測へのfit（独立testではない）</p>'
        f"<p>一致許容値は予測の相対L2誤差 {evidence['tolerances']['prediction_relative_l2']:g}、"
        f"RSSの相対誤差 {evidence['tolerances']['rss_relative_error']:g}。</p>"
        f'{section}<p><a href="results.json">保存結果 JSON</a></p>'
        f"<p>入力 SHA-256 <code>{source_sha256}</code></p></main></html>"
    )
    path = directory / "report.html"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(rendered)
    return path


CSS = """
:root{font:16px/1.6 system-ui,sans-serif;color:#183444;background:#eff4f6}
main{max-width:1180px;margin:auto;padding:16px}h1,h2,h3{line-height:1.3}
section{background:#fff;border:1px solid #cfdae1;border-radius:8px;padding:clamp(12px,3vw,24px)}
article{border-top:1px solid #cfdae1;margin-top:24px}
table{border-collapse:collapse;margin:16px 0;font-size:.9rem}
th,td{padding:6px 9px;border-bottom:1px solid #d1dde3;text-align:left;overflow-wrap:anywhere}
th{background:#edf3f6}
.figures{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr));gap:14px}
figure{margin:0}svg{max-width:100%;height:auto}code{overflow-wrap:anywhere}
"""
