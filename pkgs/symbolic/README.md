# ml-platform-symbolic

探索した式と持込み式を、観測・単位・適用条件を揃えて比較し、根拠とともに保存するPythonパッケージです。式だけの解析では、観測を仮定せず、係数族の性質や元式から定義した数量を扱えます。パッケージの版は `pyproject.toml` に記載します。

## Python APIの入口

| 目的 | 使う入口 |
| --- | --- |
| 観測から探索し、固定分割で比較する | `prepare_problem` → `run_discovery` → 探索要約を `create_study` の `sources` に指定 → `compare_equations` |
| 持込み式を観測上で比較する | `create_study` → 必要に応じて明示fitや評価 → `compare_equations` |
| 係数族の数学的な意味を調べる | `analyze_formula`。数値が必要な場合は明示的に係数を指定する |
| 固定した式と観測から別の問いを調べる | `evaluate_equations(study, request, run_dir=...)`。数量・区間・測定に必要な条件を要求に記録する |
| 保存した式で新しい入力を使う | `load_prediction` または対象名を指定した持出しパッケージの `load_result`。新CSVには `predict_csv` を使う |

観測上の通常比較はSelectionで固定した式を扱います。用途への採用、独立した校正、Final監査は、それぞれ明示して行います。描画は保存した結果を読みます。[利用手順](../../docs/user_manual.md)

## 保存後の利用

`export_result(source, subjects={"receiving_name": "subject_id"}, run_dir=...)` は、明示した名前付きの対象を自己完結HTMLと全精度の根拠に添えて保存します。単独の数値予測器は `Prediction.bind`、`ml_platform_symbolic.hypotheses.save_prediction`、`load_prediction` を使います。陰関係は `ImplicitRelation.bind`、`.save`、`load_relation` を使い、残差と明示された予測枝の意味を保ちます。

新しい入力には、保存された公開列と実際の入力単位を対応させます。 `Prediction.evaluate_rows` の有効フラグは固定された式の有限実行を表します。観測上の支持や用途適合の判断は、適用した条件と別の根拠から確認します。 `predict_csv` が返す出力ディレクトリから入力表、予測表、計算記録を参照できます。[保存と再利用](../../docs/user_manual.md#7-採用解釈保存)

## 導入と依存

ソースリポジトリからの標準手順は、対応するLinux Docker profileをリポジトリ直下で使います。保存したHTMLはオフラインで閲覧できます。保存した単一式の数値実行では、対象が要求する依存を使います。探索用チェックポイントや探索ライブラリは、通常の単一式の推論には不要です。

社内ソース配布と固定wheelhouseの導入、公開観測の扱い、権利と資産の条件はマニュアルに記載します。現行の保存形式と境界は開発者仕様書、実行済みの範囲は検証記録を参照してください。[導入と配布](../../docs/user_manual.md#オフライン配布と権利) [開発者仕様書](../../docs/developer_spec.md) [実行と検証](../../docs/validation.md)
