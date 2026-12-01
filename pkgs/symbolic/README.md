# ml-platform-symbolic

探索から得た式と持込み式を、観測・単位・適用条件を揃えて比較し、式と根拠を保存するPythonパッケージです。製品版は `pyproject.toml` に記載します。

| 目的 | Pythonの入口 |
| --- | --- |
| 観測から探索して比較する | `prepare_problem` → `run_discovery` → `create_study` → `compare_equations` |
| 持込み式を比較する | `create_study` の `sources` に式を指定する。係数を求める場合は、元式とは別の状態として明示fitする。 |
| 固定した対象を詳しく調べる | 観測を使う質問は `evaluate_equations`、式と条件を宣言して調べる質問は `analyze_formula` を使う。 |
| 未知の群や将来の観測に対する学習手順を比べる | `prepare_problem` に評価方法を含むStudy計画を渡し、`prepare_validation` で割当と費用を確認します。`run_validation` が返す集計から `export_outputs` で図表を発行します。 |
| 選んだ式を渡し、再利用する | `export_result` で名前付きの対象を同梱する。単独の予測式は `load_prediction`、同梱物は `load_result`、新CSVの実行は `predict_csv` を使う。 |

観測比較ではTrainで探索・fitし、Selectionで代表を固定します。用途判断、校正、Final監査は、それぞれに必要な根拠を明示して行います。保存した式の `valid` は各行で凍結式を有限に実行できたことを表します。観測に対する精度、共同支持、用途適合は条件と別の根拠から読みます。

ソース同梱の[ユーザーマニュアル](../../docs/user_manual.md)に導入、操作、受取後の例があります。探索には選んだ手法の固定依存・資産、保存した式の実行にはその対象が実際に要求する依存を使います。 [現行形式と責務](../../docs/developer_spec.md) · [実行済みの範囲](../../docs/validation.md)
