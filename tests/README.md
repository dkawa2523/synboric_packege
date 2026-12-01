# 回帰試験とnative検証

試験は、公開入力で指定した意味が、探索・評価・保存・受取後も保たれることを確認する。どの入力と形式が採用済みかは[開発者仕様書](../docs/developer_spec.md)、実行した範囲と版は[検証記録](../docs/validation.md)を参照する。

## 試験を選ぶ

既定の `python -m pytest` は `native` を除く。固定 `core` では既存の数値・テスト依存を使い、学習済み資産やGPUを要する試験には対応する固定profileを使う。ソースの回帰では `conftest.py` がcheckoutのソースを子workerにも渡す。インストール版の確認は、導入した版と実行ファイル指紋を分離した環境で照合する。

合否は、対象の式・値・mask・条件・来歴など、利用者の判断に影響する結果に置く。例えば、候補数やヘルパーの呼出回数を比較する代わりに、元座標のAST、固定した代表、無効行、再読込後の予測を比較する。同じ科学的性質を検査する重複はまとめ、独立な数値反例、破損・中断、実nativeの対照は保持する。形式を切り替えたときは、公開入口から新たに保存した成果物で調べる。

| 何を確かめるか | 試験の入口 |
| --- | --- |
| 観測、単位、境界と分割を保存後まで維持 | `test_data_selection`、`test_observation_coordinates`、`test_general_units`、`test_frozen_input_boundaries` |
| 各手法の実入力、応答、既知外枠、元ASTと独立予測 | `test_native_input_columns`、`test_native_si7_units`、各adapterの固定native試験 |
| 試行発行、候補集合、原返却、中断回収 | `test_review_boundaries`、`test_native_completed_progress`。移設した試行、全候補アーカイブの破損、空の部分発行、失敗に伴う数値候補を区別する。 |
| 同一Selection、固定後の監査、観測の使用履歴 | `test_workbench`、`test_foundation_boundaries`、`test_pipeline`、`test_benchmark_collection` |
| 観測を使わない数学、条件を持つfit、数量・区間・測定 | `test_formula_analysis`、`test_formula_outputs`、`test_estimation_and_use`、`test_eiv`、`test_likelihood_conditions` |
| 保存回答、図表と実行物。残差・点予測・集合を区別 | `test_hypothesis_storage`、`test_hypothesis_outputs`、`test_result_handoff`、Nodeの `verify_report_runtime.cjs` と `verify_figure_renderer.cjs` |
| 登録した拡張、配布と再読込 | `test_runtime_extensions`、`test_internal_release`。ソース発行のファイル一覧とwheelhouse用READMEの導入順を照合する。 |
| 反復の固定観測・群・seed・結果 | `test_stability`。元のSelectionと独立site、実験ごとの条件と分母を照合する。 |
| 学習手順を同じ取り置き観測で比較 | `test_validation`。外部で計算した予測・誤差、群またぎ・時刻の丸め、適格な手法と代表なしの手法の併存、未完了後の再実行を確認する。 |

## 固定profileでの確認

`python -m pytest -m native` を対象profileの中で、必要資産と確認する試験を指定して実行する。数値fixtureは、変換・判定を切り分けるために使う。手法が探索時に要求を実際に適用したことは、固定nativeライブラリからの返却、可搬式の値・mask、保存後の再計算で確認する。例えばPhySOのProgramを移送する試験と、RNNで実探索する `test_unit_coordinates_native` には別の確認範囲がある。

CICOは `equation-evidence` profileの `test_equation_evaluators_native.py::test_official_installed_cico_scope_and_saved_fit_roundtrip` から `cico_acceptance.py` を実行する。局所／全域の範囲、係数境界、端点と曲線、予算不足、独立値との一致、成功した別の質問と失敗理由の保存を照合する。

比較性能を調べる場合は、固定分割と同条件の対照について、観測から独立した参照や元表を使う。関連する代表課題と実行条件はベンチマークの手順から選ぶ。 [比較実験の実行](../benchmarks/README.md)
