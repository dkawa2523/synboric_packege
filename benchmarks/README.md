# 比較実験

基盤がどの種類の失敗を検出できるか、各手法がどの条件で有用かを、用途ごとの代表で調べます。共通入力・単位・要求を固定し、Trainで探索とfit、Selectionで手法ごとの代表を固定します。同じ観測での誤差、元入力ASTの複雑度、要求適格性、費用を読み、必要に応じて固定した式をFinalか外部観測で監査します。観測の由来、固定分割、露出履歴はデータの索引を参照してください。[ベンチマーク入力](../data/README.md)

## 用途と設定

| 用途 | 代表・実行設定 | study plan |
| --- | --- | --- |
| 群を分けた多変量実測・精度と式サイズ | [Yachtの設定](yacht/main.json)、[mean・linear・dictionaryの確認設定](yacht/baselines.yaml) | [study-plan.json](yacht/study-plan.json) |
| 三角関数・分母・角度・8,000学習行 | [refractionの設定](refraction/main.json) | [study-plan.json](refraction/study-plan.json) |
| 少数実測・係数単位・解釈の限界 | [Langmuirの設定](langmuir/main.json) | [study-plan.json](langmuir/study-plan.json) |
| 同地点の別年・固定代表の採否 | [NOAA](noaa/README.md)、[main.json](noaa/main.json) | [study-plan.json](noaa/study-plan.json) |
| 非線形・ノイズ・内挿と外挿 | [nonlinear_noisy_oodの設定](nonlinear_noisy_ood/main.json) | [study-plan.json](nonlinear_noisy_ood/study-plan.json) |
| 複数単位・不要特徴・元座標の式 | [dimensional_sparseの設定](dimensional_sparse/main.json) | [study-plan.json](dimensional_sparse/study-plan.json) |
| 指定式の係数推定 | [NIST Chwirut2](nist.md)、[実行スクリプト](../scripts/benchmark_nist.py) | 全54行・公式2開始点による参照値との照合 |

調べる失敗に対応する代表と手法を選びます。主手法はPySR、ParFam、TorchSISSO、E2E、PhySOで、meanとlinearは基準です。手法を絞る場合は `search.engines` と対応する `engine_options`、`runtimes` を合わせて変更し、入力・分割・要求・候補保持方針はその比較で維持します。実行上限と手法固有の予算は設定に従います。終了理由と観測上の誤差を併記して判断します。

ParFamの走査量を合わせる対照では、同じ観測・分割・族設定で `search.engine_options.parfam.max_family_fits` に件数を指定します。事前適格なfit予定をnative順に制限する設定です。実行記録の適格数、予定数、完了数、評価回数と終了理由を確認し、時間停止が先だった走査を同じ仕事量として扱いません。 [ParFamの予算と適用順](../docs/developer_spec.md#42-parfam)

LangmuirではCSVの圧力kPaと吸着量mol/kgを直接宣言します。自由探索の式を機構参照式と比べる場合は、機構を仮定した側の知識条件を明示します。dimensional_sparseは全6入力、加減乗除、元入力AST40節点の要求を保ち、外側のworker上限と各手法の探索予算を区別します。ParFamの稠密な族の事前サイズは元座標に戻した式の複雑度とは別です。speedの領域境界2.0 m/sは両側に含めます。固定観測にちょうど2.0 m/sの行はありません。

## 探索とSelection比較

次はYachtの主5手法と基準手法を比較する例です。リポジトリ直下で、必要なprofileとE2Eの固定モデル資産を準備し、新しい出力名を指定します。初回と実行コード更新時のprofileの更新はマニュアルを参照してください。[導入と最小実行](../docs/user_manual.md#2-導入と最小実行)

```powershell
py -3.13 scripts/run_linux.py --config benchmarks/yacht/main.json --study-plan benchmarks/yacht/study-plan.json --run-dir results/yacht-current/calculation --compare
```

設定は `data/` の固定表と分割を参照します。実行先に凍結入力、native候補、評価、比較と読解出力が残ります。探索完了、候補なし、変換拒否、適格代表なし、timeout、OOMを保存した実行状態から区別します。

最初にrun内の `outputs/report.html` を開きます。**Method results** では同じ探索実行・適用条件の候補とParetoを開き、選んだ候補の観測診断を読みます。**Equation comparison** では固定式のペアと区画を選び、両式、条件、共通尺度の観測対予測・残差、同じ観測行での予測差を読みます。数値表と全精度式も同じ出力先に保存します。

### 疎な多項式族の比較

dimensional_sparseの固定観測、分割、元式AST40節点、各手法の既存予算を使い、ParFamで非線形項を一つ加えた族を調べます。6入力のすべての二乗・積を列挙します。基準設定からの差は `sparse_polynomial` です。列挙数とfitの完了数、同じSelectionで固定した式と費用を両実行で比較します。

一次項の部分集合も比較対象にするなら `sparse_polynomial.max_affine_terms` に許す一次項数、切片なしにするなら `include_intercept: false` を指定します。この指定は探索する族を変えるため、基準設定との比較では族の違いを併記します。全入力列の受領、元座標の式サイズと、族数の上限はそれぞれ確認できます。

```powershell
New-Item -ItemType Directory -Path results -Force | Out-Null
$sparsePlan = Get-Content benchmarks/dimensional_sparse/main.json -Raw | ConvertFrom-Json -AsHashtable
$sparsePlan.search.engines = @('parfam')
$parfamOptions = $sparsePlan.search.engine_options.parfam
$parfamOptions.sparse_polynomial = @{ max_nonlinear_terms = 1; max_families = 32 }
$sparsePlan.search.engine_options = @{ parfam = $parfamOptions }
$sparsePlan.Remove('model_assets') | Out-Null
$sparsePlan | ConvertTo-Json -Depth 32 | Set-Content results/dimensional-sparse-plan.json -Encoding utf8
py -3.13 scripts/run_linux.py --config results/dimensional-sparse-plan.json --study-plan benchmarks/dimensional_sparse/study-plan.json --run-dir results/dimensional-sparse-family --compare
py -3.13 scripts/run_linux.py --profile core -- python benchmarks/score.py --comparison results/dimensional-sparse-family/comparison --reference data/dimensional_sparse/scorer-reference.json --output results/dimensional-sparse-family-final
```

## 固定代表の明示監査

```powershell
py -3.13 scripts/run_linux.py --profile core -- python benchmarks/score.py --comparison results/yacht-current/calculation/comparison --output results/yacht-current-final
```

固定分割の `split.final_labels: deferred` で準備した場合は、同じ監査コマンドに `--final-labels released.csv` を加えます。準備時に凍結したFinal行へ、受領CSVの `sample_id` とtargetを照合します。 [Finalラベル後受領](../docs/user_manual.md#用途と観測監査)

探索ケースのFinalとNOAAの保持外部観測は既露出です。監査の入力は事前に保存した探索実行・適用条件別の代表比較です。監査ではその代表IDとStudyのハッシュを照合します。適格代表がなければその状態を記録します。実際に得た結果と、このデータから判断できる範囲は検証記録を参照してください。[実行と検証](../docs/validation.md)

NOAAは内部Finalを持たず、同地点の別年を外部表として指定します。

```powershell
py -3.13 scripts/run_linux.py --config benchmarks/noaa/main.json --study-plan benchmarks/noaa/study-plan.json --run-dir results/noaa-current/calculation --compare
py -3.13 scripts/run_linux.py --profile core -- python benchmarks/score.py --comparison results/noaa-current/calculation/comparison --external data/noaa/external-2026/request.json --output results/noaa-current-external
```

NOAAの計画は、絶対RMSE 3 Kと、指定入力領域でlinearよりRMSEが0.1 K以上小さい条件を別々に評価します。いずれも例示の工学条件です。nonlinear_noisy_oodの計画はRMSE 0.15を許容値に指定し、領域別の指標を残します。dimensional_sparseの計画は領域を指定し、許容値は設定していません。

通常の `output/report.html` と `tables/audit_metrics.csv`・`tables/audit_prediction_comparison.csv` で二基準を読みます。対照に適格代表がない場合は、保存比較に理由が残ります。相対基準だけの監査は観測を開く前に止まり、独立した絶対基準が指定されていれば他の固定代表に適用できます。

監査の `original_observations_final` または `original_observations_external` 表では、実際に読んだ入力・目的値の原表表記と単位を行IDごとに確認できます。換算後の監査量と無効理由は、同じ行IDの予測・診断表に残ります。独立参照を使う場合は元の表、固定分割、参照式や参照値を保ったうえで、新しく発行した結果と照合します。

### 採点専用の参照

refractionの公開式、nonlinear_noisy_oodとdimensional_sparseのノイズなし参照は、代表固定後の `score.py --reference` で指定します。観測誤差に基づく監査と参照による結果を併記し、代表・係数・リスク・無効行を保ちます。参照値は同じFinal行IDへ対応させ、参照側の領域ごとの分母を出します。参照式は保存係数での実数比較、定義域の条件、証明・反証・未確定を記録します。参照式に `domain` を指定する場合はその式の公開単位で指定し、数値の参照採点と数学比較で同じ物理範囲を使います。観測監査は元の対象行を維持します。

```powershell
py -3.13 scripts/run_linux.py --profile core -- python benchmarks/score.py --comparison results/refraction-current/calculation/comparison --reference data/refraction/scorer-truth.json --output results/refraction-current-final
py -3.13 scripts/run_linux.py --profile core -- python benchmarks/score.py --comparison results/dimensional-current/calculation/comparison --reference data/dimensional_sparse/scorer-reference.json --output results/dimensional-current-final
```

nonlinear_noisy_oodの参照は `data/nonlinear_noisy_ood/scorer-reference.json` です。観測上の評価は通常の `output/report.html`、独立参照の指標は `reference_metrics.csv` と `summary.json` を開きます。集計は行IDに対応させて保存した `reference-values.npz` と監査済み予測を照合します。Refractionなどで参照式を明示した場合は、式比較の詳細を `reference-formulas/` で読めます。同じ観測群の新しいモデルを比較するときは、同じ参照ファイルと区画を使います。 [参照の由来](../data/README.md)

## 保存した実行を読む

手法群のPNG/SVGは `figures/methods/`、固定式比較は `figures/comparison/` に発行します。図の元行は完全値CSVで読み、図の条件TXTからCSVと式を辿れます。元行CSV、条件TXT、画像の対応はHTMLまたは `metadata/output_index.json` で確認します。[グラフと結果を読む](../docs/user_manual.md#6-グラフと結果を読む)

保存したStudyで複数手法の候補を同じ評価条件ごとに見比べる場合は、横断診断を指定して別の比較を保存します。

```powershell
py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic compare results/yacht-current/calculation/study --by-method --cross-method-pareto --run-dir results/yacht-cross-comparison
py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic outputs results/yacht-cross-comparison --output results/yacht-cross-readout
```

横断図は `figures/comparison/candidates/` に発行します。図の条件、手法ごとの取得範囲、適格性、探索予算は同じ出力から確認できます。

完了した監査の再出力は、元の比較とともに `--audit` へ保存済み監査を指定します。 `choose` に基づく監査では元の `--decision` を併記します。採点・集計・発行は同じ照合処理で元の比較、固定した式、係数状態と監査を結びます。別の比較に対する監査や、保存した公開入力座標が欠ける監査は受け付けません。読解に使う式の対と表を指定して取り出す場合は公開SDKの `read_report_evidence` を使えます。 [通常の発行と保存値の読込](../docs/user_manual.md#6-グラフと結果を読む)

計算一式を移す場合は、準備・探索・Study・比較・追加解析の相対配置を保ちます。別環境で発行するときは、移動後の比較と保存済み監査を指定します。

```powershell
py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic outputs results/yacht-current/calculation/comparison --audit results/yacht-current-final/test --output results/yacht-current-readout
```

複数の実行を集計するには、例えば次の内容を `results/cases.json` に保存します。パスはこのJSONからの相対です。 `audit` は実際に完了した監査、`score` は独立参照を含めて集計する `score.py` の出力先に指定します。

```json
{"hull groups":{"run":"yacht-current/calculation","audit":"yacht-current-final/test"},"later year":{"run":"noaa-current/calculation","audit":"noaa-current-external/test"},"clean dimensional":{"run":"dimensional-current/calculation","score":"dimensional-current-final"}}
```

```powershell
py -3.13 scripts/run_linux.py --profile core -- python benchmarks/collect.py results/cases.json --output results/current-readout
```

attempts.csvは予定手法/seedごとの実行状態、供給候補、適格代表、監査値を示します。summary.jsonはデータ/splitのhash、単位、用途、露出、領域を保持します。audit_subsets.csvは層・Train範囲・名前付き領域を分けます。同じ観測の再実行を独立データへ数えず、重なる領域の件数を合算しません。

## 合成入力を別途準備する

通常の比較は上記の凍結表を使います。新しい合成入力を明示的に用意する場合だけ、2用途のraw生成入口を使います。

```powershell
py -3.13 scripts/run_linux.py --profile core -- python scripts/benchmark_symbolic.py --case dimensional_sparse --data-seed 123 --output results/new-input
```

出力は表・split・scorer-only参照・metadataとinput.jsonのdata/split部分です。探索設定やstudy planは作りません。別の入力seed/表は別の比較として扱い、既存dataの表や露出履歴を上書きしません。生成だけで探索・fit・Final採点は行いません。

Yachtの元資料から入力を再現する場合は、`py -3.13 scripts/prepare_validation_data.py --out results/yacht-acquisition` を使います。同梱済みの `source.zip` と `source.sha256` を出力先の `yacht` サブディレクトリに置くと `--offline` で再現できます。既定の分割seedは42です。[固定入力と由来](../data/README.md)

## 機構と保存の確認

[既知外枠](partial_equations/README.md)と[制約](constraints/README.md)の補助scriptは入力生成だけを担当し、探索・代表比較・Final監査は上記と同じ入口を使います。制約の別検証点の確認だけを完了済み監査へのpostcheckとして分離します。変更に直結する反例とnative伝播を確認します。性能データセットを増やす入口にはしません。native→portable→保存再読込の数値/無効値一致と、単位・式・固定要求・Final隔離を区別して確認します。[テストの責務](../tests/README.md)と[現在の仕様](../docs/developer_spec.md)を参照します。

候補予算・全行・全列を維持し、モデル資産はpretrainedの固定manifestを共有します。旧計算結果のreaderや旧runの再現計画は通常入口へ置きません。必要な性能証拠は現行sourceから新しく生成します。
