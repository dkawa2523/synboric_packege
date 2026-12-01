# ベンチマークの実行と監査

評価したい問いに合う観測・設定を一つ選び、Trainで探索・fitし、Selectionで試行と適用条件ごとに代表を固定します。代表に対するFinal・別年の外部観測・独立参照の監査は、比較の保存後に実行します。指定式の係数solverを調べる場合はNISTの全点fitを使用します。 [観測の出典・区画・露出](../data/README.md) · [実際に確認した結果と限界](../docs/validation.md)

同一の保存探索を裾の誤差で比較する場合は、評価計画の `scoring.primary` に `abs_error_p95`、`scoring.report` に表へ載せる指標を指定します。NOAAの3 Kと0.1 K改善は既存計画で宣言したRMSEの基準です。集計CSVの `criterion_metric` と `observed_score` から各判定に用いた尺度・値を読めます。 [再比較・監査の実行結果](../docs/validation.md#加重絶対誤差95点と固定幅時系列cv)

別の船型群で構造選択から係数fitまでを繰り返す性能を調べる場合は、同じYachtのProblemに交差検証のStudy計画を指定します。親Trainだけを使い、内側で選んだ手順を、外側の同じ行に対する事前指定の対照と比べます。標準のベンチマーク成績には固定分割の計画を使います。 [選択・実行・出力の手順](../docs/user_manual.md#評価指標と交差検証を選ぶ) · [実行できる計画](../examples/yacht-validation.json)

## 用途と設定

| 確認したいこと | 探索設定 | 評価計画 |
| --- | --- | --- |
| 船型を分けた実測群での予測精度と元座標の式サイズ | [Yacht](yacht/main.json)・[基準手法用の設定](yacht/baselines.yaml) | [Yachtの計画](yacht/study-plan.json) |
| 角度・分母を持つ式、8,000学習行での精度と費用 | [Refraction](refraction/main.json) | [Refractionの計画](refraction/study-plan.json) |
| 少数実測での係数単位、別途与えた機構式との比較 | [Langmuir](langmuir/main.json) | [Langmuirの計画](langmuir/study-plan.json) |
| 同じ地点の別年へ固定代表を適用したときの採否 | [NOAA](noaa/main.json) | [NOAAの計画](noaa/study-plan.json)・[監査条件](noaa/README.md) |
| 非線形・ノイズのある観測での内挿と外挿 | [Nonlinear Noisy OOD](nonlinear_noisy_ood/main.json) | [非線形の計画](nonlinear_noisy_ood/study-plan.json) |
| 複数単位と不要特徴を含む全6入力での式の探索 | [Dimensional Sparse](dimensional_sparse/main.json) | [寸法を持つ式の計画](dimensional_sparse/study-plan.json) |
| 指定式の2開始点からの係数推定 | [NIST Chwirut2の実行と判定](nist.md) | 全54行のfitを認証値に照合 |

以下はリポジトリ直下のPowerShell 7で実行します。Dockerとホスト側のPythonを用意し、使う手法に対応する固定profileをビルドしてください。E2Eを含む設定には固定モデル資産も必要です。実行ごとに新しい出力先を使用します。 [導入・固定profile](../docs/user_manual.md) · [モデル資産](../pretrained/README.md)

## 探索とSelection比較

タスクごとの保存先では `state.json`、予定した `jobs/`、実行と発行が入る `discover/`、Study・比較を一緒に保持します。採点・集計は確定した試行と保存比較を照合します。中止で始まらなかった試行の集計には、予定jobと理由が出ます。 [試行の保存仕様](../docs/developer_spec.md#native返却と数値受理)

### 配布版と同じ二手法で照合する

Dimensional SparseまたはRefractionで、配布版の検証と同条件のTorchSISSO・線形基準を実行します。両ケースとも固定coreとclassicを使います。元の `main.json` から使用する手法・設定だけを取り出し、ケース固有の入力列・予算・分割・seed・要求はそのまま使います。下記はDimensional Sparseの例です。Refractionでは先頭の値を `refraction` に変えて同じブロックを実行します。 [配布版で保存した比較](../docs/validation_history.md#固定代表を観測と独立参照で照合した結果)

```powershell
$caseName = 'dimensional_sparse'
$destination = "results/repeat-$caseName"
New-Item -ItemType Directory -Path $destination -ErrorAction Stop | Out-Null
$plan = Get-Content -Raw "benchmarks/$caseName/main.json" | ConvertFrom-Json -AsHashtable
$plan.search.engines = @('torchsisso', 'linear')
$plan.search.engine_options = @{ torchsisso = $plan.search.engine_options.torchsisso }
$plan.Remove('model_assets') | Out-Null
$plan | ConvertTo-Json -Depth 32 | Set-Content "$destination/problem.json" -Encoding utf8
$scorerFile = @{ dimensional_sparse = 'scorer-reference.json'; refraction = 'scorer-truth.json' }[$caseName]

py -3.13 scripts/run_linux.py --config "$destination/problem.json" --study-plan "benchmarks/$caseName/study-plan.json" --run-dir "$destination/calculation" --compare
py -3.13 scripts/run_linux.py --profile core --run-dir "$destination/audit-execution" -- python -m ml_platform_symbolic audit "$destination/calculation/study" --comparison "$destination/calculation/comparison" --run-dir "$destination/final"
py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic outputs "$destination/calculation/comparison" --audit "$destination/final" --output "$destination/readout"
py -3.13 scripts/run_linux.py --profile core -- python benchmarks/score.py --comparison "$destination/calculation/comparison" --audit "$destination/final" --reference "data/$caseName/$scorerFile" --output "$destination/reference"
```

最初に `calculation/outputs/report.html` で実行別の候補、Selectionの誤差、元入力ASTの複雑度、要求と費用を読みます。監査後は `readout/report.html` が元の観測との比較、`reference/reference_metrics.csv` が同じFinal行の独立参照との照合です。探索と監査の終了状態は各 `container_execution.json` に残ります。

### 別の手法や設定で実行する

例えばYachtの設定一式を比較する場合は次を使います。手法を絞るときは、選択した手法に合わせて `search.engines`、`engine_options`、`runtimes`、使用するモデル資産を設定します。全行・全列、候補の保持方針、手法固有の予算は比較する条件として保存します。

```powershell
py -3.13 scripts/run_linux.py --config benchmarks/yacht/main.json --study-plan benchmarks/yacht/study-plan.json --run-dir results/yacht-current/calculation --compare
```

### 疎な多項式族の比較

次はParFamでDimensional Sparseの全6入力の二乗・積から非線形項を一つ追加する族を調べる設定です。元座標のAST上限40と同じ観測を保ち、既定のParFam族との比較では、列挙した族、実行したfit数、終了理由、費用、固定代表の誤差を確認します。一次項にも上限を設ける場合は `max_affine_terms`、切片を除く場合は `include_intercept: false` を明示します。予算をそろえる対照の `max_family_fits` は適格なfitの予定数を制限します。 [ParFamの仕様](../docs/developer_spec.md#42-parfam)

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
py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic audit results/dimensional-sparse-family/study --comparison results/dimensional-sparse-family/comparison --run-dir results/dimensional-sparse-family-final
py -3.13 scripts/run_linux.py --profile core -- python benchmarks/score.py --comparison results/dimensional-sparse-family/comparison --audit results/dimensional-sparse-family-final --reference data/dimensional_sparse/scorer-reference.json --output results/dimensional-sparse-family-reference
```

## 固定代表の明示監査

凍結した代表を元のFinalで採点するYachtの例と、別年の外部表を監査するNOAAの例です。後からFinalラベルを受領する計画では、元の固定分割を `split.final_labels: deferred` で準備し、採点時に `--final-labels released.csv` を指定します。受領CSVの `sample_id` で固定Final行と照合します。凍結式の計算に外部の領域が必要なら、採点環境にも同じ拡張を導入し、`--runtime-extensions extensions.json` に信頼するモジュール名とバージョンを指定します。 [外部拡張の導入例](../examples/extensions/README.md)

```powershell
py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic audit results/yacht-current/calculation/study --comparison results/yacht-current/calculation/comparison --run-dir results/yacht-current-final
py -3.13 scripts/run_linux.py --config benchmarks/noaa/main.json --study-plan benchmarks/noaa/study-plan.json --run-dir results/noaa-current/calculation --compare
py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic audit results/noaa-current/calculation/study --comparison results/noaa-current/calculation/comparison --external data/noaa/external-2026/request.json --run-dir results/noaa-current-external
py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic outputs results/noaa-current/calculation/comparison --audit results/noaa-current-external --output results/noaa-current/readout
```

`readout/report.html` と `readout/tables/audit_metrics.csv` は有効行数と誤差を示します。NOAAでは絶対RMSE 3 K、指定領域での線形基準からのRMSE改善幅0.1 Kを別々に読みます。改善幅の判定は `readout/tables/audit_prediction_comparison.csv` で確認できます。両閾値には指標を明記します。集計の `selection_metric` と `selection_score` は代表固定時の指標と値、`criterion_metric` と誤差上限は用途監査の条件です。Nonlinear Noisy OODの計画のRMSE許容値は0.15、Dimensional Sparseには閾値がありません。適格代表や比較用の基準がない場合は、保存比較と監査の終了理由を確認してください。

### 採点専用の参照

Refractionの公開式、Nonlinear Noisy OODとDimensional Sparseのノイズなし参照は、標準の `audit` で内部Finalの監査を保存してから `score.py --comparison ... --audit ... --reference ...` に渡します。`reference.json` に比較・監査・独立参照の指紋を保存します。ノイズなし参照は `reference_metrics.csv` の参照領域ごとの分母と有効数、式参照は `reference-formulas/` の宣言域・係数点と同値判定を確認します。参照式に `domain` があれば、その式の公開単位で指定した領域を使います。元観測上の誤差、有限点での参照一致、式の同値判定は別々の結果です。 [参照ファイルと由来](../data/README.md)

`reference_metrics.csv` の点予測指標列はStudyの `scoring.report` の順です。誤差の単位は `error_unit`、R²は無次元です。式同値の判定理由は `reason`、数値採点の未算出理由は `metric_reason` に出ます。現行版で再集計する場合は元の参照と監査から採点し直します。

参照値CSVでは `values.column` を監査targetに対応づけ、`values.unit` で測定単位を指定します。量の役割と種別は監査targetから引き継ぎ、`values.coordinate_role` と `values.quantity_kind` で明示して照合できます。式参照では `schema` の入力列とtargetの両方で役割・種別・単位と校正の対応が必要です。監査CSVの入力単位に独自名を使う場合は、参照式の `schema.unit_definitions` でも同じ名前を同じ意味に解決できるよう指定します。絶対温度と温度差を比較する指定は誤差計算前に拒否されます。

参照値CSVを特定範囲で採点する場合は、例えば Dimensional Sparse の `scorer-reference.json` の最上位に `"domain": {"speed": [null, 2]}` を追加します。表の相対パスを保つか新しい場所に合わせてください。境界は凍結した監査入力の公開単位で両端を含みます。`region_column` を併用した場合、各行の分母は指定域とそのラベルの共通部分です。`reference_metrics.csv` の `domain`、`domain_units`、`quantity`、`n_rows`、`n_valid` を誤差と合わせて読めます。

## 保存した実行を読む

比較と監査を移すときは、準備・探索・Study・比較・追加解析の相対配置を保ちます。保存した監査を別の出力先へ発行する例です。`choose` で確定した判断を使う監査には元の `--decision` も指定してください。図・式・元行CSVの読み方は利用マニュアルにまとめています。 [図表と保存結果の読み方](../docs/user_manual.md)

```powershell
py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic outputs results/yacht-current/calculation/comparison --audit results/yacht-current-final --output results/yacht-current-readout
```

手法を横断した候補診断が必要なら、同じStudyで別の比較を保存します。手法の取得範囲・適格性・予算と一緒に `figures/comparison/candidates/` を読みます。

```powershell
py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic compare results/yacht-current/calculation/study --by-method --cross-method-pareto --run-dir results/yacht-cross-comparison
py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic outputs results/yacht-cross-comparison --output results/yacht-cross-readout
```

複数ケースの集計には、新規計算した対象を列挙したJSONを作ります。次の2ケースを上の手順で実行した場合、以下を `results/repeat-cases.json` に保存します。パスはこのJSONからの相対です。`audit` は保存監査、`reference` はその監査と照合した独立参照のディレクトリです。Selectionだけを読む場合は `run` を指定します。その集計には監査未指定が表示されます。監査を指定すると監査時の観測履歴と実際の証拠の役割も一覧に入ります。

```json
{
  "Dimensional Sparse": {"run": "repeat-dimensional_sparse/calculation", "audit": "repeat-dimensional_sparse/final", "reference": "repeat-dimensional_sparse/reference"},
  "Refraction": {"run": "repeat-refraction/calculation", "audit": "repeat-refraction/final", "reference": "repeat-refraction/reference"}
}
```

```powershell
py -3.13 scripts/run_linux.py --profile core -- python benchmarks/collect.py results/repeat-cases.json --output results/repeat-collection
```

`attempts.csv` は予定手法・seed、実行状態、候補数、固定代表と監査値を示します。集計は公開済み比較が参照する準備か、ランチャーの `state.json` が参照する計画を使います。準備も試行も結び付けられないケースは予定数不明となります。`summary.json` で表・分割・用途・露出を、`audit_subsets.csv` で層・Trainの各軸範囲・名前付き領域を確認します。重なる領域は同じ行を含みます。複数ケースのCSVは指定した報告指標の和集合を列に取り、各ケースが選んだ指標だけに値を出します。監査区画は `audit_partition`、用途判定の尺度・値・上限は `criterion_metric`・`observed_score`・`maximum_error` で読めます。

## 合成入力を別途準備する

固定表の代わりに別seedで新しい合成観測を作るときは、新しい出力先を指定します。生成物は元表・分割・採点専用参照・メタデータと `input.json` のdata/split部分です。この後に利用する探索設定とstudy planは別途選びます。Yachtの元ZIPからのオフライン再取得手順はデータの索引に記載しました。 [入力の再現と出典](../data/README.md)

```powershell
py -3.13 scripts/run_linux.py --profile core -- python scripts/benchmark_symbolic.py --case dimensional_sparse --data-seed 123 --output results/new-input
```

## 機構と保存の確認

既知外枠に対する全体損失を調べる4対照と、応答制約の適用段階を調べる対照には専用の入力生成があります。生成後は上記と同じランチャー・代表選択・監査を使います。応答制約の別検証点の判定は、保存済みの監査と比較先を指定して実行します。 [既知外枠の操作](partial_equations/README.md) · [有限応答の操作](constraints/README.md) · [機構試験の範囲](../tests/README.md)
