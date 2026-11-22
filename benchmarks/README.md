# 比較実験

共通入力・単位・要求を固定し、Trainで探索/fit、Selectionで手法ごとの代表を固定して、同じ観測の誤差と元入力AST複雑度を比較します。Finalは代表固定後の明示監査で使い、採点後に再選択しません。評価用途と由来は[data/README.md](../data/README.md)が正本です。

## 用途と設定

| 用途 | 代表・実行設定 | study plan |
| --- | --- | --- |
| 群を分けた多変量実測・精度/式サイズ | [Yacht](yacht/README.md)、[main.json](yacht/main.json) | [study-plan.json](yacht/study-plan.json) |
| 三角関数・分母・角度・8,000学習行 | [refraction](refraction/README.md)、[main.json](refraction/main.json) | [study-plan.json](refraction/study-plan.json) |
| 少数実測・係数単位・解釈の限界 | [Langmuir](langmuir/README.md)、[main.json](langmuir/main.json) | [study-plan.json](langmuir/study-plan.json) |
| 同地点の別年・固定代表の採否 | [NOAA](noaa/README.md)、[main.json](noaa/main.json) | [study-plan.json](noaa/study-plan.json) |
| 非線形・ノイズ・内挿/外挿 | [nonlinear_noisy_ood](nonlinear_noisy_ood/README.md)、[main.json](nonlinear_noisy_ood/main.json) | [study-plan.json](nonlinear_noisy_ood/study-plan.json) |
| 複数単位・不要特徴・元座標の式 | [dimensional_sparse](dimensional_sparse/README.md)、[main.json](dimensional_sparse/main.json) | [study-plan.json](dimensional_sparse/study-plan.json) |
| 指定式の係数推定 | [NIST Chwirut2](nist.md)、scripts/benchmark_nist.py | 全54行・公式2開始点。holdoutなし |

変更した責務を担当する代表と手法だけを選びます。主5はPySR / ParFam / TorchSISSO / E2E / PhySO、mean/linearは基準です。7件や全手法の総当たりを通常運用にしません。main.jsonは各用途の明示設定です。実行する手法を絞る場合はsearch.enginesと対応するengine_options/runtimesを一緒に編集し、入力・split・要求・候補保持方針は維持します。数値予算は設定条件であり、短い一律timeoutを精度限界と読みません。

## 探索とSelection比較

workspace直下から実行します。使う既存profileをsource更新後に--buildで更新してください。新しい出力名を使います。

```powershell
python scripts/run_linux.py --config benchmarks/yacht/main.json --study-plan benchmarks/yacht/study-plan.json --run-dir results/yacht-current/calculation --compare
```

入力はdata/の固定表とsplitを参照します。runにprepare、native候補、評価、comparisonと出力を保存します。探索完了、候補なし、変換拒否、適格代表なし、timeout/OOMは分けます。共通形式でもnativeの探索範囲は同一ではありません。

## 固定代表の明示監査

```powershell
python scripts/run_linux.py --profile core -- python benchmarks/score.py --comparison results/yacht-current/calculation/comparison --output results/yacht-current-final
```

既に露出した表を使う開発時の監査です。全ての現行study planはknown_exposedを保持します。比較の代表IDとstudy hashを照合し、Finalでfitや選択をしません。採点前に適格代表がない場合は、その状態を残します。

NOAAは内部Finalを持たず、同地点の別年を外部表として指定します。

```powershell
python scripts/run_linux.py --config benchmarks/noaa/main.json --study-plan benchmarks/noaa/study-plan.json --run-dir results/noaa-current/calculation --compare
python scripts/run_linux.py --profile core -- python benchmarks/score.py --comparison results/noaa-current/calculation/comparison --external data/noaa/external-2026/request.json --output results/noaa-current-external
```

NOAAの既定planは絶対RMSE3 Kと、公開入力領域内でlinearから0.1 K改善する条件を別々に保持します。ともに例示の工学条件で、物理機構の真偽を判定しません。nonlinear_noisy_oodはRMSE0.15の既定条件とregion層別、dimensional_sparseはspeedの内挿/外挿領域を保存します。後者に新しい許容誤差を仮定しません。

## 保存した実行を読む

完了した監査の再出力は同じcomparisonに--auditを指定します。採点表やモデルを読み直して新しい候補を作る処理を表示層へ加えません。

```powershell
python scripts/run_linux.py --profile core -- python benchmarks/score.py --comparison results/yacht-current/calculation/comparison --audit results/yacht-current-final/test --output results/yacht-current-readout
```

複数runは任意のJSONに列挙してbenchmarks/collect.pyで集計します。パスはこのJSONからの相対です。

```json
{"hull groups":{"run":"yacht-current/calculation","audit":"yacht-current-final/test"},"later year":{"run":"noaa-current/calculation","audit":"noaa-current-external/test"}}
```

```powershell
python scripts/run_linux.py --profile core -- python benchmarks/collect.py results/cases.json --output results/current-readout
```

attempts.csvは予定手法/seedごとの実行状態、供給候補、適格代表、監査値を示します。summary.jsonはデータ/splitのhash、単位、用途、露出、領域を保持します。audit_subsets.csvは層・Train範囲・名前付き領域を分けます。同じ観測の再実行を独立データへ数えず、重なる領域の件数を合算しません。

## 合成入力を別途準備する

通常の比較は上記の凍結表を使います。新しい合成入力を明示的に用意する場合だけ、2用途のraw生成入口を使います。

```powershell
python scripts/run_linux.py --profile core -- python scripts/benchmark_symbolic.py --case dimensional_sparse --data-seed 123 --output results/new-input
```

出力は表・split・scorer-only参照・metadataとinput.jsonのdata/split部分です。探索設定やstudy planは作りません。別の入力seed/表は別の比較として扱い、既存dataの表や露出履歴を上書きしません。生成だけで探索・fit・Final採点は行いません。

## 機構と保存の確認

[既知外枠](partial_equations/README.md)と[制約](constraints/README.md)の補助scriptは入力生成だけを担当し、探索・代表比較・Final監査は上記と同じ入口を使います。制約の別検証点の確認だけを完了済み監査へのpostcheckとして分離します。変更に直結する反例とnative伝播を確認します。性能データセットを増やす入口にはしません。native→portable→保存再読込の数値/無効値一致と、単位・式・固定要求・Final隔離を区別して確認します。[テストの責務](../tests/README.md)と[現在の仕様](../docs/developer_spec.md)を参照します。

候補予算・全行・全列を維持し、モデル資産はpretrainedの固定manifestを共有します。旧計算結果のreaderや旧runの再現計画は通常入口へ置きません。必要な性能証拠は現行sourceから新しく生成します。
