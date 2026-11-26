# 比較実験

基盤がどの種類の失敗を検出できるか、各手法がどの条件で有用かを、用途ごとの代表で調べます。共通入力・単位・要求を固定し、Trainで探索とfit、Selectionで手法ごとの代表を固定します。同じ観測での誤差、元入力ASTの複雑度、要求適格性、費用を読み、必要に応じて固定した式をFinalか外部観測で監査します。観測の由来、固定分割、露出履歴はデータの索引を参照してください。[ベンチマーク入力](../data/README.md)

## 用途と設定

| 用途 | 代表・実行設定 | study plan |
| --- | --- | --- |
| 群を分けた多変量実測・精度と式サイズ | [Yachtの設定](yacht/main.json)、[基準手法のみ](yacht/baselines.yaml) | [study-plan.json](yacht/study-plan.json) |
| 三角関数・分母・角度・8,000学習行 | [refractionの設定](refraction/main.json) | [study-plan.json](refraction/study-plan.json) |
| 少数実測・係数単位・解釈の限界 | [Langmuirの設定](langmuir/main.json) | [study-plan.json](langmuir/study-plan.json) |
| 同地点の別年・固定代表の採否 | [NOAA](noaa/README.md)、[main.json](noaa/main.json) | [study-plan.json](noaa/study-plan.json) |
| 非線形・ノイズ・内挿と外挿 | [nonlinear_noisy_oodの設定](nonlinear_noisy_ood/main.json) | [study-plan.json](nonlinear_noisy_ood/study-plan.json) |
| 複数単位・不要特徴・元座標の式 | [dimensional_sparseの設定](dimensional_sparse/main.json) | [study-plan.json](dimensional_sparse/study-plan.json) |
| 指定式の係数推定 | [NIST Chwirut2](nist.md)、[実行スクリプト](../scripts/benchmark_nist.py) | 全54行・公式2開始点による参照値との照合 |

調べる失敗に対応する代表と手法を選びます。主手法はPySR、ParFam、TorchSISSO、E2E、PhySOで、meanとlinearは基準です。手法を絞る場合は `search.engines` と対応する `engine_options`、`runtimes` を合わせて変更し、入力・分割・要求・候補保持方針はその比較で維持します。実行上限と手法固有の予算は設定に従います。終了理由と観測上の誤差を併記して判断します。

LangmuirではCSVの圧力kPaと吸着量mol/kgを直接宣言します。自由探索の式を機構参照式と比べる場合は、機構を仮定した側の知識条件を明示します。dimensional_sparseは全6入力、加減乗除、元入力AST40節点の要求を保ち、外側のworker上限と各手法の探索予算を区別します。ParFamの稠密な族の事前サイズは元座標に戻した式の複雑度とは別です。speedの領域境界2.0 m/sは両側に含めます。固定観測にちょうど2.0 m/sの行はありません。

## 探索とSelection比較

次はYachtの主5手法と基準手法を比較する例です。リポジトリ直下で、必要なprofileとE2Eの固定モデル資産を準備し、新しい出力名を指定します。初回と実行コード更新時のprofileの更新はマニュアルを参照してください。[導入と最小実行](../docs/user_manual.md#2-導入と最小実行)

```powershell
py -3.13 scripts/run_linux.py --config benchmarks/yacht/main.json --study-plan benchmarks/yacht/study-plan.json --run-dir results/yacht-current/calculation --compare
```

設定は `data/` の固定表と分割を参照します。実行先に凍結入力、native候補、評価、比較と読解出力が残ります。探索完了、候補なし、変換拒否、適格代表なし、timeout、OOMを保存した実行状態から区別します。

最初にrun内の `outputs/report.html` を開きます。**Method results** では手法・seed・同条件の候補とParetoを開き、選んだ候補の観測診断を読みます。**Equation comparison** では固定式のペアと区画を選び、両式、条件、共通尺度の観測対予測・残差、同じ観測行での予測差を読みます。数値表と全精度式も同じ出力先に保存します。

## 固定代表の明示監査

```powershell
py -3.13 scripts/run_linux.py --profile core -- python benchmarks/score.py --comparison results/yacht-current/calculation/comparison --output results/yacht-current-final
```

探索ケースのFinalとNOAAの保持外部観測は既露出です。監査では比較で固定した代表IDとStudyのハッシュを照合します。適格代表がなければその状態を記録します。実際に得た結果と、このデータから判断できる範囲は検証記録を参照してください。[実行と検証](../docs/validation.md)

NOAAは内部Finalを持たず、同地点の別年を外部表として指定します。

```powershell
py -3.13 scripts/run_linux.py --config benchmarks/noaa/main.json --study-plan benchmarks/noaa/study-plan.json --run-dir results/noaa-current/calculation --compare
py -3.13 scripts/run_linux.py --profile core -- python benchmarks/score.py --comparison results/noaa-current/calculation/comparison --external data/noaa/external-2026/request.json --output results/noaa-current-external
```

NOAAの計画は、絶対RMSE 3 Kと、指定入力領域でlinearよりRMSEが0.1 K以上小さい条件を別々に評価します。いずれも例示の工学条件です。nonlinear_noisy_oodの計画はRMSE 0.15を許容値に指定し、領域別の指標を残します。dimensional_sparseの計画は領域を指定し、許容値は設定していません。

## 保存した実行を読む

手法群のPNG/SVGは `figures/methods/`、固定式比較は `figures/comparison/` に発行します。元行CSV、条件TXT、画像の対応はHTMLまたは `metadata/output_index.json` で確認します。[グラフと結果を読む](../docs/user_manual.md#6-グラフと結果を読む)

保存したStudyで複数手法の候補を同じ評価条件ごとに見比べる場合は、横断診断を指定して別の比較を保存します。

```powershell
py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic compare results/yacht-current/calculation/study --by-method --cross-method-pareto --run-dir results/yacht-cross-comparison
py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic outputs results/yacht-cross-comparison --output results/yacht-cross-readout
```

横断図は `figures/comparison/candidates/` に発行します。図の条件、手法ごとの取得範囲、適格性、探索予算は同じ出力から確認できます。

完了した監査の再出力は、元の比較とともに `--audit` へ保存済み監査を指定します。元の式・係数・監査値を再利用します。

```powershell
py -3.13 scripts/run_linux.py --profile core -- python benchmarks/score.py --comparison results/yacht-current/calculation/comparison --audit results/yacht-current-final/test --output results/yacht-current-readout
```

複数の実行を集計するには、例えば次の内容を `results/cases.json` に保存します。パスはこのJSONからの相対です。 `audit` は実際に完了した監査に指定します。

```json
{"hull groups":{"run":"yacht-current/calculation","audit":"yacht-current-final/test"},"later year":{"run":"noaa-current/calculation","audit":"noaa-current-external/test"}}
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

## 機構と保存の確認

[既知外枠](partial_equations/README.md)と[制約](constraints/README.md)の補助scriptは入力生成だけを担当し、探索・代表比較・Final監査は上記と同じ入口を使います。制約の別検証点の確認だけを完了済み監査へのpostcheckとして分離します。変更に直結する反例とnative伝播を確認します。性能データセットを増やす入口にはしません。native→portable→保存再読込の数値/無効値一致と、単位・式・固定要求・Final隔離を区別して確認します。[テストの責務](../tests/README.md)と[現在の仕様](../docs/developer_spec.md)を参照します。

候補予算・全行・全列を維持し、モデル資産はpretrainedの固定manifestを共有します。旧計算結果のreaderや旧runの再現計画は通常入口へ置きません。必要な性能証拠は現行sourceから新しく生成します。
