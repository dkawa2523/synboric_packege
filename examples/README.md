# 利用例

解きたい問いに近い例を選びます。例の観測は合成で、比較や保存後の利用を確かめるためのものです。実測を含む用途別の評価と、その判断範囲は別の文書に記載します。[比較実験](../benchmarks/README.md) [実行と検証](../docs/validation.md)

## 入力と探索

リポジトリ直下から実行し、毎回新しい出力先を指定します。初回および実行コードを更新した後は使用するprofileを `--build` で更新します。以下は同じprofileを再利用する例です。[導入と最小実行](../docs/user_manual.md#2-導入と最小実行)

```powershell
py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic validate examples/input/input_demo.json
py -3.13 scripts/run_linux.py --profile core -- python examples/basic.py --output results/basic-example
py -3.13 scripts/run_linux.py --profile core -- python examples/basic.py --engine dictionary --output results/dictionary-example
```

[入力例](input/README.md) はCSVの列、単位、分割、応答条件の宣言を確認します。[basic.py](basic.py) はmean・linear・dictionaryを同じSelectionで比較します。出力先の `report.html` で手法内の保存候補とParetoを読み、3手法の例では固定代表の比較へ進みます。dictionaryだけの例は同一手法内の候補と観測診断を読む場合に使います。保存済み候補をIDで指定して静的図を発行する方法はマニュアルを参照してください。[再描画](../docs/user_manual.md#63-再描画)

## 問いから選ぶ

| 問い | 例と読む結果 |
| --- | --- |
| 元の式から初期勾配、飽和値、成立条件を読みたい | [formula.py](formula.py) の `saturation-symbolic-output/report.html` と `saturation-bound-output/report.html` で、数量の定義、未値係数、値指定後の点値を比較する。 `constraint-fixed-output/report.html` では宣言した係数条件だけで一定の量を読む |
| 観測に同程度に当たる二式の違いを見つけたい | [support.py](support.py) の `result/report.html` で固定条件での応答、二式の差、観測上の支持を読む。局所係数応答は、明示した未fit係数点で観測における係数方向の重なりを示す |
| 比較時に何を等重みにするか決めたい | [comparison_risk.py](comparison_risk.py) の `rows/output/report.html` と `equal_groups/output/report.html` で、観測行と群のどちらを等重みにするかで2式の順位が逆転する例を読む。ゼロ基準と編集可能なStudy設定も残す |
| 既知外枠・単位・入力の制約を宣言したい | [partial_equations.py](partial_equations.py) は既知外枠と未知関数、[units.py](units.py) は単位付きの複数未知関数、[geometry.py](geometry.py) は組成の入力制約と座標変換を扱う |
| 絶対値と変化量を区別し、保存式を使いたい | [response.py](response.py) は指定変化量に関する用途判断と絶対水準を分ける。 `result/report.html` には名前付き対象を同梱し、 `new-response/` には選んだ1式の新入力2行 `before` → `after` の予測差を保存する |
| 独立な校正と予測区間の被覆を確認したい | [prediction_intervals.py](prediction_intervals.py) は40群で校正して別の40群で監査する。出力先の `report.html` と `tables/interval_audit_points.csv` で行被覆率と群同時被覆率の分母、既露出Finalの履歴を読む |
| 測定誤差を含む数量の区間と次の測定条件を調べたい | [measurement_errors.py](measurement_errors.py) の `example.json` から点値、区間、競合モデルの測定条件へ進む。既知誤差で区間を求める例では、利用可能なら回答に用いたTrain基準fitも `profile-result/` に同梱する |
| Train再標本化と探索seedの影響を区別したい | [stability.py](stability.py) は親入力と実験計画を準備する。[run_stability.py](../scripts/run_stability.py) がその計画を使って各試行を起動する |
| 数値非受理だった返却式の意味を調べたい | [native_interpretation.py](native_interpretation.py) は現行Studyと実在する `@native_output` のIDを受け、元式・元条件、形式化できた範囲と未確定理由を `output/report.html` に保存する |
| 手法、定義域、解析処理を拡張したい | [明示的な拡張の例](extensions/README.md) は別途導入した教材パッケージで探索、解析、保存後の推論を確認する |

```powershell
py -3.13 scripts/run_linux.py --profile core -- python examples/formula.py --run-dir results/formula-example
py -3.13 scripts/run_linux.py --profile core -- python examples/support.py --output results/support-example
py -3.13 scripts/run_linux.py --profile core -- python examples/comparison_risk.py --run-dir results/risk-example
py -3.13 scripts/run_linux.py --profile core -- python examples/partial_equations.py --enumerate --output results/partial-example
py -3.13 scripts/run_linux.py --profile core -- python examples/units.py --output results/units-example
py -3.13 scripts/run_linux.py --profile core -- python examples/geometry.py --output results/geometry-example
py -3.13 scripts/run_linux.py --profile core -- python examples/response.py --output results/response-example
py -3.13 scripts/run_linux.py --profile core -- python examples/prediction_intervals.py --output results/prediction-intervals-example
py -3.13 scripts/run_linux.py --profile core -- python examples/measurement_errors.py --run-dir results/measurement-example
```

電流・時間・電荷のデータにも、同じ単位宣言を使えます。CSV列が `current,time,charge` の場合、`data.units` に `{"current":"mA","time":"ms","charge":"uC"}` を指定し、保存後にA・sで測った新しい入力を使うときは `model.predict(frame, units={"current":"A","time":"s"}, output_unit="C")` で実単位を指定します。[単位換算・保存・新入力のテスト](../tests/test_general_units.py)

条件付き効果のALEやRHALEを調べる場合は `support.py --effects ale` または `--effects rhale` を、Effectorを含む `equation-analysis` profileで実行します。固定した入力経路の応答と、Train観測を参照した効果の条件を比べて読めます。

添付の評価図に対応する実行例では、合成観測または宣言式から図の根拠を作ります。各出力の `report.html` と `metadata/output_index.json` から図、式、計算条件を読めます。

```powershell
py -3.13 scripts/run_linux.py --profile core -- python examples/evaluation_figures.py --run-dir results/evaluation-observed
py -3.13 scripts/run_linux.py --profile core -- python examples/evaluation_formula_details.py --run-dir results/evaluation-formulas
py -3.13 scripts/run_linux.py --profile equation-evidence -- python examples/evaluation_profile.py --run-dir results/evaluation-likelihood
py -3.13 scripts/run_linux.py --profile core -- python examples/sobol.py --run-dir results/evaluation-sobol
```

`evaluation_figures.py` は一つのStudyから、観測上の固定比較、共通掃引での応答と二階までの偏微分、基準域・外挿域の対の距離行列、感度、2D候補標準偏差を発行します。`output/report.html` から元の要求と固定式を確認し、同じ内容を `output/figures/requests/` の複数パネルPNG/SVGでも読めます。

```powershell
py -3.13 scripts/run_linux.py --profile equation-analysis --build -- python examples/support.py --effects rhale --output results/support-effects
```

反復実験の入力例は次の2段階です。先に準備し、続いてホスト側から実行します。準備した親のSelectionを各試行で使い、Finalを採点しません。

```powershell
py -3.13 scripts/run_linux.py --profile core -- python examples/stability.py --run-dir results/stability-input-example
py -3.13 scripts/run_stability.py --prepared results/stability-input-example/parent --plan results/stability-input-example/stability-plan.json --run-dir results/stability-example
```

数値非受理の返却式を読むときは、現行実行で作ったStudyのパスと、対象一覧に保存された実際のIDを置き換えてください。 `--math-options` を省略すると、元条件を保持した因数分解を要求します。

```powershell
py -3.13 scripts/run_linux.py --profile core -- python examples/native_interpretation.py --study results/current/calculation/study --subject '<保存された対象ID>' --run-dir results/native-reading-example
```

## 保存結果から次の計算へ

`formula.py` の `observed-comparison/output/report.html` では、構成観測の $x=-1,0,1$ で $x$ と $x^3$ が一致します。 $x=1/2$ で左式 $x$ から右式 $x^3$ を引くと $3/8$ になり、観測上の一致と数学的な同値を別々に確認できます。同じ例の `outputs/report.html` は元有理式と比較右式を同梱します。 `new-input-original/` と `new-input-comparison/` で、元式の穴 $x=1$ が新入力でも無効になることと、比較式の同じ入力の点値を確認できます。 `plane-output/` と `new-input-plane/` は保存した二入力式とその新入力評価です。

どの結果でも、まずHTMLの「保存と次の利用」を開いて、実際の同梱物と必要な列・単位・対象名を確認します。新入力の計算は `README.txt`、`inputs.csv`、`predictions.csv`、`prediction_info.json` を一組として読みます。保存形式と再利用コードの説明はマニュアルに置きます。[採用・解釈・保存](../docs/user_manual.md#7-採用解釈保存)
