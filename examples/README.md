# 利用例

解きたい問いに近い例を選びます。例の観測は合成で、比較や保存後の利用を確かめるためのものです。実測を含む用途別の評価と、その判断範囲は別の文書に記載します。[比較実験](../benchmarks/README.md) [実行と検証](../docs/validation.md)

## 入力と探索

リポジトリ直下から実行し、毎回新しい出力先を指定します。初回および実行コードを更新した後は使用するprofileを `--build` で更新します。以下は同じprofileを再利用する例です。[導入と最小実行](../docs/user_manual.md#2-導入と最小実行)

```powershell
py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic validate examples/input/input_demo.json
py -3.13 scripts/run_linux.py --profile core -- python examples/basic.py --output results/basic-example
py -3.13 scripts/run_linux.py --profile core -- python examples/basic.py --engine dictionary --output results/dictionary-example
```

[入力例](input/README.md) はCSVの列、単位、分割、応答条件の宣言を確認します。[basic.py](basic.py) はmean・linear・dictionaryを同じSelectionで比較します。作業ルートの `outputs/report.html` で手法内の保存候補とParetoを読み、3手法の例では固定代表の比較へ進みます。dictionaryだけの例は同一手法内の候補と観測診断を読む場合に使います。保存済み候補をIDで指定して静的図を発行する方法はマニュアルを参照してください。[再描画](../docs/user_manual.md#63-再描画)

## 問いから選ぶ

| 問い | 例と読む結果 |
| --- | --- |
| 元の式から初期勾配、飽和値、成立条件を読みたい | [formula.py](formula.py) の `saturation-symbolic-output/report.html` と `saturation-bound-output/report.html` で、数量の定義、未値係数、値指定後の点値を比較する。 `constraint-fixed-output/report.html` では宣言した係数条件だけで一定の量を読む |
| 観測に同程度に当たる二式の違いを見つけたい | [support.py](support.py) の `result/report.html` で固定条件での応答、二式の差、観測上の支持を読む。局所係数応答は、明示した未fit係数点で観測における係数方向の重なりを示す |
| 同じ観測から二式の数量差を推定したい | [paired_quantity.py](paired_quantity.py) は同じ独立実験群を両式へ再標本化し、指定点の予測差と条件付き区間を `result/report.html` に保存する。基準fitと元の二式を同梱し、受取側Studyで元の左右順の要求を実行する |
| 観測から選んだ構造で、係数の精度を別観測から判定したい | [coefficient_inference.py](coefficient_inference.py) は二式をSelectionで比較し、選んだ式だけを別Studyへ渡す。新しい試料で求めた傾きを独立な閉形式と照合し、そのfitの非減少性、既知誤差との整合性、区間幅を判断する。元構造とfitを `result/report.html` に保存する |
| 元の応答条件を持つ式を複数実験に使いたい | [group_fit.py](group_fit.py) は受け取った式の元条件で共有傾きを決め、受取側のTrainから実験別係数を共同fitする。`result/report.html` と `receive-001/predictions.csv` で係数、必要列、別実験の無効理由を読む。元の式と再実行要求も同梱する |
| 比較と係数fitで何を等重みにするか決めたい | [comparison_risk.py](comparison_risk.py) の `rows/output/report.html` と `equal_groups/output/report.html` は、同じ式でも評価の母集団で順位が逆転する例。`--fit-demo` は評価を行等重みのままにし、Trainの定数fitが行等重みで約0.099、群等重みで5になる例を `fit-reading.json` に保存する |
| 既知外枠・単位・入力の制約を宣言したい | [partial_equations.py](partial_equations.py) は既知外枠と未知関数、[units.py](units.py) は単位付きの複数未知関数、[geometry.py](geometry.py) は組成の入力制約と座標変換を扱う。いずれも `outputs/report.html` を開く |
| 絶対値と変化量を区別し、保存式を使いたい | [response.py](response.py) は指定変化量に関する用途判断と絶対水準を分ける。 `result/report.html` には名前付き対象を同梱し、 `new-response/` には選んだ1式の新入力2行 `before` → `after` の予測差を保存する |
| 独立な校正と予測区間の被覆を確認したい | [prediction_intervals.py](prediction_intervals.py) は40群で校正して別の40群で監査する。 `outputs/report.html` と `outputs/tables/interval_audit_points.csv` で行被覆率と群同時被覆率の分母、既露出Finalの履歴を読む |
| 採否条件を決めて後から観測を受け取り、式を別環境で使いたい | [audit_reuse.py](audit_reuse.py) は直線のFinalラベルを後受領し、飽和式は別観測表で全候補を監査する。 `receiver/result/report.html` とSDKの指定読込で二式・絶対基準・相対基準を確認し、`receiver/new-calculation/` で持ち出した式の新入力と単位換算を読む |
| 測定誤差を含む数量の尤度差と次の測定条件を調べたい | [measurement_errors.py](measurement_errors.py) の `example.json` から点値、数値交差、信頼水準が未確定の理由、競合モデルの測定条件へ進む。基準fit、端点、最大未評価幅を読み、利用できるTrain基準fitを `profile-result/` から実行する |
| Train再標本化と探索seedの影響を区別したい | [stability.py](stability.py) は親入力と実験計画を準備する。[run_stability.py](../scripts/run_stability.py) がその計画を使って各試行を起動する |
| 数値非受理だった返却式の意味を調べたい | [native_interpretation.py](native_interpretation.py) は現行Studyと実在する `@native_output` のIDを受け、元式・元条件、形式化できた範囲と未確定理由を `output/report.html` に保存する |
| 手法、定義域、解析処理を拡張したい | [明示的な拡張の例](extensions/README.md) は別途導入した教材パッケージで探索、解析、保存後の推論を確認する |

```powershell
py -3.13 scripts/run_linux.py --profile core -- python examples/formula.py --run-dir results/formula-example
py -3.13 scripts/run_linux.py --profile core -- python examples/support.py --output results/support-example
py -3.13 scripts/run_linux.py --profile core -- python examples/group_fit.py --run-dir results/group-fit-example
py -3.13 scripts/run_linux.py --profile core -- python examples/comparison_risk.py --run-dir results/risk-example
py -3.13 scripts/run_linux.py --profile core -- python examples/partial_equations.py --enumerate --output results/partial-example
py -3.13 scripts/run_linux.py --profile core -- python examples/units.py --output results/units-example
py -3.13 scripts/run_linux.py --profile core -- python examples/geometry.py --output results/geometry-example
py -3.13 scripts/run_linux.py --profile core -- python examples/response.py --output results/response-example
py -3.13 scripts/run_linux.py --profile core -- python examples/prediction_intervals.py --output results/prediction-intervals-example
py -3.13 scripts/run_linux.py --profile core -- python examples/audit_reuse.py --run-dir results/audit-reuse-example
py -3.13 scripts/run_linux.py --profile core -- python examples/measurement_errors.py --run-dir results/measurement-example
py -3.13 scripts/run_linux.py --profile equation-evidence -- python examples/coefficient_inference.py --run-dir results/coefficient-inference-example
```

`audit_reuse.py` は固定した合成観測で、独立に計算した参照誤差と監査値を照合します。二つの式構造で、代表固定・監査・受取側の点予測を実行します。外部観測は、元のIDを保って行順と入力・目的値の単位を変えた表でも再監査します。比較域の上端 `1.4 m` と観測 `140 cm` を同じ点として扱い、誤差・比較の判定・既露出の履歴を確認します。受取側の `original_observations_final` と `original_observations_external` を指定読込し、保存した原表の文字列と実単位を行IDで照合します。

電流・時間・電荷のデータにも、同じ単位宣言を使えます。CSV列が `current,time,charge` の場合、`data.units` に `{"current":"mA","time":"ms","charge":"uC"}` を指定し、保存後にA・sで測った新しい入力を使うときは `model.predict(frame, units={"current":"A","time":"s"}, output_unit="C")` で実単位を指定します。[単位換算・保存・新入力のテスト](../tests/test_general_units.py)

独自単位の例では、研究室の `aqv` を `1/400 L` として追加し、元観測と受取側の新CSVで使用します。追加定義は元の設定の `data.unit_definitions` または受取側 `predict --unit-definitions` に指定します。使用した定義と出典は実行結果から確認できます。 [設定例](../docs/user_manual.md#32-自分のcsvで指定する) · [受取側での実行](../docs/user_manual.md#7-採用解釈保存)

単位を変えて宣言した同じ境界を比べる場合は、式の定義域を指定した公開解析と凍結Predictionの両方を確認します。式中の十進リテラルと分数は同じ実数で比較でき、予測で有限な値が出るかは実行結果で確かめます。配布の数量再計算例は、元の数量種別と元式状態を保持します。 [式のみの解析](../docs/user_manual.md#91-観測なしの数学的性質と数量) · [配布と新CSV](../docs/user_manual.md#式を渡す新しいcsvで使う)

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

`paired_quantity.py` の `result` ディレクトリは `python -m ml_platform_symbolic evidence PATH_TO_RESULT` から開けます。一覧で数量差の回答を選び、同じコマンドに `--answer '回答ID'` を加えると、二式、係数状態、該当の保存行と図をまとめて取得できます。 [保存結果を指定して読む](../docs/user_manual.md#6-グラフと結果を読む)
