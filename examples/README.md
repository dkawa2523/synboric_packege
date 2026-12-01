# 利用例

リポジトリ直下から、問いに合う例を一つ選びます。以下は基盤の使い方を確かめる合成観測・式の例です。実測を用いた比較は、観測の出典、固定分割、Final露出と組み合わせて読みます。 [実測の評価用途](../data/README.md) · [ベンチマークの実行手順](../benchmarks/README.md)

## 入力と探索

初回はLinux DockerとホストのPythonを用意し、使うprofileを `--build` で準備します。実行ごとに新しい保存先を指定してください。以下はWindows PowerShellの例です。 [導入と最小実行](../docs/user_manual.md#2-導入と最小実行)

```powershell
py -3.13 scripts/run_linux.py --profile core --build -- python examples/basic.py --output results/basic
```

`results/basic/outputs/report.html` を開きます。**Method results** でmean、linear、dictionaryそれぞれの候補、誤差と複雑度の関係、選んだ候補の観測残差を確認できます。**Equation comparison** は各手法の固定代表を同じSelection 20行で比較します。探索と比較の記録は `calculation/` にあります。 [basic.py](basic.py)

| 次に試すこと | 実行 |
| --- | --- |
| 一手法の候補内でParetoと残差を読む | `py -3.13 scripts/run_linux.py --profile core -- python examples/basic.py --engine dictionary --output results/dictionary-example` |
| 自分のCSVに合わせる項目を確認する | `py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic validate examples/input/input_demo.json`。[観測表、単位、分割、候補の適格性](input/README.md) |
| 探索した式と手書きした式を同じStudyに入れる | 最初の実行でできた準備とlinearの発行済み成果物を[SDK例](../docs/user_manual.md#5-探索と比較を実行する)に指定する |

[固定幅の時系列CV](rolling_validation.py) は、日ごとに応答の傾きが変わる人工観測で直近6日を学習、1日を空けて次の4日を評価し、全取り置き観測の絶対誤差95%点をcmで示します。実行すると入力CSV・Problem・Study計画と図表が残ります。自分の観測では生成されたProblemのファイルと列、計画の時刻列・窓幅・構造を指定して通常のprepareとcross-validateを使います。群の重み付けによる値の違いは [comparison_risk.py](comparison_risk.py) の `--metric abs_error_p95` で比較できます。

```powershell
py -3 scripts/run_linux.py --profile core -- python examples/rolling_validation.py --run-dir results/rolling-example
```

[Yachtの交差検証計画](yacht-validation.json)は、船型群を内側・外側で分け、構造選択と係数fitを含む予測手順を評価します。 [準備・費用確認・実行・出力](../docs/user_manual.md#評価指標と交差検証を選ぶ)

## 問いから選ぶ

以下の実行欄は、リポジトリ内のLinux環境で実行するコマンドです。Windowsでは `py -3.13 scripts/run_linux.py --profile PROFILE --` の後へそのまま続けます。PROFILEは各表の指定を使います。結果欄の相対パスは例自身の指定出力先を基準にします。

### 式を比較し、結果を読む

| 問い | Profile ／ 実行 | 開く結果 |
| --- | --- | --- |
| 観測で同じように当たる式が、別の点でも同じか | `core` · `python examples/formula.py --run-dir results/formula-example` | `observed-comparison/output/report.html` で `x` と `x³` の観測上の一致、`x=1/2` で左−右が3/8になる理由を読む。`outputs/report.html` は有理式の元guardと比較式を同梱。 [formula.py](formula.py) |
| 二式の応答がどの条件で分かれるか | `core` · `python examples/support.py --output results/support-example` | `result/report.html` で固定断面、二式の差、観測支持と保存係数点での局所感度を読む。ALE/RHALEは `equation-analysis` で `--effects ale` / `--effects rhale` を指定。 [support.py](support.py) |
| 行・群のどちらを等重みにするか | `core` · `python examples/comparison_risk.py --fit-demo --run-dir results/risk-example` | `rows/output/report.html` と `equal_groups/output/report.html` で順位の反転、`fit-reading.json` でTrainの定数fitの違い（約0.099と5）を確認。 [comparison_risk.py](comparison_risk.py) |
| 不等間隔の観測で、単一周期のモデルと直線を比べたい | 固定 `core` と公開の外部package。 [格子の指定と実行手順](extensions/README.md#不等間隔の時刻から周期を探す) | 周期・単調の二つの合成観測で同じ格子を使用。`receiver/oscillation/result/report.html` と `receiver/trend/result/report.html` で比較、Final、移設した式を確認する。 |
| 絶対水準が異なる式が同じ変化量を説明できるか | `core` · `python examples/response.py --output results/response-example` | `result/report.html` と `new-response/predictions.csv`。同じ式で `before` と `after` を評価した差を読む。 [response.py](response.py) |
| 断面・格子・距離や二階偏微分の条件を確かめたい | `core` · `python examples/evaluation_figures.py --run-dir results/evaluation-observed` | `output/report.html`、`output/figures/requests/`。固定観測比較、基準域・外挿域の距離、候補間のばらつき。 [evaluation_figures.py](evaluation_figures.py) |
| 式から傾き・曲率・混合偏微分・大域感度を求めたい | `core` · `python examples/evaluation_formula_details.py --run-dir results/evaluation-formulas` または `python examples/sobol.py --run-dir results/evaluation-sobol` | 前者は `saturation-output/report.html` と `sensitivity-output/report.html`、後者は `output/report.html`。Sobolには独立一様入力の範囲とseedを指定。 [式の導関数](evaluation_formula_details.py) · [Sobol](sobol.py) |

### 既知の情報を探索に使う

| 問い | Profile ／ 実行 | 開く結果 |
| --- | --- | --- |
| 既知外枠に入る未知関数だけを調べる | `core` · `python examples/partial_equations.py --enumerate --output results/partial-example` | `outputs/report.html`。全体式での予測と未知slotの適用条件。 [partial_equations.py](partial_equations.py) |
| 単位の異なる複数の未知関数を扱う | `core` · `python examples/units.py --output results/units-example` | `outputs/report.html`。元の量、固定外枠と各slotの単位。 [units.py](units.py) |
| 組成条件に従う座標で式を探す | `core` · `python examples/geometry.py --output results/geometry-example` | `outputs/report.html`。元の入力、制約、作業座標、部分域ごとの結果。 [geometry.py](geometry.py) |
| 外部手法を持込みの対案と比較する | `core`。外部packageの導入から[拡張例の手順](extensions/README.md)に従う | `receiver/result/report.html`。探索した二次式と既知の一次式を同じStudyから取得し、点値、非連結域の無効行、二点差を受取側で照合。 |

### 観測からの推定と次の測定

| 問い | Profile ／ 実行 | 開く結果 |
| --- | --- | --- |
| 同じ実験群を使い、二式の同じ数量を比較する | `core` · `python examples/paired_quantity.py --run-dir results/paired-quantity` | `result/report.html`。元の二式、共有する再標本、基準fit、数量差の条件付き区間と左右順。保存した依頼を受取側で再実行。 [paired_quantity.py](paired_quantity.py) |
| 観測から選んだ構造の係数を別の試料で判断する | `equation-evidence` · `python examples/coefficient_inference.py --run-dir results/coefficient-inference` | `result/report.html`。元構造と独立観測でのfit、傾きの閉形式との照合、非減少性、誤差との整合、区間幅。 [coefficient_inference.py](coefficient_inference.py) |
| 全実験に共通する傾きと実験別の係数を推定する | `core` · `python examples/group_fit.py --run-dir results/group-fit` | `result/report.html`、`receive-001/predictions.csv`。元の応答条件、既知群に必要な列、別の実験ラベルの無効理由。 [group_fit.py](group_fit.py) |
| 尤度プロファイルの端点と局所的な探索範囲を読む | `equation-evidence` · `python examples/evaluation_profile.py --run-dir results/profile-example` | `output/report.html`。基準fit、同じ尺度の閾値・端点。 [evaluation_profile.py](evaluation_profile.py) |
| 入力・目的変数の測定誤差を考慮し、次に測る条件を比べる | `core` · `python examples/measurement_errors.py --run-dir results/measurement-example` | `example.json` から基準fit、局所交差、最大未評価幅、仮想測定の費用と情報へ。`--estimate-errors` は反復測定から誤差を推定。 [measurement_errors.py](measurement_errors.py) |
| 独立校正した予測区間の被覆を調べる | `core` · `python examples/prediction_intervals.py --output results/prediction-intervals` | `outputs/report.html` と `outputs/tables/interval_audit_points.csv`。40群の校正と別の40群の監査、行・群同時被覆の分母。 [prediction_intervals.py](prediction_intervals.py) |

構造の出現頻度を調べる[stability.py](stability.py)は、親入力と計画を作るコマンドと、ホストから子試行を起動するコマンドに分かれます。子は親Selectionを使います。 [二段階の実行手順](../docs/user_manual.md#93-構造の反復)

数値受理されなかった原返却に数学的意味が残る場合は、現行Studyの対象一覧から実際の `@native_output` IDを選びます。以下のパスとIDを置き換えて実行すると `output/report.html` に元条件と解析可能な範囲が出ます。`--math-options` 省略時は因数分解です。 [native_interpretation.py](native_interpretation.py)

```powershell
py -3.13 scripts/run_linux.py --profile core -- python examples/native_interpretation.py --study results/current/calculation/study --subject '<保存された対象ID>' --run-dir results/native-reading-example
```

## 保存結果から次の計算へ

[audit_reuse.py](audit_reuse.py) は、実行者が対象と監査基準を固定し、受取人が報告と実行式を使うところまでを一度に試せます。

```powershell
py -3.13 scripts/run_linux.py --profile core -- python examples/audit_reuse.py --run-dir results/audit-reuse-example
```

1. `results/audit-reuse-example/deferred-linear/receiver/result/report.html` を開きます。Finalラベルを後受領した直線の絶対RMSEと対照からの改善幅を読みます。`external-saturation/receiver/result/report.html` は外部観測を使った飽和式です。外部表は行順と実単位を変更しても元ID・適用域の対応を確認します。
2. 各ケースの `receiver/new-calculation/predictions.csv` で受取名 `chosen` の新入力予測を読みます。`deferred-linear` では出力をmmに換算し、2行がそれぞれ約2300、4700になります。`receiver/expected.json` は独立に求めた参照値です。
3. 同梱された二つの式で数学的な穴まで追うには[formula.py](formula.py)を使います。`new-input-original/` と `new-input-comparison/` に、同じ `x=1` の有効性の違いが残ります。比較式の上端 `2.00000000000000001` は `edge` 行で有効、その直上の `above` 行は域外です。`saturation-symbolic-output/` と `saturation-bound-output/` では、元の数量定義、未値係数と値指定後の点値を比較できます。

新CSVを用意するときは、packageの `README.txt` で必要列、実単位、別途必要な拡張を確認します。追加した実験単位、測定値と差分の扱い、回答IDを指定した証拠の読込はマニュアルに手順があります。 [新CSVの実行](../docs/user_manual.md#式を渡す新しいcsvで使う) · [保存済みの回答と元の行を読む](../docs/user_manual.md#63-再描画)

式から図を選んで渡す例です。`SUBJECT_ID` は `tables/subjects.csv` にある保存ID、`FIGURE_ID` は一つ目のコマンドが返す図IDに置き換えます。

```powershell
python -m ml_platform_symbolic evidence received-result --figures-for 'SUBJECT_ID'
python -m ml_platform_symbolic evidence received-result --figure 'FIGURE_ID' --output one-figure
```

比較図は一覧の `subject_ids` で両式を、`partition` で利用した区画を確認します。発行された同名CSVとTXTに、全行と式・条件が揃います。複数図は `--figure` を繰り返して同時に取り出せます。
