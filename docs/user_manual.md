# 関数同定基盤 ユーザーマニュアル

観測を説明する式を探すときも、既知の式を持ち込むときも、同じ観測・単位・制約で誤差、式の簡潔さ、応答を比較できます。係数や成立域を知りたいときは、対象の式と問いを指定して追加解析します。観測のない式は数学的に解析できます。

| 手元にあるもの | 最初にすること | 次に確認できること |
| --- | --- | --- |
| このリポジトリ | [初回実行](#2-導入と最小実行) | 三つの手法が同じ観測をどれだけ説明するか |
| 自分の観測CSV | [列・単位・分割を指定](#3-データと設定)し、[探索または持込み式の比較](#5-探索と比較を実行する) | 指定した条件の下での代表式、比較相手、誤差と費用 |
| 式と係数、成立条件 | [式のみの解析](#91-観測なしの数学的性質と数量) | 定義域、数量の値や記号関係、二式の同値性 |
| 受け取った結果 | [`report.html`を読む](#6-グラフと結果を読む) | 回答の根拠、未確定の理由、[新CSVで実行できる対象](#式を渡す新しいcsvで使う) |

## 1. 何をする基盤か

標準の固定holdoutは **Train** で探索と係数fit、**Selection** で適格な候補の比較と代表固定を行います。**Final** は用途と対象式を先に定めた明示監査で使います。式の構造を選んだ観測、係数を推定した観測、独立な評価に使える観測を区別するため、分割と既露出履歴を引き継ぎます。標準の探索seedは一つです。

![観測を使うときの処理順。入力を固定し、Trainで探索、Selectionで比較。用途判断とFinalは必要な場合に実行する。](figures/workflow.svg)

代表式がもっとも小さいSelection誤差を得たとして、その差は簡潔な対案に対してどの程度か、必要な単位や応答を満たすか、計算費用はいくらかを確認します。用途で許容できる誤差や改善幅が決まっている場合は、対象範囲とともに先に宣言します。物理的解釈、宣言した域全体の成立、将来観測の精度はそれぞれ別の問いです。 [評価目的と観測の出典](../data/README.md) · [実行済みの確認と限界](validation.md)

## 2. 導入と最小実行

WindowsでLinuxコンテナーを実行できるDockerと、ホストのPythonを用意します。PowerShellでリポジトリ直下に移動し、次を実行します。初回と本体のコード更新時は `--build` で固定profileを更新します。ビルドにはネットワークと空き領域が必要です。以降は同じprofileを再利用できます。`py -3.13` はホストのPython launcher、`--` より後ろの `python` はコンテナー内のPythonです。

```powershell
py -3.13 scripts/run_linux.py --profile core --build -- python examples/basic.py --output results/basic
```

1. `results/basic/outputs/report.html` を開きます。ノイズを加えた一次式の合成観測100行を、Train 80行・Selection 20行に固定した例です。内部Finalを持たない `exploratory` を指定しています。
2. **Method results** で手法を選び、各候補のSelection誤差、元入力での式の大きさ、候補を選んだときの残差を読みます。
3. **Equation comparison** でmeanとlinearなど二つの固定代表を選び、同じ20行で左右の式の残差と予測差を比べます。ここで確認できるのはこの観測での比較です。[保存結果の読み方](#6-グラフと結果を読む)

`results/basic/calculation/` に入力CSV、分割、探索、Study、比較を保存します。再実行には別の `--output` を使います。用途判断、監査、式の持出しまで試す次の例は[受取側での計算](../examples/README.md#保存結果から次の計算へ)にあります。

| 使うもの | 固定profile・前提 |
| --- | --- |
| 比較基準、持込み式、共通の比較・保存・表示 | `core` |
| PySR、ParFam、TorchSISSO、PhySO | `classic` |
| E2E Transformer | `e2e` と固定チェックポイント |
| Effectorによる効果の解析、尤度プロファイルなど | 実行例が指定する `equation-analysis` または `equation-evidence`。 [問い別の利用例](../examples/README.md#問いから選ぶ) |

```powershell
py -3.13 scripts/run_linux.py --profile classic --build -- python -m ml_platform_symbolic --version
py -3.13 scripts/run_linux.py --profile e2e --build --setup-network --output-root pretrained -- python scripts/setup_e2e_assets.py
```

classicを使う場合は一行目、E2Eの資産を取得する場合は利用条件を確認して二行目を実行します。E2EではProblemに `"model_assets":{"e2e":{"manifest_file":"pretrained/e2e/manifest.json"}}` を指定します。通常実行時はネットワークを無効にし、プロジェクトを読取専用でマウントします。完成したHTMLの閲覧はオフラインで行えます。 [オフライン配布と権利](#オフライン配布と権利)

## 3. データと設定

### 3.1 同梱の入力を確認する

```powershell
py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic validate examples/input/input_demo.json
py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic engines pysr
```

`validate` はCSV・分割・単位と、選んだ手法・seedについて利用可能な事前検査を実行します。`inputs_valid` と各試行の可否を読みます。`engines` は指定手法のオプションと能力を表示します。実際に探索した範囲や返却式の適格性は、その後の探索とStudyで確かめます。 [同梱のJSONと2枚のCSV](../examples/input/README.md)

### 3.2 自分のCSVで指定する

同梱の[問題設定](../examples/input/input_demo.json)を別名で用意し、観測、分割、要求と探索設定を変更します。`data.local_path` と `split.file` の相対パスは実行時の作業ディレクトリ基準です。

| 入力 | 指定する内容 |
| --- | --- |
| 観測表 | 一意な `sample_id`、順序付きの `data.feature_columns`、一つの `data.target_column`。群・層・サイトに使う列は別に用意します。必要な数値の欠損・非有限値、重複見出し、列数の不一致を点検します。 |
| 公開座標 | `data.units` にCSVの実単位を列ごとに記載。`"1"` は無次元、`null` は単位不明。`data.domain` の境界はこの単位で指定します。絶対温度と温度差などは `data.coordinate_roles` の `value` / `difference`、トルクとエネルギーなどは `data.quantity_kinds` で識別します。 |
| 固定分割 | `split.file` に `sample_id,partition` のCSV。観測IDを一度ずつ割り当てます。`evaluation.mode: holdout` は空でない `train`・`selection`・`final`、`exploratory` は `train`・`selection` を使います。 |
| 実験・個体のまとまり | `split.group_column` を指定すると同じ群を一つの区画に保ちます。群から分割を生成する場合、`valid_size` は全群に対するFinalの割合、`selection_size` は残った群に対するSelectionの割合です。`split.seed` は分割生成と準備時の検査点生成に使われます。 |
| 出典と再利用する属性 | `data.source_metadata` に観測出典JSONのパスを指定し、`table_sha256` をCSVに合わせます。固定分割への既露出を宣言する場合は `split_sha256` も指定します。比較に使う群・層は準備時のStudy planまたは `data.id_columns` に列挙します。 |

反復測定は `observation_model.replicate_site_column` で物理地点を宣言します。Gaussian EIVの反復共分散に指定したサイトも使えます。新サイトでの評価は既定の `site_scope: new_sites`、同じサイトでの測り直しは固定分割と `site_scope: existing_sites` を使います。独立群も宣言した場合は各サイトを一つの群に対応させ、群の分離を保ちます。

**独自単位を使う場合**　例えば `1 aqv = 2.5 mL` なら、次の定義をProblemに追加します。

```json
{
  "data": {
    "units": {"dispensed": "aqv", "collected": "mL"},
    "unit_definitions": [
      {"id": "lab:aliquot_volume", "symbols": ["aqv"], "reference": "L",
       "multiplier": "1/400", "source": "試料分注手順 第2版"}
    ]
  }
}
```

`id` は名前空間付きの識別子、`reference` は既存単位または単位式です。`multiplier` は十進数や分数で記述でき、原点のある尺度には `offset` を指定します。独立の基準は `reference` を省いて宣言できます。使用した定義と出典を凍結します。画素から長さへの換算など、測定条件に依存する関係は、式や校正の条件も明示してください。

厳密に換算できる境界は `13 arcmin = 780 arcsec` や `32 °F = 0 °C` のように照合します。図で点が重なる場合は `tables/original_observations_train.csv`、`original_observations_selection.csv`、監査した `original_observations_final.csv` または `original_observations_external.csv` で原表の十進値・実単位・行IDを確認できます。数量の `input_units` は公開の入力単位、`Δ(単位)` はその尺度の差分を表します。 [座標と単位の仕様](developer_spec.md#31-座標単位複雑度)

### 3.3 条件の範囲を読む

| 条件 | 何を表すか |
| --- | --- |
| Trainの各入力軸の範囲 | 学習した観測の記述。複数入力が同時に観測で支持されるかは、入力の組合せや群を見て判断する |
| 宣言域・入力幾何 | モデルを評価する入力の条件。軸別境界に加え、入力間の関係があればその条件が作用する |
| 式のguard・係数条件 | 分母の非零や元の係数可行集合など、式と係数状態に由来する条件 |
| 応答条件の点・差分方向 | 要求した値・傾き等を評価する有限の点や差分。適用段階と座標を確認する |
| Selection・Final・外部表 | 観測で比較・監査した範囲。観測の由来、区画、Finalの露出を確認する |

組成や拘束系で入力が同時に動く場合は、実行できる方向と元座標を指定します。厳密な等式による次元削減は、許容幅がゼロで、単位換算後の元値を厳密に復元できる写像に適用します。帯域を宣言した場合はその幅が残ります。式に書いた `0.35` と `7/20` は同じ実数を表し、数値Predictionは凍結した式を有限精度で実行します。 [入力幾何の例](../examples/geometry.py)

## 4. 手法・条件・予算を選ぶ

### 4.1 手法を選ぶ問い

| 試したいこと | 手法 | 返却範囲を読む手掛かり |
| --- | --- | --- |
| 式木を組み替えながら探索する | PySR | Hall of Fameに残った式 |
| 候補となる多項式・有理式などの族を比較する | ParFam | 予定、fit開始、完了、最終比較に使った族 |
| 複数の特徴から少数の記述子を選ぶ | TorchSISSO | 展開した特徴から選んだ疎モデル |
| 事前学習済みモデルの構造提案を使う | E2E | 返却プログラムと係数の状態 |
| 物理次元を生成過程に使う | PhySO | 次元の条件と複雑度別の返却式 |

`mean` と `linear` は簡潔な比較対象です。必要な探索空間、固定定数、単位や制約を実際に適用できる段階で手法を選びます。各手法の役割と、一つの問題で得た誤差や費用は別々に読みます。 [各手法の原理・対応条件・固定版](developer_spec.md#4-5手法の原理と接続)

単一周期を想定できる不等間隔の時刻観測には、外部手法 `lomb_scargle` も試せます。作業時刻を秒、探索格子を `frequencies_hz` で指定します。格子上で浮動平均付きの一調和式を探索し、線形基準などと同じSelection観測で比べます。周期のある観測と単調な観測の両方で、候補、値、費用、保存式を確かめられます。 [調和回帰の拡張例](../examples/extensions/README.md#不等間隔の時刻から周期を探す)

### 4.2 設定と予算を固定する

`search.engines` で手法、`search.seeds` でseed、`search.engine_options` で各手法の探索範囲と予算を指定します。実行環境を指定する場合は `search.runtimes` も対応させます。`search.max_wall_seconds` は手法・seedごとの上限です。既定の `candidate_pool_policy: all` は可搬形式へ出せた全候補を比較に渡します。比較数を制限する場合は `pareto_diverse` と `max_export_candidates` を指定します。全受理候補と比較対象集合は保存物でそれぞれ確認できます。

`fit_risk: rows` はTrainの行を等重み、`equal_groups` は `split.group_column` の各Train群に同じ総重みを与えます。明示 `least_squares` と `mean`・`linear`・`dictionary`・`known_form`・PySRが対応します。`comparison_risk` はSelection・監査で採点する母集団を指定します。両方を明示すれば、たとえば「群を等重みにしてfitし、行あたりの誤差で比較する」と読めます。 [行重み・群重みの例](../examples/comparison_risk.py)

ParFamで少数の非線形交互作用を含む族を試すには `family_search: up_to` と `sparse_polynomial` を指定します。切片と許可入力の一次項に、指定次数以下の非線形単項式を加えます。`max_nonlinear_terms` は一つの族の追加項数、`max_families` は追加族数の上限です。元座標に展開した式には共通の `requirements.max_nodes` が作用します。 [疎な多項式族の設定例](../benchmarks/README.md#疎な多項式族の比較)

### 4.3 単位・既知式・応答条件

| 設定 | 指定する意味 |
| --- | --- |
| `requirements.allowed_operators` / `allowed_variables` | 許す演算と元の入力列。手法と座標変換の組合せに応じて事前検査を受ける |
| `requirements.max_nodes` | 元入力座標に展開した式のASTノード上限。手法固有のtoken数や作業式の節点数は別に読む |
| `requirements.require_units` / `unit_search` | 前者は共通評価で単位適格を要求し、後者は探索段階にも単位を使う必須要求 |
| `requirements.fixed_constants` / `equation_template` | 固定値と単位、既知外枠、未知関数、固定・自由・共有係数 |
| `requirements.required_responses` | 明示した点での値の範囲、指定方向・尺度で計算する有限差分など |

単位の判定には次元・尺度と値／差分の意味を使います。係数の宣言単位、式から一意に導いた単位、未確定を報告で確認します。

**形の一部が既知なら**　`equation_template` に作業座標 `x0,x1,...` で既知外枠と未知関数のslotを記述します。同名slotの呼出しは同じ関数と係数を共有し、全体の予測を元の観測で評価します。係数だけが未知なら空のslotsと `known_form` を使います。PySRは外枠・各slotの `guards` に対応します。slot内では `{var: 仮引数名}` と `{output: true}` が使え、`{expression: {output: true}, relation: open, lower: 0}` は各呼出しの正の出力を要求します。Train・探索の有限応答点で適用し、保存式にも同じ条件を残します。 [既知外枠の例](../examples/partial_equations.py)

例えばTorchSISSOで `y = 2 + 2*f(x0) − 0.5*f(x1) − 1.5*f(x2)` を扱うときは、`torchsisso` の `dimensional: true`、固定の加算項・倍率、同名slot `f` の入出力単位と許可演算を宣言します。倍率の和がゼロなので、全体の観測から `f` の定数項は特定できず、保存式の0はその代表値です。 [設定と全体式の照合](../tests/test_torchsisso_template.py)

**応答を探索中に要求する場合**　公開列 `x` の指定点、目的変数の公開単位での上下限、適用段階を宣言します。設定の該当部分は次のとおりです。

```yaml
requirements:
  required_responses:
    enforcement: hard
    points: [{x: 0}]
    bounds: [0.99, 1.01]
search:
  response_mode: search
```

- `search` / `hard` は新規応答要求の既定です。点値では実数上の式と保存式の有限精度での計算がともに範囲を満たすかを確認し、閾値で判定できない場合には不明を残します。差分は点・方向・刻み・許容値を指定し、差分に使う各点を宣言域に含めます。
- `soft` は有限な違反を罰則として扱います。Selectionでは違反を記録し、元の宣言域と有限実行も確認します。候補の除外を求めるときは追加のStudy評価条件を指定します。`filter` は生成後の事後確認です。 [応答制約の適用段階](developer_spec.md#33-応答制約)
- PySRの `requirements.search_target_domain: true` はtarget境界をTrainと宣言入力域から生成した有限点で探索に適用します。追加の応答点・差分点も確認します。`data.domain` の宣言だけでも観測受理、共通評価、再利用にはtarget境界が作用します。
- 明示式をStudyへ入れた時点で宣言したhard探索応答は、元の式族の前提として受取後の再fitにも作用します。受取側で加えた条件と適用域にはそれぞれの由来が残ります。 [共同fitの例](../examples/group_fit.py)

## 5. 探索と比較を実行する

**自分のProblemから探索する**　`--config` に完全な設定、`--run-dir` に新しい計算先を指定します。`--compare` はSelection比較まで実行して `outputs/report.html` を発行します。探索までなら省略できます。

```powershell
py -3.13 scripts/run_linux.py --config examples/input/input_demo.json --run-dir results/input-demo/calculation --compare
```

上の寸法付き教材でまず確認するのは、候補の式と必須の単位判定です。代表は同じ探索実行・適用条件内で適格かつ有限なSelectionの主指標（既定RMSE）が最小の候補に固定し、同点はID順で決めます。適格な候補がなければ、候補と理由を残します。手法の一部が失敗したときの継続方針には `search.allow_partial_engines` を使います。 [入力教材](../examples/input/README.md)

**持込み式を同じ観測で比べる**　次は`basic.py`の準備結果に、探索したlinearと固定した式 `0.5 + 2*x` を加えるSDK例です。リポジトリ直下を作業ディレクトリとする、同じ本体を導入済みのPythonで実行します。

```python
from pathlib import Path
from ml_platform_symbolic import compare_equations, create_study, export_outputs

calculation = Path("results/basic/calculation")
study = create_study({
    "prepared_run": str(calculation / "prepare/run.json"),
    "sources": [
        {"discovery": str(calculation / "discover/linear/17/engine_summary.json")},
        {"manual": {"id": "reference_line", "expression": "0.5 + 2*x"}},
    ],
}, run_dir="results/line-study")
comparison = compare_equations(study, by_method=True, run_dir="results/line-comparison")
export_outputs(comparison, output_dir="results/line-report")
```

`manual` の定数は指定した値で比較します。係数を観測で推定する場合は明示fitにより別の状態を保存します。`compare_equations(..., pairs=[(left, right)])` またはCLIの反復 `--pair LEFT RIGHT` が順序付きの左式−右式を保存します。`pair_ids` / `--pair-id` は指定した式集合の全ペアです。 [二式の持込み例](../examples/support.py)

**評価条件を指定する**　通常launcherでは `--compare --study-plan plan.json` で観測ペア、領域、断面、用途の許容値を宣言します。断面は動かす列と値、残りの列の固定値 `at` を公開単位で指定し、一入力なら `at` を省けます。実観測同士の差と仮想断面の応答は、使った点と条件で区別できます。代表式に追加の解釈を行うには `--interpretation` を指定します。 [応答の例](../examples/response.py)

**複数の実行を比較する**　各 `sources` に `discovery` と対応する `prepared_run` を指定します。取込元と比較先は観測・固定分割・Train・座標・単位・固定定数が一致する必要があります。探索予算や事前条件が異なる場合、その違いと費用を試行ごとに読めます。相対比較の `reference` が複数に該当するときは `attempt_id`、必要に応じて `condition_sha256` を保存表から指定します。

タスクは起動前に予定試行を確定します。試行は発行済みの `engine_summary.json` と同じ試行のjob、候補、参照されたファイルをまとめて保持します。同じ手法・seedでも、別タスクの結果は上の明示取込の手順で比較します。途中終了では発行できた原返却・費用・停止理由を読めます。同じ準備から別の探索を行うなら `--prepared` と新しい `--run-dir` を指定します。手法・seedごとに実行環境と資産を確認します。外部手法を使う環境には拡張を導入し、`--runtime-extensions` でモジュールと版を明示します。 [外部手法を比較する例](../examples/extensions/README.md)

タスクで使う `--study-plan` は準備時に固定します。探索後に追加の問いを立てる場合は、発行済みの試行を明示して新しいStudyを作成できます。旧版の準備を現行のタスクで使うときは、元の観測・分割・設定から新しく準備します。

### 評価指標と交差検証を選ぶ

同じ候補を外れ値の影響が異なる尺度で比較するには、Study計画に `"scoring":{"primary":"mae","report":["mae","rmse","r2"]}` を指定します。代表と誤差対複雑度の図は主指標（RMSE、MAE、または `abs_error_p95`）を使います。既存の探索fitnessと係数fitの目的はProblem側で扱います。R²は一定の目的変数では未定義です。用途の絶対基準は例えば `"engineering_tolerance":{"metric":"mae","value":3,"unit":"K"}`、対照改善は `prediction_comparison` に `reference`、`region`、`"metric":"rmse"`、`"minimum_improvement":{"value":0.1,"unit":"K"}` を宣言します。絶対基準と対照改善では、それぞれ指標を明示します。NOAAは両方にRMSEを指定しています。以前の形式の結果を評価する場合は元のProblem・観測・分割から現行の計画で実行します。

絶対誤差の裾を調べるには `"scoring":{"primary":"abs_error_p95","report":["abs_error_p95","mae","r2"]}` を指定します。95%点は累積重みが95%に達する最小の絶対誤差で、表示単位は目的変数の差の単位です。用途基準にも同じ指標を指定できます。群等重みでは各群の総重みを同じにし、群内の各行に均等配分します。全行有効性を確認した上で採点します。

選んだ報告指標は、HTMLとCSVのSelection成績表・観測監査表、およびベンチマークの独立参照表に同じ順で出ます。用途基準の実測値は、報告指標に含めていない尺度でも `criterion_metric`・`observed_score`・`maximum_error` で確認できます。残差詳細表には分布を読むための分位も出ます。

船型を丸ごと取り置き、一次式と二次式から選ぶ**手順**を評価する例です。指定した構造の係数fitは各子のTrainで行います。内側2分割の群等重みMAEで構造を選んで外側学習群でfitし直し、外側3分割で、事前指定した一次式の対照fitも含め計18回fitします。実行先はリポジトリ直下です。 [Yachtの評価計画](../examples/yacht-validation.json)

```powershell
py -3.13 scripts/run_linux.py --profile core --build -- python -m ml_platform_symbolic prepare benchmarks/yacht/baselines.yaml --study-plan examples/yacht-validation.json --run-dir results/yacht-cv-input
py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic validation-prepare results/yacht-cv-input --run-dir results/yacht-cv
Get-Content results/yacht-cv/validation.json -Raw | ConvertFrom-Json | Select-Object planned_trials, planned_outer_predictions
py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic cross-validate results/yacht-cv-input --run-dir results/yacht-cv
```

最後に表示される `collection-…/result` が今回の集計です。例えば次の操作で最新集計のHTMLと静的図を発行できます。 `tables/validation_runs.csv` は外側fold単位、`tables/validation_summaries.csv` は反復ごとの全取り置き予測を同じ重みで採点した値です。実行途中の結果は `validation-compare EXPERIMENT --run-dir NEW_RESULT` で収集でき、予定したfoldが揃うまで総合値は未確定です。同じ準備と実験ディレクトリで再実行すると、完了したfoldの記録を照合します。

```powershell
$collection = Get-ChildItem results/yacht-cv -Directory -Filter 'collection-*' | Sort-Object LastWriteTime -Descending | Select-Object -First 1
py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic outputs "results/yacht-cv/$($collection.Name)/result" --output results/yacht-cv-readout
```

CLIの `cross-validate` は集計先 `output` と実行件数 `execution` をJSONで返します。技術的に未完了のfoldがあれば終了コード1になり、集計の `runs` で理由を確認できます。同じ入力と実験先で再実行してください。完走した手法に適格な代表がない場合は、その手法に未採点理由が付きます。同じfoldで代表が得られた手法は、予定した群・観測で採点されます。

数値時刻には整数、十進小数、指数表記を使用できます。各列の値を同一の時間単位で記入してください。ISO日時はUTCへ揃えます。等しい時刻の反復をまとめ、`gap` と窓幅は異なる時刻の個数で数えます。例えば1 ns差の十進秒を持つ測定では、CSVに元の桁を保存してください。

nested CVで内側の全設定が選択不能の場合、`tuned` の成績にはその理由が残ります。事前指定した `reference` は外側でその設定を実行し、採点できれば単独の対照値を返します。両方の成績が揃った反復で改善幅を読み取れます。

| 知りたいこと | Studyの `validation` で指定する条件 |
| --- | --- |
| 独立な行への予測 | `method: kfold` と `n_splits`。独立群の宣言と矛盾する割当は準備時に拒否します。 |
| 未知の群への予測 | `method: group_kfold` と `group_column`。採点の重みは独立に `comparison_risk.aggregation` で選びます。行・群K-foldでは `repeats` と分割用 `seed` を指定できます。 |
| 最近の一定期間で学習した式を次の期間で評価 | `method: rolling` に `time_column`、`train_size`、`test_size`、任意の `gap` を指定します。各幅は異なる時刻の個数です。評価幅ずつ進み、最初の学習・gapと末尾の端数は未評価IDに残ります。外側fold数はデータから決まり、内側は各窓内のforward分割です。 |
| 後の時刻への適用 | `method: forward` と `time_column`。数値またはISO時刻を使い、同時刻をまとめます。`gap` は評価窓の直前に学習から除く異なる時刻の数です。最初の学習期間の行IDは未評価として残ります。 |
| 事前に決めた構造の学習 | `target: fixed_structure_fit` と `structures` で自由係数のある明示式を指定します。構造ごとの成績が必要なら `tuning` は省略します。 |
| 探索・代表選択手順 | `target: discovery`。Problemの各手法・探索seedを使い、外側学習側から内部Selectionを一つ確保して代表を固定します。`inner_splits` はこの割当の区画数です。複数の実行profileを使う場合は、親を準備した後に `py -3.13 scripts/run_linux.py --prepared results/PARENT --cross-validate --build --run-dir results/EXPERIMENT` で起動します。 |
| 複数設定から選ぶ手順 | `tuning.n_splits` が選択用の内側CVの分割数です。探索では `tuning.candidates` に `id`、Problemに宣言済みの `engine`・`seed`、必要に応じてその手法の `engine_options` を持つ候補を2個以上指定します。各候補の取り置き予測から選んだ設定、内側成績、外側で固定した式を保存します。 |

foldの式を利用するときは集計の `result.json` の `subjects` から、そのfoldの予測ファイル、予測CSV、`observation_sets` に対応する共通観測CSVを選びます。各表の `sample_id` で同じ元行に対応します。CVの総合値が表す対象は学習・選択手順です。事前に対照を指定するには、通常の評価では `reference` に `手法/seed` または `構造ID@manual`、nestedでは候補設定IDを指定します。 `validation_contrasts.csv` は同じ取り置き行・重みにおける対照誤差−対象誤差を保存します。取り置いた側の成績を見て利用する手順を選び直した場合、選び終えた手順の性能を確認するには別の未使用観測が要ります。配布用の一式が必要なら、評価後に使うと決めた手順で親ProblemのTrainとSelectionから固定します。

## 6. グラフと結果を読む

### 6.1 最初に開く場所

発行先の `report.html` を開き、「問いと答え」で対象・答え・未回答理由を選びます。「対象の式・数量」で係数状態と比較相手、「条件と単位」で実際の観測・単位・適用段階を照合します。「保存と次の利用」には実行できる操作と実ファイル、必要な入力が表示されます。

「条件と単位」には、指定した探索段階で制約が作用した根拠と、保存式を検査点で評価した結果が個別に出ます。探索での適用が必須なら、その根拠が未確認の式は比較代表から外れます。数値実行できる式の診断と、元の探索記録は引き続き読めます。 [応答制約と保存する根拠](developer_spec.md#33-応答制約)

| 保存物 | 読む内容 |
| --- | --- |
| `report.html` / `README.txt` | 問い、実行・回答状態、対象と説明、必要な資料への入口 |
| `equations.txt` / `tables/equations.csv` | 丸め表示に対応する全精度式、係数情報、元guardと条件 |
| `tables/` / `metadata/tables.json` | 指標、条件、無効理由、観測ID、図の元値と表の対応 |
| `figures/` / `metadata/output_index.json` | 発行した静的画像と対応する図ID・元行・条件・保存ファイル |

### 6.2 個別手法と式の比較

| 調べること | HTMLでの操作 | 注目する根拠 |
| --- | --- | --- |
| 同じ探索で簡単な式に替えたとき、誤差はどれだけ増えるか | **Method results** で探索実行と条件を選び、誤差対複雑度の点を選択 | 横軸は元入力ASTの節点数、縦軸はSelection誤差。同一群のPareto、固定代表、選択候補の観測対予測と残差。重なる点の候補、座標を置けない候補と不適格理由は台帳で確認 |
| 二式はどの観測で違うか | **Equation comparison** で区画と順序付きの二式を選択 | 左右の式・係数、同一尺度の観測対予測と残差、同じ行の左式−右式。各式の有限行数、共同有効数、差が計算できた行数と無効理由 |
| 用途上の差があるか | 「固定式の観測監査」で領域、対照と閾値を選択 | 絶対RMSEと対照に対する改善幅。`tables/audit_prediction_comparison.csv` に両式・誤差・閾値、`tables/audit_prediction_comparison_cohort.csv` に対象行。母集団の重み、Final露出、対照がない場合の未評価理由も確認 |
| 手法をまたぐ候補群の関係 | 比較の作成時に `compare --cross-method-pareto` を明示し、**Cross-method candidate Pareto** を開く | 同じ比較・制約条件の全保存候補と各手法の予算。`figures/comparison/candidates/` に静的図を発行 |

すべての図で同じ `f_i` が同じ保存式を指し、`f_i−f_j` は左の式から右を引く向きです。長い式の `s_i` は図に隣接する式欄で展開します。除いた項は符号と元式上の位置を確認できます。図の条件TXTから対応する式IDと元行CSVに進めます。表示を丸めた値の照合には `equations.txt` と `tables/equations.csv` の保存精度を使います。 [実観測を使う監査の例](../benchmarks/noaa/README.md)

### 6.3 再描画

`outputs` は保存済みの比較・解析から新しいディレクトリへ閲覧用の出力を作ります。比較完了後に発行だけが中断した場合にも使えます。

```powershell
py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic outputs results/input-demo/calculation/comparison --output results/input-demo-redraw
```

`--show` は保存した式IDを指定して初期表示と静的図の対象を選びます。図は手法内の `figures/methods/`、固定比較の `figures/comparison/`、個別式の `figures/equations/`、追加要求の `figures/requests/` に分かれます。`--no-figures` は独立PNG/SVGを省き、併せて `--no-html` ならNodeなしで表とTXTを発行できます。

| 含めるもの | 指定 |
| --- | --- |
| 追加の解析結果 | 同じStudyの結果を `compare --evaluation` で比較に添付。固定済みの比較へ補うときは `outputs --supplement` にその追加比較を指定 |
| 完了した観測監査 | 元の比較と `--audit` に監査ディレクトリを指定。`choose` に基づく監査には元の `--decision` も指定 |
| 受取済みpackage | package自体を入力にし、判断・校正はそこから読む。`outputs` で閲覧用に発行し、実行物を再び渡すときは `export` を使用 |

**一つの回答をデータとして読む**　`evidence` の一覧から実際の回答IDを選びます。次のCLIは本体を導入したPythonで、`received-result` の位置を指定して実行します。

```powershell
python -m ml_platform_symbolic evidence received-result
python -m ml_platform_symbolic evidence received-result --answer 'ANSWER_ID'
python -m ml_platform_symbolic evidence received-result --figures-for 'SUBJECT_ID'
python -m ml_platform_symbolic evidence received-result --figure 'FIGURE_ID' --output one-figure
python -m ml_platform_symbolic evidence received-result --all-figures --output all-figures
python -m ml_platform_symbolic evidence received-result --verify-all
```

全図のIDは引数なしの `evidence received-result` の `catalog.figures` にあります。対象式から探すには `catalog.subjects` または `tables/subjects.csv` の保存IDを `--figures-for` に指定します。返った `figures` の種類・区画・対象IDを読み、目的に合う `id` を `--figure` に渡します。比較図には相手の式IDも入り、該当図のない保存対象には空の一覧を返します。SDKでは `list_subject_figures(output, subject_id)` が同じ内容を返します。指定した図のCSVは描画できなかった行も含み、TXTには式・係数状態・条件・出典とCSVの指紋があります。この2ファイルを一緒に渡せます。通常の発行フォルダーでは観測対予測・残差・入力別残差が観測表と候補表を共用します。`metadata/diagnostic_figures.txt` の各行が一図のJSONで、`diagnostic_source` の `start`（0始まり）から `count` 行が候補表の対象範囲です。観測表とは `point_index` で対応します。判定には `prediction_valid` または `residual_valid` と、描画用の `plotted`・理由を使い分けます。

複数図を渡すときは同じコマンドに `--figure` を繰り返すか、全図なら `--all-figures` を使います。新しい出力先を指定すると、選んだ各図に独立したCSV/TXTが揃います。一括抽出は索引を一度読み、図単位で点を取り出します。`--output` を省いた指定読取は、指定した全項目を一つのJSONとして返します。一図に必要な根拠の照合と、発行フォルダー全体の破損を調べる `--verify-all` は個別に実行できます。旧形式の発行物を現行SDKで使う場合は、保存した比較・解析と元の指定から `outputs` または `export` で新しい宛先に発行します。

`outputs` と `export` の中断後は、同じ入力・表示・同梱指定・出力先で元のコマンドを再実行します。隣の `.出力名.publication` に残った完了ファイルを指紋で照合します。入力や実装が変わった場合は新しい宛先を選びます。読み手に渡すのは発行が完了した出力フォルダーです。


`--answer` は対象、比較相手、条件、根拠行、対応図を返し、`row_indices` は表全体での元行番号を表します。`--table` と `--figure` は指定した表または図の全行、`--subject` と `--attachment` は対象式と追加解析を選びます。SDKは `read_report_evidence(output, answers=[answer_id])` や `read_report_evidence(output, subjects=ids, tables=["pair_metrics"])` を使います。`--verify-all` / `verify_report` は発行物全体の照合、`load_result` はpackageの実行対象と報告の対応まで読む操作です。

**中断・移設した計算から再開する**　元launcherの終了後、準備・探索・Studyを照合して未完了の比較・発行へ進めます。元の指定に応じて `--interpretation`、発行先を変える場合は `--output` を追加します。

```powershell
py -3.13 scripts/run_linux.py --profile core -- python scripts/container_stage.py resume --run-dir results/my-run
```

移設は準備、探索、Study、追加解析、比較、判断の相対位置を保ちます。個別のStudyは `study.json`、`evidence.zip`、`request.json`、`resolved.json` を含むディレクトリごと扱います。保存式の数量を読むときは `ids` で必要な対象を指定できます。元資料も含む全件照合には準備と参照元を用意し、`ml_platform_symbolic.equation_evaluation.load_study` を使います。外部出力ルートから探索を再開する場合は同じ `--output-root` を指定します。 [再発行と監査の手順](../benchmarks/README.md#保存した実行を読む)

### 6.4 解釈の根拠を選ぶ

固定した式について追加で求めた量だけが対象です。断面や経路の応答は方向、固定値、単位、範囲と一緒に読みます。Trainを参照するALEの効果や、保存係数点でのJacobianの局所rankにも、それぞれの観測・仮定が付きます。差分の計算が安定しない点は空欄になることがあります。 [固定断面と観測参照](../examples/support.py)

| 問い | 指定と読み方 |
| --- | --- |
| 一入力を変えたときの傾き・曲率 | `interpretation` の `ids`・`paths` に `analytic_orders: [1, 2]`。`derivative_step` は指定方向の数値差分です。局所指数は公開座標の原点からの入出力差が正の点、`horizontal_scale: "log"` は正の掃引入力を使います。灰色はTrain各軸範囲、`candidate_band: true` は全対象が有効な点での最小・最大です。 |
| 格子上の偏微分と二式の隔たり | `surfaces[].derivatives: [["P"], ["P","T"]]` は一階・混合偏微分。`distance.domains` に経路・格子を指定し、候補に共通の有効点と距離の単位・尺度を確認します。`sensitivity_fingerprint` は無次元化した偏微分のRMS、`disagreement` は指定候補の重み付き予測標準偏差です。格子と四点差は原値、単位、無効理由を元表で照合できます。 [断面・格子・距離の例](../examples/evaluation_figures.py) |
| 構造が一致するか、同じ観測で予測が近いか | `structure_patterns` は公開座標ASTへの照合で、1は一致、0は不一致、空欄は未判定。Selection予測間の距離は元のRMSと単位を表に残し、共通の工学許容幅を指定した場合は無次元距離も表示します。反復計画では一致した固定代表と、予定・失敗・未判定の試行数を確認します。 |
| 尤度や大域感度 | 尤度図は $-2\Delta\log L$ と同じ尺度の閾値・端点を比較。Sobolでは `interpretation.sobol`（式のみなら `options.sobol`）で、全入力の独立一様分布の範囲・公開単位・標本数・seedを指定します。 [尤度走査](../examples/evaluation_profile.py) · [Sobol感度](../examples/sobol.py) |

## 7. 採用・解釈・保存

### 用途と観測監査

先に用途、適用域、許容誤差または対照からの改善幅、判断の根拠を定めます。固定代表の観測誤差を調べる場合は `audit STUDY --comparison COMPARISON --run-dir AUDIT` を使います。採用を検討する場合は `choose --id` で対象を選び、`--audit-id` で監査の範囲を固定して `audit STUDY --decision DECISION --run-dir AUDIT` を実行できます。採用を保留しながら式を残すには `--retain` を使います。`audit` と `finalize` は固定した式と係数で採点します。監査後は `outputs COMPARISON --audit AUDIT --output OUTPUT` で表とHTMLを発行できます。校正を必要とする予測用途は[予測区間](#94-将来観測の予測区間)を参照してください。

| どの観測で評価するか | 入力と履歴 |
| --- | --- |
| 準備表にあるFinal | 固定分割では元targetを文字列として凍結し、明示した固定式監査で数値化・域判定します。既露出・履歴不明・初回の別を監査で読みます。 |
| 後から届くFinalラベル | 固定分割で `split.final_labels: deferred`。準備時はFinalのtargetセルを空欄にし、ID、入力、必要な群・層を与えます。固定後に `audit --final-labels` または予測用途の `finalize --final-labels` に、全Finalの `sample_id` とtarget列の2列を持つCSVを渡します。行順は任意、targetは準備CSVと同じ単位です。 |
| 準備に含めなかった観測 | `audit --external external.json`。`table` はこのJSONからの相対パス、`units` は入力とtargetの実単位、`source` は出典です。`history: declared_unseen` の初回判定には、共有台帳への記録と、照合した履歴で重複が見つからないことが必要です。 |

同じ観測を抽出・分割・再発行するときは `data.observation_identity.namespace` と元の `sample_id` を引き継ぎます。列名が変わっても `target`・`group`・`site` の識別名を共有し、外部監査・校正・被覆監査でも同じ意味を宣言します。行順や単位を変えた表は、使用値の換算、行・独立群・物理地点・目的変数の履歴で照合します。例えば比較域の上端 `1.4 m` は同じ地点の `140 cm` を含みます。既知サイトへの適合、誤差基準の達成、独立した新観測の支持にはそれぞれの判定があります。 [後受領・外部表・単位変更を使う例](../examples/audit_reuse.py)

**判断に使う事前条件**　Study planの `required_answers` に要求を定義し、対応する `interpretation` を実行して比較に添付します。例えば `{"kind":"rational_interval","request":{"column":"x","unit":"m","interval":[0.5,2],"at":{}}}` は指定閉区間の定義域、`{"kind":"path_execution","request":{"id":"sweep","at":{"x":0},"direction":{"x":1},"steps":[1,2],"path_unit":"m"}}` は経路上の有限点の実行可否です。判断に使った回答ID・状態は `use_required_answers.csv` で確認できます。

係数を判断する用途では `required_answers[].subject` の既定は `fit` で、`interval` / `profile` の名前付きfitに対応します。元の係数点なら `source`、閉区間上の定義域・単調性を宣言した係数族へ要求するなら `family` を指定します。

対照との指定指標の改善幅を判定する場合は `compare --by-method` で対照と検討式を固定します。`choose --audit-id` で絞る場合は両方を含めます。開封前に比較域の共同予測、絶対基準では有効行の有無を確認し、実行不能な要求を理由付きで保存します。指定用途のすべてが実行不能なら目的値は未開封です。`residual` 状態の陰関係は、`--audit-id` で指定して観測targetと元残差を元尺度で比較できます。点予測の精度を問うには、明示された予測枝と対応する評価が必要です。 [監査コマンド](../benchmarks/README.md#固定代表の明示監査)

### 式を渡す、新しいCSVで使う

送り手は `export_result(source, subjects={受取名: 保存ID}, run_dir=...)` で渡す式を明示します。採用式、比較相手、未採用式を個別に指定できます。用途判断は報告の決定欄、受取可能な操作は「保存と次の利用」で確認します。読解資料だけなら `export_outputs` を使います。

| 同梱された対象 | 受取側でできる操作 |
| --- | --- |
| 凍結した点予測 `Prediction` | 新CSVの入力だけからtargetを計算。SDKの `load_prediction` / `Prediction.evaluate_rows`、または `predict_csv` / `predict` を使用 |
| 陰関係 | 元の入力と観測targetで残差を計算。`load_relation` または `predict --residual`。点予測は元の保存状態が明示したXのみの枝に限る |
| 式宣言・原返却 | 保存した数学的意味、guard、固定／自由係数を読む。数学解析・値を結び付ける操作が使用できる対象は案内に表示 |
| 校正済み観測区間 | 同梱した校正と固定予測で新観測の区間を計算。区間だけを同梱したpackageも `predict --interval` で使用可能 |

受取済みpackageはディレクトリごと渡し、`report.html` または `README.txt` で受取名、操作、入力列、実単位、必要な拡張を確かめます。本体を導入した環境では次のように点予測を実行します。`model_a` は実際の受取名へ、`input-units.json` は列名と新CSVの実単位の対応へ置き換えます。

手法が全メンバーと重みを備えた元の構造アンサンブルを発行したときは、その個別ファイルを `load_ensemble(path)` で読めます。`predict_members` は各構成式の値、`structural_quantiles` はその重み付き分位点です。将来観測の被覆を問う場合は別途校正した観測区間を使います。

```powershell
python -m ml_platform_symbolic predict handoff --subject model_a --data new-input.csv --units input-units.json --run-dir predictions
```

単体のPredictionファイルならファイルを入力にし、`--subject` を省きます。追加の文字列IDは `--id-column`、新しい単位定義は `--unit-definitions new-units.json` に `data.unit_definitions` と同じ形式の配列を指定します。`sample_id` があれば自動で保持します。`--pairs` で明示した二行の点予測差は**第2点−第1点**です。

計算先には `README.txt`、`inputs.csv`、`predictions.csv`、`prediction_info.json` が揃います。使用列、原値、単位、行対応、式・係数状態、校正参照を値とともに読めます。`valid` はその入力行で凍結した式を有限実行できたことを表します。数値に読めないセル・域外の行は元入力と理由が残り、必須列の欠落・重複見出し・行幅不一致は表の受理時に止まります。新入力への精度を評価する場合は、その観測による比較が必要です。 [受取側で同じ計算をする例](../examples/README.md#保存結果から次の計算へ)

**受け取った式で別の解析を行う**　一つの式で数量や数学解析を行うなら、`formula` の計画に `"source":{"package":"handoff","subject":"model_a"}` と `options` を指定します。同名の数量も元の定義・単位・式状態に結びます。推定をやり直す場合は発行時に元入力式をすべて同梱し、受取側で `load_result(...)["sources"]` と自分のProblemからStudyを作ります。`request_templates` の該当項目を `evaluate_equations` に渡します。不足対象・理由は `unavailable_requests` で確認できます。

探索から得たPredictionを別のStudyの `sources` に `bundle` で渡すと、受取側の観測で固定式の予測と誤差を計算できます。探索段階で応答や定義域を考慮する要求がある場合は、元のTrainと今回のTrainが一致すること、その条件を指定した段階で実際に評価した根拠があることを照合します。Trainや条件が変わった場合、または探索時の根拠が欠けている場合、その要求は未確認になります。新しい観測で得た固定式の誤差は引き続き読めます。

共同fitと数量差では元の左右順、共有／群別係数、Trainの `fit_risk` を引き継ぎます。重みを変える場合は受取Studyとrequestの両方を更新します。経路・断面の座標、単位、方向も凍結されます。追加解析に拡張が必要な場合はREADMEの実装・版を導入して明示登録します。固定比較と校正・追加解析をまとめるには `export` に `--decision`、`--interval`、`--supplement` を指定します。

大きな根拠は最大4,000,000 byteずつ分けて保存します。索引・校正と履歴のメタデータは一ファイル100,000,000 byte、数値Prediction・式宣言・関係残差は一ファイル20,000,000 byteが読込上限です。閲覧する対象や同梱する式を絞っても、報告中の保存回答と全値表は維持されます。

### 数量の点値と条件付き区間

求めたい数量Qを `expression`、`prediction_at`、`derivative_at`、`limit_at` のいずれかで定義し、単位を宣言します。次は無次元の応答を入力 `x=1` で求める `evaluate_equations(study, request, run_dir=...)` のrequestです。式だけを扱う場合は `analyze_formula` の `options.quantities` を使います。

```json
{
  "kind": "quantity",
  "quantities": {
    "response_at_one": {"unit": "1", "definition": {"prediction_at": {"x": 1}}}
  }
}
```

元の機能的定義と各式での計算用表現を読みます。たとえば二つの飽和式の「飽和値」なら、異なる係数名でも同じ物理量を表す各式の定義を `definitions: {保存subjectID: 定義}` で対応させます。点・方向を別の互換単位で与えるなら `input_units` に全入力の単位を指定します。比較には値と差分の意味、係数状態、実際の点・方向・単位を使います。未値係数が残る場合は判明した記号関係と不足条件が回答です。

| 知りたいこと | 指定と判断 |
| --- | --- |
| 一つの式の区間 | 別のrequestで `kind: interval`、例として `method: profile`。`questions` の観測誤差モデル・信頼水準・`scope.extent` と数値走査の範囲 を指定します。`local_numerical` は局所の数値的範囲、`full_parameter_domain` は宣言した係数可行集合全体への問い。Train基準fitのQ点値と同じfitの端点・適合根拠を読みます。 [区間と端点の仕様](developer_spec.md#35-条件付き尤度と端点の根拠) |
| 推定精度が用途に足りるか | Study作成時に `purpose: parameter_interpretation`、量・条件・許容幅の `quantity_tolerances`、式と観測を固定した根拠 `coefficient_inference` を宣言します。事前固定の持込み式なら `basis: prespecified` と `reason` を指定。区間幅、必須の回答、残差と誤差模型の整合を同じfitで判定します。`coefficient_inference.compatibility_level` の既定は0.95です。 |
| 観測から選んだ構造の係数を別観測で使えるか | 元Studyで固定した一つのPredictionを新しいStudyの `sources` に `bundle` で渡し、`basis: independent` と `reason` を指定します。共通の `data.observation_identity.namespace` で元の行・群・地点との重複、独立性、推定用Trainの根拠を照合し、`choose`・`finalize` で採否を確認します。 [独立な係数推論の例](../examples/coefficient_inference.py) |
| 同じ観測から推定した二式の数量差 | `kind: quantity_difference`。`pair` に左・右の保存ID、`quantities`、`sampling_unit`、`assumptions`、`draws`・`seed`・`confidence_level` を明示します。各回で同じTrain行または群を両式に再標本化し、左−右の経験分位点を読みます。応答条件が最適化に作用する場合は、可行な基準fitと再標本化記録を残し、現行の百分位区間を保留します。 [対応のある数量差](../examples/paired_quantity.py) |

反復測定から測定誤差を推定するEIV bootstrapでは、成功した再標本と数値分位点を確認できます。係数の精度判定は、その幅の統計的な支持を確認できる場合に行います。個別の係数区間を同時の可行集合と読むには、別の推論条件が必要です。

上の数量差や共同fitは、元の式と可行条件を保って独立な係数の組合せへ縮約できる場合、その組合せを推定できます。例えば `(a*b)*x+(b*a)+d` は、候補式の両箇所の積を同じ係数組合せとして扱います。宣言量の `a*b` と `b*a` も同じ条件で比較できます。等価性には元の式と数量の演算条件を含めます。保存式に代表係数点を使う場合も、個々の `a,b` の値は推定された数量と区別されます。群別fitでは群の予測式と、推定された組合せ・単なる代表係数を併記します。 [数量差と受渡しの例](../examples/paired_quantity.py)

### 複数実験に共通する式をfitする

`evaluate` の `kind: group_fit` では、`id` に明示式の保存IDを、`shared_parameters` と `group_parameters` に自由係数名を指定します。例えば同じ傾き `a` と実験別切片 `b` なら、`a*x+b` に対して `["a"]` と `["b"]` を渡します。群はProblemの `split.group_column` で定め、各係数を一度ずつ割り当てます。全Train群を一つの最小二乗問題でfitし、群別の観測・予測と共有係数を同じ結果で読みます。

持ち出した群別Predictionには、元の入力列に加えて、凍結した実験ラベルの列が必要です。同じラベルが同じ実験を示す入力に使います。別の群、未登録の群、空欄は行の無効理由に残ります。hard条件の下でTrain観測から係数を局所的に分離できるかを調べます。soft罰則により解が定まる場合でも、観測が係数を分離できると確認できなければ、群別実行物の提供を保留します。共同fitの例は、元の条件 `f(100 cm, 0) = 2000 mm` に従って共有傾きを2とし、実験別係数をTrainから求めます。 [共同fitから既知群の実行まで](../examples/group_fit.py)

## 8. 困ったときと確認範囲

任意コマンドのDocker実行記録は `results/executions/<日時-ID>/container_execution.json`、タスク指定時は `--run-dir` の下に保存します。例スクリプト自身の出力先とランチャーの実行記録先は個別に指定できます。

| 状態 | 確認するもの |
| --- | --- |
| `blocked` / `not_started` | 共通入力、選んだ手法、単位・既知式・応答条件の併用、必要資産。静的に止まった理由 |
| source・実行環境の不一致 | runに記録されたペイロードと固定profile。使うprofileを `--build` で更新して新しいrunを開始 |
| timeout / OOM / `partial` | 上限、終了理由、回収できた完了候補。探索の完走と保存の成否 |
| 候補なし・適格代表なし | 各候補の拒否理由、要求、元の式と単位、使用できた行 |
| 保存失敗 | hostとguestの空き、最後の正常保存、出力先の状態。出力名が新規かを確認 |
| 図や答えが欠けている | 元の保存値、対象・条件・理由、選んだ出力オプション |

通常の資源上限はCPU 4、メモリ10gです。メモリは `--memory`、保存する余裕は `--storage-reserve`、追加で容量を確認するホストの場所は `--storage-check-root` で指定できます。Linuxの一時領域とDocker/WSLの物理格納先をそれぞれ確認します。出力を外部に置くときは `--output-root` に専用ディレクトリのホスト絶対パスを指定します。その配下がコンテナーでは `/run-output`、相対 `--run-dir` は外部root基準です。入力はプロジェクト側に置きます。

`outputs` は新しいディレクトリに発行します。`evaluate` 自体が実行に失敗したときは終了コードが非0になり、保存できた結果のパスと理由が返ります。解析を完了しても、科学的な問いが未確定のことがあります。結果の回答状態まで確認してください。形式や実装が変わった後は元観測・分割・設定から新たに実行します。 [確認した範囲と制限](validation.md)

## 9. 式のみ・測定・反復の詳細入力

### 9.1 観測なしの数学的性質と数量

```powershell
py -3.13 scripts/run_linux.py --profile core -- python examples/formula.py --run-dir results/formula-example
```

`outputs/report.html` で `(x*x-1)/(x-1)` と `x+1` を比較します。両式が定義される点では一致しますが、元式は `x=1` に穴を持ちます。約分した実行式に元guardを保持することを確かめられます。`observed-comparison/output/report.html` は別の例です。`x` と `x³` は構成した観測 `x=-1,0,1` で一致し、`x=1/2` で左−右は3/8です。 [元式、比較相手、新入力](../examples/formula.py)

| 調べること | 入力と結果 |
| --- | --- |
| 自分の式を解析する | `analyze_formula` または `formula FORMULA_PLAN.json --run-dir NEW_RUN` に `schema`、`expression`、`parameters`、`options` を指定します。式は作業座標、照会点・比較域は公開列と公開単位。値のない係数も宣言でき、別途bindした値は別状態として保存します。 |
| 宣言域と係数族について命題を確認する | `options.properties` で符号、単調性、値域、定義可能性と係数状態を指定します。二式の `compare` では `coefficients: "fixed"` または `"family"` を指定。両元適用域内の比較域Dを与え、共通実定義域での一致とD全域での代替可否を読みます。反例は元の領域と可行係数条件に照合します。 |
| 単位や数値許容が関わる | `schema.unit_definitions` は観測設定と同じ形式。Studyにだけ現れる単位もProblemへ定義しplanと一緒に準備します。有限点比較の `tolerance.unit` は相対許容の基準座標で、絶対温度の割合なら `K` を指定します。近似尺度や公開点からの復元に丸めがある場合は、変換・作業座標・有効maskと実数上の判断を併読します。 |
| 非受理だったnative返却を読む | 現行Studyの実在する `@native_output` のIDを指定します。原式・入力条件から数学宣言を作れる範囲と、元の数値受理理由を読みます。 [返却式の解析](../examples/native_interpretation.py) |

元のProblemで明示したhard応答、元guardと係数可行集合は条件の由来とともに読みます。再パラメータ化の実行物を発行できるのは、元適用域で新しいguardが成り立つと確認できた場合です。

宣言域の上下端を厳密に区別したいときは、式JSONに元の十進値を書くか、Pythonの式宣言では十進文字列を渡してください。すでに丸めたPythonのfloatから元の桁は復元できません。上の例の比較式の上端は `2.00000000000000001` です。新CSVの `edge` と `above` は同じFloat64値に丸まりますが、元の読値で上端に一致するのは `edge` だけです。`new-input-comparison/predictions.csv` の `valid` と `invalid_reason`、報告の入力表の公開単位と宣言域を対応させてください。出力に境界がある場合は、式が実際に返した値にも条件を適用します。

Studyの固定有理式について閉区間の定義域、分母の非零、弱単調性を調べる例です。`evaluate STUDY --request request.json --run-dir NEW_RUN` に渡し、保存IDと区間を対象に合わせます。他の入力があれば `at` に各列の固定値を公開単位で指定します。 [閉区間の根拠と適用範囲](developer_spec.md#固定式の閉区間を検査する)

```json
{
  "kind": "interpretation",
  "ids": ["保存した式ID"],
  "rational_interval": {"column": "x", "unit": "1", "interval": [-0.5, 0.5], "monotonicity": "nondecreasing"}
}
```

初期勾配は `derivative_at`、飽和値などの有限片側極限は `limit_at` で指定します。例えば `x` が唯一の入力で `x≥0` の場合、勾配は `{"derivative_at":{"column":"x","point":{"x":0},"side":"right"}}`、正の無限大への極限は `{"limit_at":{"column":"x","point":{"x":"inf"},"side":"left"}}` です。複数入力なら他の列も固定します。元点が有効であることを要する微分と、穴へ近づく極限では定義条件が異なります。微分の単位は出力差／入力差、極限値は元の出力の単位です。

係数族の結論と観測推定には異なる根拠があります。例えば `(a*a+b*b)*x` に `a*a+b*b=1` を宣言すると、未値の `a,b` でも族の傾きは1と分かります。個々の係数値を推定するなら、その観測と推論仮定を指定します。

### 9.2 測定誤差と次の測定

```powershell
py -3.13 scripts/run_linux.py --profile core -- python examples/measurement_errors.py --run-dir results/eiv-known
py -3.13 scripts/run_linux.py --profile core -- python examples/measurement_errors.py --estimate-errors --run-dir results/eiv-estimated
```

一行目は既知共分散、二行目は反復測定から共分散を推定するGaussian EIVの例です。測定列・単位・行内共分散を与え、同じsiteで潜在条件、同じerror groupで誤差構造を共有する前提を確認します。元のTrain測定が潜在座標の域外なら通常探索は事前に止まり、明示式の `fit_hypotheses(..., estimator="eiv")` は元の測定を使えます。入力の不確かさを点予測に伝える問いと、係数推定に測定誤差を用いる問いは区別します。 [測定モデル・係数・実行例](../examples/measurement_errors.py)

- **局所尤度**　可行な基準fitと同じ尤度の `ΔNLL` 交差を確認します。`range` と任意の `step` は数量の単位で指定します。例の `response80` は `a+b` を `[2.7,3.3]` で0.05刻みに調べます。`profile-output/report.html` で左右端と、基準から端までの最大未評価幅を読めます。未評価部分の連結性や大域最適性には別の根拠が必要です。
- **信頼集合**　独立した一入力直線観測、既知で各行に共通の共分散では、傾きまたは一対一のアフィン数量の有限標本信頼集合を求められます。既知の独立x/y誤差を使う直線Demingも同じ固定傾きの検定を使います。係数境界、hard応答、target支持域で絞った可行域へ元の数量を写します。例えば `y=a*x` と `y(2.8)≥9` なら `a≥9/2.8` となり、`log(a−3)` もそこで定義されます。可行域内の穴・条件の射影・端点確認が未解決なら、幅による判断は保留です。空集合と、一般非線形EIVで確認した局所交差は報告で区別します。
- **次に測る点**　実観測に基づくfitと、仮想測定点、測る列、共分散、単位、費用を指定します。同じ仮想条件で競合式の再fitによる差、対象係数・数量の局所情報や分散の指標を比較します。候補と選定理由は測定計画に保存し、実測結果はその後の観測で確認します。

### 9.3 構造の反復

個別に実行する場合は `stability-prepare PREPARED --options PLAN --run-dir EXPERIMENT` にJSONまたはYAMLを渡します。係数fitを指定した試行は `stability-fit EXPERIMENT --id RUN_ID` で起動します。保存先は実験に記録した試行IDで決まります。

```powershell
py -3.13 scripts/run_linux.py --profile core -- python examples/stability.py --run-dir results/stability-input
py -3.13 scripts/run_stability.py --prepared results/stability-input/parent --plan results/stability-input/stability-plan.json --run-dir results/stability-run
```

一行目で親Problemと反復計画を用意し、二行目をホストで実行します。どの式構造が繰り返し現れるかを、Trainの行・独立群の再標本化と探索seedごとに確認します。子試行は親のSelectionを使い、Finalを開きません。出現回数は予定run数、失敗・未判定数とともに読みます。 [計画の例](../examples/stability.py)

### 9.4 将来観測の予測区間

```powershell
py -3.13 scripts/run_linux.py --profile core -- python examples/prediction_intervals.py --output results/prediction-intervals
```

固定予測器を独立な40群で校正し、別の40群で被覆を監査します。各群は3観測です。交換可能性と水準を宣言し、行単位の被覆率と群全体の同時被覆率を、それぞれの分母・幅・無効行とともに読みます。群や反復測定サイトを独立単位とするなら `group_column` を指定します。既知サイトの区画間共有と、新サイトでの校正には異なる独立性の根拠が必要です。

有効単位不足、元の観測域外のtarget、式を実行できない行などは校正の状態と理由を読みます。被覆監査には対象全体の分母と無効行が残ります。EIVの潜在量の域と実測値の受理には各々の宣言が適用されます。同じ合成系列は共有台帳で照合されるため、再実行時に採用が保留されることがあります。`--seed` で別の合成系列を生成できます。

校正結果を渡すときは `--interval`、対応する被覆監査を添えるなら `--coverage` に `coverage.json` を指定します。点予測を別名で同梱せず区間だけを渡すこともできます。単独の区間は `interval.json`、`prediction.json`、`coverage_observations.json` を含むディレクトリごと渡します。

```powershell
$calculation = 'results/prediction-intervals/calculation'
py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic export "$calculation/comparison" --decision "$calculation/use" --interval "$calculation/interval" --coverage "$calculation/interval-audit/coverage.json" --run-dir results/prediction-interval-handoff
```

Final監査も発行され、その監査を一緒に渡す場合は `--audit "$calculation/final"` を追加します。

別の被覆監査には `sample_id`、入力、観測target、群校正なら同名の群列を用意し、`audit-options.json` に必要な `units`、`observation_identity`、層・領域の `conditions` を指定します。監査は新しい `--run-dir` に `coverage.json` を保存します。

```powershell
py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic interval-audit results/prediction-interval-handoff/interval --data new-observations.csv --options audit-options.json --run-dir results/new-coverage
```

将来観測の区間を計算する場合、`predict_csv` または `predict` に例の `calculation/interval` を渡します。結果packageを入力にするときは `interval=True` または `--interval` を指定します。例の新CSVには `length_cm` と実測単位が必要です。計算結果に元の校正参照が付きます。 [新CSVと出力の読み方](#式を渡す新しいcsvで使う)

## オフライン配布と権利

lean wheelはNode本体を含みません。新しい図・数式を含むHTMLの生成にはNode 24.18.0を明示導入するか、通常Docker profileを使います。完成HTMLの閲覧、保存式の推論、TXT/CSVのみの出力にはNodeは不要です。

実行環境は版名とペイロードの両方で確認します。受取packageの `reuse.runtime.producer_runtime` を、使用するsourceの `SOURCE_MANIFEST.json.runtime` またはlean bundleの `MANIFEST.json.runtime` と照合し、導入後は `python -m ml_platform_symbolic._version` を確認します。対象固有の単位resolverや拡張はそれぞれの宣言に従います。

sourceを引き継ぐ場合は `py -3.13 scripts/export_source.py --output build/source-copy` で新規ディレクトリへ書き出します。source exportは明示した公開観測・出典・固定splitを含みます。利用者の私有観測、生成結果、モデル資産、cacheは対象外です。wheelを作る場合は、更新したcore profileで次を実行します。

```powershell
py -3.13 scripts/run_linux.py --profile core --output-root build --run-dir build/package-execution -- python scripts/build_wheel.py --directory build/package
```

必要な場合は生成した `build/package/dist/` のwheelと依存wheelhouseを `scripts/build_internal_release.py` に渡します。利用・複製・受渡しは本体、共有core、依存、モデル資産、データそれぞれの条件を確認してください。

### 固定wheelhouseでの導入

作成済みlean bundleのルートで実行します。対象はLinux x86-64、Python 3.11、glibc 2.28以上です。最後の行で新規HTMLと図を生成するため、実行前にNode 24.18.0をPATHへ追加します。

```sh
python3.11 verify_manifest.py
python3.11 -m venv .venv
.venv/bin/python -m pip install --no-index --find-links wheelhouse --require-hashes -r requirements-lean.txt
.venv/bin/python -m pip check
.venv/bin/python native-source/examples/basic.py --output results/basic
```

実行前に `MANIFEST.json`、 `RELEASE_STATUS.json`、 `NOTICES`、 `THIRD_PARTY.json` で配布物の状態と条件を確認します。主5手法のnativeライブラリ、Julia、GPU環境、チェックポイントは必要に応じてsource側で準備します。
