# 関数同定基盤 ユーザーマニュアル

この基盤は、観測から探索した式と利用者が提示した式を、同じ変数・単位・既知式・制約の下で比較、解釈し、保存後も使えるようにします。研究・技術者が、どの式や数量について、どの条件で何が分かり、次に何を確認すべきかを判断するための道具です。観測への適合、数学的成立、統計的支持、用途上の十分性には、それぞれの根拠が要ります。

受け取った結果を読むときは、最初に `report.html` を開きます。答えとその条件を確認し、式や区間を計算に使う場合は、同じ報告の「保存と次の利用」から実際の同梱物と入力仕様へ進みます。使い方の入口は次のとおりです。

| やりたいこと | 手順 |
| --- | --- |
| 保存済み結果を読む | [グラフと結果を読む](#6-グラフと結果を読む) |
| 観測から探索する、持込み式を観測で評価する | [導入](#2-導入と最小実行)、[データと設定](#3-データと設定)、[探索と比較](#5-探索と比較を実行する) |
| 用途判断、数量の推定、保存式による新CSVの計算 | [採用・解釈・保存](#7-採用解釈保存) |
| 観測を使わない解析、測定誤差を含む推定、反復実験 | [式のみ・測定・反復の詳細入力](#9-式のみ測定反復の詳細入力) |

各手法の能力、実装境界、保存形式は[開発者仕様書](developer_spec.md)を参照してください。実際に確認した対象と限界は[実行と検証の記録](validation.md)にあります。

## 1. 何をする基盤か

観測を使う場合は、まずデータ、単位、許される式、用途と分割を決めます。探索・係数推定には **Train** を使い、共通条件で測った **Selection** の誤差と適格性から表示代表を固定します。意思決定に最終監査が必要なら、固定した式を **Final** または明示した外部観測で採点します。比較から再利用まで、対象の式、係数状態、条件、観測IDを保存記録で対応させます。

![観測を使うときの処理順。入力を固定し、Trainで探索、Selectionで比較。用途判断とFinalは必要な場合に実行する。](figures/workflow.svg)

標準は固定holdout・1 seedです。meanとlinearは簡潔な対案として役立ちます。手法の有用性は、同じ観測での誤差、複雑度、要求への適格性、応答、実行費用を合わせて検討します。用途の許容値を指定していない場合、誤差の大小から分かるのは比較した条件での差までです。[代表ベンチマークの用途と出典](../data/README.md)

式だけが与えられたときは、変数・係数・成立条件を宣言し、観測なしで記号解析や数量の点値を求められます。観測で二式の予測が一致するか、指定域で二式が数学的に同じか、特定用途で互いを置き換えられるかは、それぞれ別の問いです。

## 2. 導入と最小実行

リポジトリ直下で実行します。WindowsではホストのPythonからlauncherを起動し、計算はLinux Docker内で行います。次の例ではWindowsのPython launcherを使います。インストール済みPythonを通常の `python` で起動できる環境では、先頭の `py -3.13` を `python` に置き換えられます。区切りの `--` より後ろはコンテナー内のコマンドです。

```powershell
py -3.13 scripts/run_linux.py --profile core --build -- python examples/basic.py --output results/basic
```

`results/basic/outputs/report.html` を開くと、合成観測に対するmean、linear、dictionaryの候補とSelection比較を読めます。計算記録は `results/basic/calculation/` にあります。使った条件と結果の保存までを確認する例です。再実行時は新しい出力名を使います。[例の一覧](../examples/README.md)

主5手法の実行に使う固定profileは次のとおりです。使うprofileを初回と実装更新後に `--build` で更新します。ビルドにはネットワークと保存領域が必要です。通常実行ではネットワークを無効にし、プロジェクトは読取専用で、指定出力先に書き込みます。

| Profile | 用途 |
| --- | --- |
| `core` | 入力確認、比較基準、共通評価・保存・表示 |
| `classic` | PySR、ParFam、TorchSISSO、PhySO |
| `e2e` | E2E Transformer。別途、固定チェックポイントが必要 |

```powershell
py -3.13 scripts/run_linux.py --profile classic --build -- python -m ml_platform_symbolic --version
py -3.13 scripts/run_linux.py --profile e2e --build --setup-network --output-root pretrained -- python scripts/setup_e2e_assets.py
```

最初の行はclassicを使うときに実行します。二行目はE2Eを使うときに、資産の利用条件を確認して取得する手順です。E2Eの問題設定には `"model_assets":{"e2e":{"manifest_file":"pretrained/e2e/manifest.json"}}` を指定します。通常探索は指定の資産とハッシュを事前確認します。図と数式を含む新しいHTMLの生成には、固定profileに含まれるNode 24.18.0を使います。完成HTMLはオフラインで閲覧できます。

## 3. データと設定

### 3.1 同梱の入力を確認する

```powershell
py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic validate examples/input/input_demo.json
py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic engines pysr
```

入力例は長さと応答の単位、行ID、固定分割、指定点での応答条件を宣言しています。linearの例では応答条件を探索後の判定に使います。 `inputs_valid` は共通入力と利用可能な静的検査の通過を示します。 `engines` は手法に宣言されたオプションと能力の確認に使い、実環境での起動や探索の成否は各runの記録で確かめます。[入力JSON・CSV・分割](../examples/input/README.md)

### 3.2 自分のCSVで指定する

まず、観測表のどの列が何の量かを決めます。設定の `data.local_path` は観測CSVを指し、相対パスは実行時の作業ディレクトリを基準に解決します。 `data.feature_columns` には順序付きの説明変数列、 `data.target_column` には数値の目的変数1列を指定します。CSVには一意な `sample_id` を付けます。入力列、目的列、ID列、群列を区別し、重複列や不正な行幅、必要値の空欄・非有限値は入力時に確認してください。数値と文字列IDは保存後にも対応します。

`data.units` にはCSVで実際に使う単位を指定します。例えば長さがcm、応答がmmなら `{"length":"cm","response":"mm"}` です。 `"1"` は無次元、 `null` は単位不明を表します。絶対温度などの値と温度差などの差分は `data.coordinate_roles` の `value` / `difference` で区別します。内部換算の作業座標と、CSV・式表示・新入力で使う公開座標の対応は保存され、 `validate` で確認できます。 `data.domain` の境界もCSVの単位で指定します。

厳密な換算関係がある単位は同じ物理値として扱います。例えば `13 arcmin` と `780 arcsec`、 `32 °F` と `0 °C` で入力した同じ観測は、境界と履歴の照合でも同じ換算を使います。数量の `input_units` も、指定した単位から凍結した作業座標へ直接換算します。単位の定義に数値近似が残る場合は、その由来と、判断できた範囲を保存します。エネルギーとトルクのように区別が必要な場合は `data.quantity_kinds` に列名と量の識別名を指定します。 [単位の定義と実行](developer_spec.md#31-座標単位複雑度)

入力・目的値の元領域は、境界で丸めが判断を変え得る場合に元の十進値と単位で確認します。観測の図表は計算に使える精度で表示するため、異なる十進値が同じ位置に描かれる場合があります。通常成果物の `original_observations_train.csv`、`original_observations_selection.csv`、監査を含む場合の `original_observations_final.csv` または `original_observations_external.csv` は、実際の使用列の原表値・単位を行IDとともに示します。導関数の単位に出る `Δ(...)` は、括弧内の単位の尺度を保った差分を表します。

研究室や計測手順の単位は `data.unit_definitions` に定義を追加します。以下は `1 aqv = 2.5 mL` を使う観測表で、実際の列と追加定義を記す部分です。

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

`id` は名前空間付きの安定した識別名です。`reference` は既存単位または単位式で、`multiplier` は十進数や分数で指定できます。必要なら参照単位での原点 `offset` を指定し、列で点と差の意味を宣言します。手順内だけで意味を持つ単位は `reference` を省いて独立の基準として定義できます。定義と出典は使用時に凍結されます。異なる定義と衝突した記号は入力時に通知されるため、別の記号を選んでください。画素から長さへの測定モデルや参照量付きdBのような文脈依存の関係は、必要な条件を式や校正で指定します。

観測の出典ファイルを付ける場合は `data.source_metadata` にJSONのパスを指定し、`table_sha256` を実CSVに合わせます。固定分割への既露出を宣言する出典には `split_sha256` も必要です。層や比較重みの群を使う場合は準備時にStudy planで宣言するか、使う列を `data.id_columns` に列挙します。既に凍結した属性は元CSVなしで使えます。新しい属性が必要なときは、対象列を明示した準備を作ります。

標準の固定分割では `split.file` に `sample_id,partition` のCSVを指定し、観測IDを過不足なく一度ずつ割り当てます。 `evaluation.mode` が `holdout` の場合は空でない `train`、 `selection`、 `final` が必要です。内部Finalを持たない `exploratory` は `train` と `selection` を使います。 `split.group_column` を指定する場合、同じ実験・個体・設計などの群を複数区画に分けません。群から分割を生成する場合、 `valid_size` はholdoutの全群に対するFinalの割合、 `selection_size` はFinalを除いた群に対するSelectionの割合です。行数は群の大きさと切上げに左右されます。

割合を指定できるのは群分割で対応する区画を生成する場合です。固定分割ではCSVの割当が基準です。 `split.seed` は分割生成と、設定に応じて準備時の検査点の生成にも使います。

反復測定は `observation_model.replicate_site_column` にサイト列を指定します。Gaussian EIVの反復共分散に指定したサイトも使えます。既定の `site_scope: new_sites` ではサイトを区画間で共有しません。独立群も宣言した場合は一つのサイトを一つの群に所属させます。同じサイトで測り直した観測を区画間で比較する場合は、固定分割と `site_scope: existing_sites` を指定します。 `split.group_column` を指定した場合は宣言した群の分離も必要です。この監査から読めるのは既知サイトでの結果です。目的変数をサイト、群、層などの識別列には指定できません。

### 3.3 条件の範囲を読む

元の式・座標・単位で条件を宣言すると、保存した条件から数値実行と数学解析の両方をたどれます。式に書いた `0.35` と `7/20` は同じ実数を表します。予測は凍結した式の有限精度による実行を記録します。換算に近似参照が必要な場合は、名目上の計算値と厳密な値を区別して読みます。

| 条件 | 何を表すか |
| --- | --- |
| Trainの各入力軸の範囲 | 学習した観測の記述。複数入力が同時に観測で支持されるかは、入力の組合せや群を見て判断する |
| 宣言域・入力幾何 | モデルを評価する入力の条件。軸別境界に加え、入力間の関係があればその条件が作用する |
| 式のguard・係数条件 | 分母の非零や元の係数可行集合など、式と係数状態に由来する条件 |
| 応答条件の点・差分方向 | 要求した値・傾き等を評価する有限の点や差分。適用段階と座標を確認する |
| Selection・Final・外部表 | 観測で比較・監査した範囲。観測の由来、区画、Finalの露出を確認する |

例えば、Trainより広い範囲での外挿を調べるなら、宣言域内にある観測を使います。入力が同時に動く組成や拘束系では、実行可能な方向を宣言します。厳密な等式で次元を減らす場合は、許容幅ゼロの等式と、単位換算後の値を厳密に復元できる写像が必要です。許容幅がある宣言では帯の中の差を保持します。

## 4. 手法・条件・予算を選ぶ

### 4.1 手法を選ぶ問い

広い式木を探索するにはPySR、想定した多項式・有理式などの関数族を調べるにはParFam、少数の記述子を選ぶにはTorchSISSOを検討します。事前学習済みモデルが提案する構造を加える場合はE2E、次元が式生成にどう効くかを調べる場合はPhySOが入口です。各手法の探索空間、対象となる条件、設定上限から、自分の問いに適したものを選びます。[各手法の原理・対応条件・固定版](developer_spec.md#4-5手法の原理と接続)

### 4.2 設定と予算を固定する

`search.engines` に使う手法、 `search.seeds` に探索seed、 `search.engine_options` に手法別の予算と設定を指定します。使う手法を変えたら対応する `engine_options` と `runtimes` もそろえます。 `max_wall_seconds` は手法・seedごとの上限です。その上限で候補なし、timeout、無収束だった試行は分けて読みます。 `candidate_pool_policy: all` が既定です。候補数を意図して制限する場合は `pareto_diverse` と `max_export_candidates` を明示し、保存された範囲で比較します。

設定を決めたら、準備時に観測・単位・分割・要求を凍結します。要求や設定を変更したときは、新しいrunで準備し直し、同条件の比較に必要な元観測と分割は維持します。

ParFamで少数の交互作用や曲率を持つ多項式族を調べる場合は、`family_search: up_to` と `sparse_polynomial` を指定できます。切片と許可された全入力の一次項から始め、指定次数以下の非線形単項式を加えた族を探索します。`max_nonlinear_terms` は一つの族へ加える項数、`max_families` は列挙する追加族数の上限です。`requirements.max_nodes` は各族を元入力座標に戻した式に適用します。費用と実際にfitした族は実行記録で確認できます。 [既存設定からの実行例](../benchmarks/README.md#疎な多項式族の比較)

### 4.3 単位・既知式・応答条件

| 設定 | 指定する意味 |
| --- | --- |
| `requirements.allowed_operators` / `allowed_variables` | 許す演算と元の入力列。手法と座標変換の組合せに応じて事前検査を受ける |
| `requirements.max_nodes` | 元入力座標に展開した式のASTノード上限。手法固有のtoken数や作業式の節点数は別に読む |
| `requirements.require_units` / `unit_search` | 前者は共通評価で単位適格を要求し、後者は探索段階にも単位を使う必須要求 |
| `requirements.fixed_constants` / `equation_template` | 固定値と単位、既知外枠、未知関数、固定・自由・共有係数 |
| `requirements.required_responses` | 明示した点での値の範囲、指定方向・尺度で計算する有限差分など |

単位適格には次元、尺度、絶対値か差分かという数量の意味が関係します。単位不明や意味が確定しない式はその状態を保持します。 `unit_search` や応答条件について、目的に必要な段階へ伝わる手法を選んでください。未対応の組合せは事前確認で理由を示します。係数に単位の候補がある場合、宣言済みの単位と式から一意に導かれる単位を結果で区別します。

完全に形が既知で係数だけ未知なら、空のslotsを持つ `equation_template` と `known_form` を使います。形の一部を探索する場合は、その関数をslotで宣言します。templateは作業座標の `x0,x1,...` 順で記述します。同名slotの複数の呼出しは同じ関数と係数を共有し、学習・評価は元の観測値に対する全体予測で行います。PySRでは外枠と各slotに `guards` を指定できます。slot内のguardでは仮引数を `{var: 仮引数名}`、その呼出しの出力を `{output: true}` で参照します。例えば `{expression: {output: true}, relation: open, lower: 0}` はそのslotの各呼出しで正の出力を要求します。Trainと探索に使う有限応答点で適用し、保存した式の実行でも各呼出しの条件を保持します。連続域での成立を調べる場合は、その領域について数学解析を指定します。手法ごとの外枠、係数境界・共有の対応は仕様を確認してください。 [既知外枠の実行例](../examples/partial_equations.py) · [手法別の対応](developer_spec.md#4-5手法の原理と接続)

TorchSISSOで `y = 2 + 2*f(x0) − 0.5*f(x1) − 1.5*f(x2)` を調べるなら、`search.engines` に `torchsisso`、その `engine_options` に `dimensional: true` を指定します。 `equation_template` に固定加算項と三つの倍率付き呼出しを記述し、slot名はすべて `f`、引数は各呼出しの変数にします。slotの入出力単位と許可演算も宣言します。この例では倍率和がゼロで、全体式の観測から `f` の定数項は決まりません。発行された全体式と適用条件を確認し、未知slotの定数項は代表値0と読みます。 [公開入口から同じ設定を実行する対照](../tests/test_torchsisso_template.py#L343)

応答条件を要求する設定の一部を示します。 `x` が公開入力の列名で、値域の単位は宣言済みの目的変数の単位です。

```yaml
requirements:
  required_responses:
    enforcement: hard
    points: [{x: 0}]
    bounds: [0.99, 1.01]
search:
  response_mode: search
```

`search` / `hard` は新規応答要求の既定です。 `hard` の可行条件、 `soft` の罰則、明示した `filter` の事後確認は作用が異なります。差分条件は点・方向・刻み・許容値を指定し、差分が使う点も宣言域内に置きます。有限点での適合から読める範囲は保存した点と条件までです。連続区間の性質には、その問いを扱う根拠を別に確認してください。[応答制約の適用段階](developer_spec.md#33-応答制約)

閾値付近の有限応答は式の演算誤差を考慮して判定します。点で値の範囲をhard条件にした場合は、式の実数値と、保存式を実行したときに得る値の両方が範囲を満たす必要があります。報告の未確定は、有効な値を計算できても指定した符号や範囲の成否を確かめ切れない場合を含みます。指定した点と幅は保ちます。

`soft` の有限な違反はSelectionに残り、その違反だけで候補を除外しません。入力と目的変数の宣言域、式と差分の有限実行は引き続き確認します。候補の除外も要求する場合はStudyの追加評価条件を明示します。

明示式を初めてStudyへ登録したときのhard応答条件は、式と一緒に持ち出せます。その式を受け取って再fitすると、元条件の点・単位・範囲を保ち、受取側の推定条件も適用します。元条件の点が受取側の運用域外でも、元の式族に対する条件として扱います。再fit後の予測には受取側の適用域が必要です。 [元の応答条件を持つ式の共同fit](../examples/group_fit.py)

## 5. 探索と比較を実行する

同梱の入力から、通常launcherの準備、探索、比較を一度つなげられます。今回の確認ではlinearの候補が保存され、要求した単位適格が未確定のためSelection代表はありませんでした。候補表の判定と理由を確認する例として使えます。固定代表の比較を読む場合は[最小実行の合成例](#2-導入と最小実行)を使います。[実行と検証の記録](validation.md)

```powershell
py -3.13 scripts/run_linux.py --config examples/input/input_demo.json --run-dir results/input-demo/calculation --compare
```

自分の問題では `--config` に完全な問題設定を渡し、新しい `--run-dir` を使います。 `--compare` を付けると、適格かつ有限なSelection RMSEが最小の候補を、探索実行と適用条件ごとに代表として固定し、同点はID順で決めます。手法ごとの失敗を記録して続行できるかは `search.allow_partial_engines` を確認してください。探索までで止める場合は `--compare` を省略します。標準の比較はSelectionまでです。

`requirements.search_target_domain: true` を指定すると、PySRは `data.domain` のtarget境界を、Trainと宣言入力域から独立に生成した有限点へhard条件として適用します。応答点を指定すると、その点と差分点でも実行条件を確認します。境界の宣言だけの場合、target域は観測受理と共通評価・再利用の条件になります。EIV設定で元のTrain測定が潜在chartから外れる場合、通常探索は開始前に止まります。明示式と測定誤差の仮定を用意すれば、`fit_hypotheses(..., estimator="eiv")` は元の測定を使えます。

`fit_risk` はTrainで最小化する二乗誤差の母集団です。既定は行を等重みにする `rows` です。`equal_groups` は `split.group_column` の各Train群に同じ総重みを与えます。明示 `least_squares` と `mean`・`linear`・`dictionary`・`known_form`・PySRが対応します。Studyの `comparison_risk` はSelection・監査の母集団を独立して定めます。 [行重み・群重みでのfitと比較の例](../examples/comparison_risk.py)

同じ観測・固定分割で探索予算や事前条件を変えた結果は、各実行の `sources` 要素に `discovery` と対応する `prepared_run` を指定して同じStudyで比較できます。候補、代表、失敗、費用は実行ごとに読みます。相対比較の `reference` が複数の実行に一致する場合は、比較の保存表にある `attempt_id` で指定します。同じ実行に複数の適用条件がある場合は `condition_sha256` も指定できます。

ParFamは予定、開始、返却、winner比較まで進んだ族を区別します。途中で予算に達した試行でも返却済みの式を読めます。どこまで探索したかは比較の実行状態と停止理由を確認してください。

同じ設定と観測で、順序付きの観測ペア、領域、固定断面、用途の許容値などを宣言する場合は、 `--compare --study-plan plan.json` を指定します。断面を計算する場合は変える列とその値、他の列の固定値 `at` を公開単位で与えます。一入力では `at` を省略できます。断面・応答経路の適格性は、指定した点の元座標と、追加の作業座標条件の両方を確認します。実際の観測同士の差と、仮想の断面上でのモデル同士の差を読み分けます。観測ペアの指定例は応答のPython例にもあります。 [応答・観測差の例](../examples/response.py) · [実データと監査の実行](../benchmarks/README.md)

持込み式を調べるには、 `create_study` に観測と分割、 `sources` の `manual` 宣言、比較の条件を渡します。保存係数の式をそのまま比べる場合は式のIDを使い、係数を改めて推定する場合は明示fitを行って別の状態として保存します。 `compare_equations(..., pairs=[(left, right)])` またはCLIの反復 `--pair LEFT RIGHT` で、指定した組の左−右を保存できます。 `pair_ids` と反復 `--pair-id` は指定した式集合の全ペアを作ります。 [二つの明示式を扱う例](../examples/support.py)

通常の `--compare` はSelection比較を保存してから成果物を発行します。代表式の追加解釈も必要なら `--interpretation` を付けます。比較保存後に発行だけが止まったときは、同じrunの `comparison/` を `outputs` に渡し、新しい発行先を指定します。

## 6. グラフと結果を読む

### 6.1 最初に開く場所

`--config --compare` の結果は、指定run内の `outputs/report.html` から読みます。例スクリプトはそれぞれの `--output` または `--run-dir` の規則に従います。HTMLの「問いと答え」で対象と判断できたこと、「対象の式・数量」で元式・係数状態、「条件と単位」で各条件と根拠の範囲、「保存と次の利用」で実際に使える同梱物を確認します。

| 保存物 | 読む内容 |
| --- | --- |
| `report.html` / `README.txt` | 問い、実行・回答状態、対象と説明、必要な資料への入口 |
| `equations.txt` / `tables/equations.csv` | 丸め表示に対応する全精度式、係数情報、元guardと条件 |
| `tables/` / `metadata/tables.json` | 指標、条件、無効理由、観測ID、図の元値と表の対応 |
| `figures/` / `metadata/output_index.json` | 発行した静的画像と対応する図ID・元行・条件・保存ファイル |

出力中の数値が欠けている場合は、未要求、対象外、未確定、無効、失敗のどれに当たるかを条件・理由欄で確認します。元の観測や候補を再計算せず、保存された値からHTML、図、全精度CSVを読めます。主回答、式と条件にはTXTもあります。図専用の点列は完全値CSVを使い、図の条件TXTから対応するCSV、式のIDと記号を確認します。`metadata/tables.json` は表ごとの実ファイルを示します。

### 6.2 個別手法と式の比較

**Method results** では、探索実行・評価条件・適用schemaが同じ候補を一群として読みます。横軸は元入力ASTの複雑度です。Selection誤差との関係、群内のPareto、固定代表を見比べ、例えば数節点小さい式に替えたときの誤差増分を確認できます。図に置けない候補や不適格候補にも台帳の行があります。候補を選ぶと、そのSelection観測対予測と残差に進みます。

保存件数と有限座標を持つ件数を見比べると、候補がParetoに集中した場合と、比較に置ける候補が少ない場合を区別できます。取得範囲は実行時の手法設定に従います。代表的な範囲は、PySRのHall of Fame、ParFamの完了族、TorchSISSOの疎モデル、E2Eの返却式と係数状態、PhySOの複雑度別返却です。保存した座標が重なるときは、同じ位置から各候補を選べます。

**Equation comparison** では固定代表または明示式を比較します。区画とペアを選び、左右の式・係数・条件、共通尺度の観測対予測と残差、同じ観測行での左式−右式の予測差を読みます。監査が保存されていれば区画を切り替え、既露出・履歴不明・未使用の区別も確認します。各式が有限な行数、共同で有限な行数、差が計算できた行数を確認してください。一部に無効行があれば、その理由と比較に使えた行を全値表で読みます。

監査で絶対RMSE上限と対照からの最小改善幅を指定した場合、両方の判定を「固定式の観測監査」で読みます。相対基準には指定領域、対照式、両RMSE、改善幅、閾値、共同有効数が付きます。全値は `tables/audit_prediction_comparison.csv`、領域内の観測IDは `tables/audit_prediction_comparison_cohort.csv` を参照してください。対照に適格代表がいなければ相対基準の未評価理由が残ります。 [NOAAの例](../benchmarks/noaa/README.md)

観測残差は、指定した表示式について予測水準別と公開入力別で読めます。同じレポート内では、散布図、診断、差分図、距離行列、追加解析で同じ保存式に同じ $f_i$ が付きます。ペアや表示する候補を切り替えても番号は固定です。差分図の $f_i-f_j$ は、保存した左の式から右の式を引く向きを示します。HTMLでペアを選ぶと、左右の式、その順に並べた観測対予測と残差、最後に予測差が続きます。画像単体でも、登場する式記号と式をタイトル直下または図の下で確認できます。

長い式は最外演算を残した主式と、その式内だけで使う $s_i$ の定義を続けて表示します。HTMLでは展開した公開座標の式と各部分式の位置も開けます。項を除いた式を表示するときは、保存された元式、計算上の組み立て、除いた符号付き項を図の数式欄から読めます。計算座標の構文位置は明示されます。保存精度の係数と元条件はHTMLの式詳細または `equations.txt` と `tables/equations.csv` にあります。各図の条件TXTにも、式記号・保存ID・公開座標での式が対応しています。

**Cross-method candidate Pareto** は `compare --cross-method-pareto` を指定した場合に開けます。同じ評価・制約条件の保存候補を複数手法にまたがって調べる入口です。異なる条件の候補は別群として読み、各手法の予算と併せて比較してください。図は `figures/comparison/candidates/` に発行します。 [通常CLIでの再比較](../benchmarks/README.md#保存した実行を読む)

指定経路の共通応答と感度は `interpretation` の `ids` と `paths` に宣言します。`paths[].analytic_orders: [1, 2]` は一入力を動かす断面上の解析偏微分で、値・一階・二階のパネルは同じ横軸を使います。`derivative_step` は指定方向の数値微分です。局所指数は公開座標の原点からの入出力差が正の点を使います。`horizontal_scale: "log"` は掃引入力の正の値を対数表示します。灰色はその入力のTrain観測範囲です。候補の最小・最大も調べる場合は `candidate_band: true` を指定し、全対象が有効な点の帯を読みます。 [共通応答・外挿の例](../examples/evaluation_figures.py)

構造ヒートマップは `structure_patterns` の宣言を、保存式の公開座標ASTで照合します。1は一致、0は照合した式に一致なし、空欄は未判定です。予測距離は登録した固定式の同じSelectionの予測を比較し、共通の工学許容幅が保存されていれば、その値で割った無次元RMSを表示します。元のRMSと単位は表に残ります。

`surfaces[].derivatives: [["P"], ["P","T"]]` は指定格子での一階偏微分と混合偏微分です。格子の値、単位、各式の無効点と、同じ格子での式間差を確認できます。偏微分の単位に表示する `Δ(単位)` は、その単位の目盛における差を表します。`distance` の `domains` に経路・格子を指定すると、各域で全式に共通する有効点上の距離を比べられます。`sensitivity_fingerprint` は無次元化した偏微分のRMS、`disagreement` は明示した候補の重み付き予測標準偏差です。距離の支持行と尺度、標準偏差の候補集合と重みを対応表で確認します。 [明示要求の例](../examples/evaluation_figures.py)

軸の値は指定した実単位で評価します。格子と四点差の明細には評価に使った各点の原値・単位、公開単位での表示値、無効理由を保持します。

尤度図は (−2\Delta\log L) と同じ尺度に換算した保存閾値・端点を示します。SobolはStudyの `interpretation.sobol`、式のみの場合は `options.sobol` に、全入力の独立一様分布の範囲と公開単位、標本数、seedを明示します。反復計画に `structure_patterns` を指定したときは、手法ごとの固定代表での一致数と予定run数、失敗・未判定数を確認できます。 [指定格子と局所指数](../examples/evaluation_formula_details.py) [尤度走査](../examples/evaluation_profile.py) [Sobol感度](../examples/sobol.py)

評価指標のriskでは、行・独立群・層など、何に重みを置いたかを確認します。行で平均した誤差と群ごとの平均に等しい重みを置いた誤差では、異なる観測設計を重視します。元の代表規則と用途別の評価を確認してから誤差を比較してください。[比較riskの例](../examples/comparison_risk.py)

### 6.3 再描画

```powershell
py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic outputs results/input-demo/calculation/comparison --output results/input-demo-redraw
```

保存した比較を別の出力先へ発行する手順です。特定候補の詳細を先に表示・発行する場合は、実際の式IDを `--show` に渡します。保存した比較対象と評価値はそのまま使います。ファイルの出力先は手法内診断の `figures/methods/`、固定式比較の `figures/comparison/`、個別式の `figures/equations/`、要求別の `figures/requests/` です。図から対応表へ進むと、軸の量・単位・条件と全行を確認できます。 `--no-figures` で独立PNG/SVGを省き、 `--no-html` も合わせるとTXT/CSVのみをNodeなしで出力できます。

CLIとSDKの読込は各成果物の現行形式に限ります。形式が変わった場合は、元の観測、分割、設定、参照に戻り、必要な計算を現行CLIで実行して新しい出力先へ発行します。完了した `audit` はそのディレクトリを `--audit` に渡します。`choose` に基づく監査の場合は、元の `--decision` も渡します。 `outputs` と `export` は同じ保存済みの判定と観測を使います。比較、Study、決定、監査を再発行先に運ぶ場合は、参照する計算一式の相対配置を保ちます。発行済みの持出しpackageは受取側で単独で使えます。

受取済みpackageを開いて再発行する場合は、校正区間や用途判断もpackageから読みます。元の区間や判断の指定を繰り返さず、表示する対象と新しい出力先を指定します。`outputs` の再発行は閲覧用です。区間を再利用するには元のpackageを開くか、区間を引き継ぐ `export` で新しいpackageを作ります。

保存結果の回答だけを読みたいときは、発行したディレクトリまたは受け取ったpackageを `evidence` で開きます。引数なしの選択では回答名・IDと選べる式、表、図、分析添付の一覧を表示します。次の例の `ANSWER_ID` は一覧から選んだ回答IDです。

```powershell
python -m ml_platform_symbolic evidence received-result
python -m ml_platform_symbolic evidence received-result --answer 'ANSWER_ID'
python -m ml_platform_symbolic evidence received-result --verify-all
```

回答指定には直接の比較相手、式状態、条件、根拠となる保存行、対応図が含まれます。回答から絞り込んだ表の `row_indices` は全表での元の行番号です。明示して `--table` を指定するとその表の全行を読みます。`--subject`、`--figure`、`--attachment` も必要な対象に指定できます。該当するpackageの `execution` には同梱物の実ファイル、操作、入力条件が残ります。保存図は元の点とモデルを返します。

Pythonでは `from ml_platform_symbolic import read_report_evidence` を使います。例えば `read_report_evidence(output, subjects=ids, tables=["pair_metrics"])` で指定した式と完全な比較表を読みます。`answers=[answer_id]` では同じ回答と保存根拠を読みます。`--verify-all` とSDKの `verify_report` は全体のファイル照合です。全件を復元して実行物と回答の対応を点検する場合は `load_result` を使います。HTMLの初期表示は `outputs --show` で指定できます。

名前で指定した回答は参照した行と条件を開きます。図を指定するとその図の全行を読むので、単一回答を指定した場合とは取得範囲が変わります。自己完結HTMLでも回答や図の開閉に応じて同じ根拠を読みます。

追加解析は同じStudyに対して `compare --evaluation` で比較へまとめます。固定済みの比較にその根拠を併記する場合は、 `outputs` の `--supplement` に、この手順で保存した追加比較を指定します。固定監査の図表を発行するときは `outputs` に元の固定比較を、 `--audit` に保存した監査を指定します。 [追加解析の指定](#9-式のみ測定反復の詳細入力) · [保存した監査の発行例](../benchmarks/README.md#保存した実行を読む)

比較や発行で中断した実行は、元launcherの終了を確認してから `resume` へ渡せます。完了している準備・探索・Studyを照合し、未完了の比較や発行を行います。元の実行が `--interpretation` を指定した場合は同じ指定を渡します。既に発行先が使われているときは `--output` に新しい出力先を指定します。

```powershell
py -3.13 scripts/run_linux.py --profile core -- python scripts/container_stage.py resume --run-dir results/my-run
```

同じ準備から別の探索を作る場合は、通常launcherの `--prepared` に準備ディレクトリまたはその `run.json` を渡し、新しい `--run-dir` を指定します。準備が外部出力ルートにある場合は、同じ `--output-root` を指定します。移設するときは準備と、それを参照する計算一式の相対配置を保ってください。

計算ディレクトリを移す場合は、準備結果・探索・Study・追加解析・比較・判断の相対配置を保ちます。保存済みの計算から再発行できます。新しい評価や監査が元観測、別途受け取ったラベル、外部拡張を使う場合は、それぞれの入力も利用できるようにしてください。式だけを別環境で使う手順は[受渡し](#式を渡す新しいcsvで使う)を参照してください。

Studyを移すときは、`study.json`、`evidence.zip`、`request.json`、`resolved.json` を含むディレクトリごと扱います。数量の点値などで `ids` を指定すると、該当式と必要な条件を取り出して評価します。Studyの全候補と参照元を照合するには、準備結果と元の参照元を利用できる状態で `ml_platform_symbolic.equation_evaluation.load_study` を呼びます。発行物の照合には `verify_report` を使います。旧形式からは元の問題設定と観測を使ってStudyを作り直します。

### 6.4 解釈の根拠を選ぶ

固定断面での感度や部分式を読むときは、動かした変数、他の変数の固定値、方向・範囲、使用した式の状態を確認します。例えば差分が安定しないときの空欄は感度がゼロという結果と異なります。ALEなどを要求した場合は、Trainを参照する効果の定義と実際の支持条件を読みます。係数順位やJacobianの局所rankはその式と係数点・観測に結び付き、大域的な識別には追加の条件と根拠が必要です。[固定断面と観測参照の例](../examples/support.py)

最終的な用途判断では、観測誤差の差が許容値に対してどれほど大きいか、より小さな式が同じ要求を満たすか、条件が変わっても同じ判断ができるかを問いに照らして読みます。保存された観測が支える説明は、実際に比較した式と観測の範囲までです。

## 7. 採用・解釈・保存

### 用途と観測監査

用途で必要な性質があればStudy planの `required_answers` を指定します。例えば `{"kind":"rational_interval","request":{"column":"x","unit":"m","interval":[0.5,2],"at":{}}}` は閉区間の定義域、`{"kind":"path_execution","request":{"id":"sweep","at":{"x":0},"direction":{"x":1},"steps":[1,2],"path_unit":"m"}}` は指定した有限点での凍結式の実行可否を求めます。対応する `interpretation` の要求を実行してから比較に添付します。失敗や未実行も同じ回答IDと理由で読み、用途判断が参照した回答は `use_required_answers.csv` で確認できます。

係数を採用する用途では `required_answers[].subject` の既定は `fit` です。`evaluate` の `interval` / `profile` で、推定区間と同じ名前付きfitの回答を保存します。元係数点を確認したい場合は `source` を明示し、上の `interpretation` を使います。閉区間の定義域・単調性を宣言した族全体へ求める場合は `family` を指定できます。適用できる証明と範囲は報告で確認します。

同じ観測元の表を抽出・分割・再発行する場合は、`data.observation_identity` に共通の `namespace` を指定し、元の `sample_id` を維持します。target、独立群、反復地点の列名が変わる場合は同じ `target`・`group`・`site` の安定名も指定します。例えば二つのProblemの地点列が `site` と `site_v2` のときは、それぞれに実列を設定し、両方の `observation_identity` で同じ `site: physical-site` を宣言します。外部監査、校正、被覆監査にも対応する識別宣言を渡します。利用済みの同じ行・列について、宣言された単位から物理的に共通の単位へ換算した有限値が一致すれば、行順や単位表記を変えた表も照合できます。丸め、列の変更、行の抽出がある場合は安定した識別宣言を使います。開封前のFinalは凍結した出典と識別情報で照合し、開封後に実測値で再照合します。行、独立群、物理地点、目的変数の利用履歴は個別に読み、持込み式の探索・選択・再fitや同梱監査の履歴も使います。校正の重複が判明した場合、幅は記述的な結果として読めます。独立校正の用途条件は未達です。 [校正と監査を別観測で行う例](../examples/prediction_intervals.py)

用途へ採用する場合は、目的、範囲、許容値、判断理由を先に指定します。`choose` の `--id` で採用を検討する式、`--audit-id` で監査対象を指定します。採用式を指定せず保留とし、引き続き検討する式を `--retain` で記録できます。予測用途に区間が必要なら、固定した予測器を独立観測で校正してから用途支持を評価します。`finalize` や明示した `audit` は固定式を使い、保存した有効maskと指標を監査に残します。Finalにすでに露出した場合はその履歴を保持し、別の独立観測の支持と区別します。[固定代表の監査手順](../benchmarks/README.md#固定代表の明示監査) [校正と用途判断の完全な例](../examples/prediction_intervals.py)

Finalラベルを後から受け取る場合は固定分割で `split.final_labels` を `deferred` にし、準備CSVのFinalに属するtargetセルを空欄にします。 `sample_id`、入力値、必要な群と層の列は準備時に与えます。式と監査対象を固定してから、 `sample_id` と元のtarget列の2列だけを持つCSVを `audit --final-labels` または予測用途の `finalize --final-labels` に渡します。行順は任意で、凍結したFinalの全IDを一度ずつ指定します。targetは準備CSVと同じ元単位で記載し、実使用したラベル出典と指紋を監査に残します。初回という判定は共有台帳と申告された履歴の範囲に基づきます。

元表にFinalラベルがある通常の固定分割では、準備が元のラベルを文字列として凍結します。入力点検・探索・代表固定では、その値の数値化や域の判定を行いません。固定した式に対する明示監査で初めて数値化・判定します。既露出の出典や利用履歴を持つ結果は、その区分と理由を監査で確認できます。

別の観測表は `audit --external external.json` で指定します。JSONの `table` はそのファイルからの相対パス、`units` は入力とtargetの実単位、`source` は出典です。`history: declared_unseen` を指定して初回扱いになるのは、利用を共有台帳に記録でき、準備済み観測・共有台帳・持ち込んだ式の記録の範囲で重複が見つからない場合です。露出の役割、既存地点での評価、絶対誤差の達成は個別に読みます。 [ラベル後受領と外部監査の例](../examples/audit_reuse.py)

相対RMSE基準を使うには、`compare --by-method` で対照を固定し、対象を絞る `choose --audit-id` には対照と検討式の両方を指定します。開封前に、相対比較で対照と検討式が比較域の全行を共同で予測できるか、絶対基準を指定した予測で有効行があるかを判定します。実行できる用途があれば監査し、他の用途は未評価理由を保存します。全ての指定用途が実行不能なら、目的値を開かずに終了します。 `finalize` では未採点の理由とともに凍結した式を受け取れます。

監査表の `units` には実際に記録した単位を指定します。例えば上端を `1.4 m` とした比較域には、同じ点を `140 cm` で記録した場合も含まれます。単位を換えて再発行するときは同じ行IDを維持します。値を丸め直した表や、行を抽出・改名した表の対応には共通の観測名前空間を使います。 [外部監査と境界点の例](../examples/audit_reuse.py)

陰関係の元残差を調べる場合は、比較の `residual` 式状態のIDを `choose --audit-id` で指定します。予測基準付きの監査でも、この残差を明示的に指定し、入力が凍結条件を満たす行があれば、観測目的値を使って監査できます。残差は元の尺度・有効行・条件で読みます。残差は観測点での元関係の適合を示します。予測精度には予測枝と別の評価結果が必要です。閾値を指定しない記述的な監査では、保存対象に対する観測比較と無効行を確認できます。

### 数量の点値と条件付き区間

**数量Q** は「どの量を求めるか」の定義です。 `expression`、 `prediction_at`、 `derivative_at`、 `limit_at` のいずれかで元式に対応付け、単位を宣言します。観測を使ったStudyでは `evaluate_equations(study, request, run_dir=...)` に `kind: quantity` を渡し、式のみなら `analyze_formula` の `options.quantities` を使います。例えば、全入力が `x` 一列で、点値の単位が無次元の場合のStudy要求です。

```json
{
  "kind": "quantity",
  "quantities": {
    "response_at_one": {"unit": "1", "definition": {"prediction_at": {"x": 1}}}
  }
}
```

Qは元の機能的定義と、ある式で使った計算用表現を合わせて読みます。値のない係数があれば、不足係数と記号関係を確認します。異なる式の同じ物理量を比べる場合は、共通の単位・意味と `definitions: {保存subjectID: 定義}` を明示してください。例えば `a*x/(b+x)` と別の飽和式を比べるなら、両式での飽和値をどう求めるかを対応させます。係数名だけの一致では物理量を特定できません。

数量比較は、左右の保存単位と値・差の意味を個別に示します。応答値・微分・極限の比較は公開入力を同じ単位へ換算して、点や方向と数量の種類を照合します。別の互換単位を使う定義では `input_units` に全入力列の単位を明示します。既定はStudyの公開単位です。別式で同じ物理量を別の式から求めるときは、両式の定義を明示します。条件が揃わない比較では、各側の値、単位、比較を保留した理由を確認します。

区間を求めるには、同じQに対して、別の明示requestに観測モデル、水準、推論scope、必要な探索範囲を宣言します。例えば `kind: interval`、 `method: profile` で既知の観測誤差を条件とする区間を調べます。入力を固定した観測モデルと、入力にも誤差を置く潜在関係モデルを区別します。 `local_numerical` は局所の数値的範囲、 `full_parameter_domain` は宣言した係数可行集合全体に対する要求です。応答曲線や数量区間では、回答が使ったTrain基準fitのQ点値、同じfitに結び付く受理済み端点、測定仮定と失敗・未確定理由を確認します。元の要求対象と解析内fitは別の係数状態です。区間を持ち出す場合は、実際に使いたい状態を対象一覧から指定します。[推論条件と端点の仕様](developer_spec.md#35-条件付き尤度と端点の根拠)

区間に関する問いは既存Studyへの追加requestとして保存できます。用途判断に数量の幅を使う場合は、Study作成時に `purpose: parameter_interpretation`、量と推論条件・許容幅を含む `quantity_tolerances`、式と推定用観測を確定した根拠 `coefficient_inference` を指定します。`basis: prespecified` は観測の使用前に固定した持込み式に使い、`reason` に固定した根拠を書きます。

係数を用途に使うときは、同じfitの区間幅、必須回答、宣言した観測誤差との残差の整合性を読みます。整合性の事前水準は `coefficient_inference.compatibility_level` で設定でき、既定は0.95です。精度が十分でも、観測模型と整合しない場合や根拠を確定できない場合は、採用を保留します。数値結果と保留理由は報告に残ります。

観測から選んだ式では、元Studyの選択を終えて対象の式を一つ持ち出し、別の観測を使うStudyの `sources` にその実行式ファイルを `bundle` で指定します。`coefficient_inference` に `basis: independent` と `reason` を指定し、どちらの観測にも同じ安定した `data.observation_identity.namespace` とIDの意味を使います。試料群や反復地点を共有する測定は、対応する識別子を保持します。推定用のTrainで固定した構造の係数を求め、元の選択で実際に使った観測との重複、推定計画の保存状況、指定した区間の支持と幅を確認した上で `choose` と `finalize` に進みます。観測の独立性と誤差模型には実験計画上の根拠が必要です。 [別観測で係数推定から採用まで通す例](../examples/coefficient_inference.py)

根拠が未確定でも点推定や局所的な尤度曲線を調べられます。反復測定から測定誤差を得る現行のEIV bootstrapは、計算に成功した再標本と数値分位点を保存します。適用条件を確認できる統計的な幅が得られるまで、係数の精度による採否は保留します。複数の係数について個別に得た区間は、同時の可行集合や予測区間とは別です。

二式が同じ観測に照らして推定したQの差は `kind: quantity_difference` で調べます。`pair` は左・右の保存IDです。共通の `quantities`、独立標本の単位 `sampling_unit`、仮定 `assumptions`、`draws`・`seed`・`confidence_level` を指定します。各回で同じTrain行、または同じTrain群を両式に使い、構造と式族の条件を保って係数を推定します。差は左−右です。区間は宣言した水準に対応する両側の経験分位点を使い、この手順と仮定に条件付きです。応答条件が最適化に作用する場合、現行の百分位区間を保留し、可行な基準fitの点値と再標本化の記録を残します。 [対応群を使う数量差と二式の受渡し](../examples/paired_quantity.py)

上の数量差や共同fitは、元の式と可行条件を保って独立な係数の組合せへ縮約できる場合、その組合せを推定できます。例えば `(a*b)*x+(b*a)+d` は、候補式の両箇所の積を同じ係数組合せとして扱います。宣言量の `a*b` と `b*a` も同じ条件で比較できます。等価性には元の式と数量の演算条件を含めます。保存式に代表係数点を使う場合も、個々の `a,b` の値は推定された数量と区別されます。群別fitでは群の予測式と、推定された組合せ・単なる代表係数を併記します。 [数量差と受渡しの例](../examples/paired_quantity.py)

### 複数実験に共通する式をfitする

`evaluate` の `kind: group_fit` では、`id` に明示式の保存IDを、`shared_parameters` と `group_parameters` に自由係数名を指定します。例えば同じ傾き `a` と実験別切片 `b` なら、`a*x+b` に対して `["a"]` と `["b"]` を渡します。群はProblemの `split.group_column` で定め、各係数を一度ずつ割り当てます。全Train群を一つの最小二乗問題でfitし、群別の観測・予測と共有係数を同じ結果で読みます。

持ち出した群別Predictionには、元の入力列に加えて、凍結した実験ラベルの列が必要です。同じラベルが同じ実験を示す入力に使います。別の群、未登録の群、空欄は行の無効理由に残ります。hard条件の下でTrain観測から係数を局所的に分離できるかを調べます。soft罰則により解が定まる場合でも、観測が係数を分離できると確認できなければ、群別実行物の提供を保留します。共同fitの例は、元の条件 `f(100 cm, 0) = 2000 mm` に従って共有傾きを2とし、実験別係数をTrainから求めます。 [共同fitから既知群の実行まで](../examples/group_fit.py)

### 式を渡す、新しいCSVで使う

通常の `export_outputs` は、保存された回答を読む資料を発行します。式を実行物として一緒に渡す場合は、 `export_result(source, subjects={受取名: 保存ID}, run_dir=...)` を使います。比較の相手や未採用式も明示して含められます。対象により、数値Prediction、未値の式宣言、関係残差、数値非受理の原記録のどれが含まれるかが異なります。校正済み区間を同梱する場合は、同じ対象と校正の記録を指定します。同梱と用途採用はそれぞれの記録で確認します。

大きな根拠は最大4,000,000 byteのブロックで保存し、対象ごとに読み込めます。自己完結HTMLと全精度CSVは100 MBを超える根拠も発行できます。索引や区間の校正・履歴メタデータは一ファイル100,000,000 byte、数値Prediction・式宣言・関係残差は一ファイル20,000,000 byteの読込上限があります。閲覧対象や同梱する実行物を絞っても、保存された回答と全値表は保持します。 [持出し上限と残件](analysis_design.md#利用に影響する未解決事項)

受取側はHTMLまたは `README.txt` の「保存と次の利用」にある実ファイル、受取名、必要な列・単位・拡張を確認します。 `load_result` はパッケージ全体を読み、操作に対応した保存物へ進みます。点予測は、保存された対象、新CSV、対応する実行環境を用意して実行します。次の例で `handoff` は受け取ったディレクトリ、 `model_a` は同梱された受取名、 `input-units.json` は新CSVの入力列名から実測単位への対応です。個別のPredictionファイルを使うときはそのファイルを入力にし、 `--subject` を省きます。

推定をやり直す場合は、その解析の元入力式をすべて選んで同梱します。受取先の問題設定と `load_result(...)["sources"]` からStudyを作り、`request_templates` の該当要求を `evaluate_equations` へ渡します。二式の数量差は元の左右順、共同fitは元式と共有・群別係数の区分を引き継ぎます。対象が不足するときは `unavailable_requests` に理由が残ります。登録した拡張評価器では共通の対象IDを引き継ぎます。拡張固有の公開入力の意味は、その評価器で確認してください。

共同fitと数量差の依頼には、発行元で使ったTrainの重み付け `fit_risk` が含まれます。受取側のStudyに同じ値を設定すると、その重みで再実行できます。Study側と依頼側で値が異なる場合は実行前に知らせます。重みを変えて解析する場合は、受取Studyと依頼の `fit_risk` に選んだ値を明示します。

経路や断面を再実行するときは、同梱された元の座標、単位、方向、解決済みの条件が使われます。受取側のCSVが別の単位でも、互換な座標では同じ物理条件になります。追加解析にだけ拡張が必要な場合はREADMEに実装と版が示されます。受取側でその拡張を明示登録して再実行します。校正を含む固定比較と追加解析を同梱するには、`export` に `--decision`、`--interval`、`--supplement` をまとめて指定します。

配布物の一つの式で数量や数学解析を実行する場合は、`formula` の計画に `"source": {"package": "handoff", "subject": "model_a"}` とその操作の `options` を指定できます。数量の案内は、元の分析と同梱対象の組を指します。同名数量が複数あっても、各案内にある定義、単位、式状態を使います。配布物すべての検証は `load_result` で行います。

```powershell
python -m ml_platform_symbolic predict handoff --subject model_a --data new-input.csv --units input-units.json --run-dir predictions
```

受取側で初めて使う単位を追加するときは `--unit-definitions new-units.json` を付けます。このファイルには、上の `unit_definitions` と同じ定義の配列を入れます。`--units` で新CSVの実単位を指定し、既存の凍結単位を `reference` として参照できます。追加定義はその計算にだけ作用し、実使用した定義は `prediction_info.json` に保存されます。受取物に既に含まれる記号を使う計算では、定義ファイルの指定を省けます。

追加の文字列IDを保持する場合は `--id-column` を指定します。 `sample_id` が存在すれば自動で保持します。点予測、明示ペアの第2点−第1点、関係残差、凍結済み観測区間は操作ごとに必要なデータが異なります。元観測、資産、拡張コードを入手する必要があるのは、選んだ操作がそれらを要求する場合です。新CSVでの計算には公開の `predict_csv` とCLIが同じ読込・実行経路を使います。[元式と比較式を同梱して実行する例](../examples/formula.py)

新しい結果は `README.txt`、 `inputs.csv`、 `predictions.csv`、 `prediction_info.json` を組で渡します。使った入力列と実単位、行対応、式・係数状態、元保存物の参照を値とともに確認できます。無効な行も理由付きで残ります。 `valid` は凍結した式・条件によるその行の有限実行を表します。新しい入力での精度・被覆・用途適合を判断するには、その観測での別の根拠が必要です。

CSVの数値として読めないセルは、その行の予測を無効として元入力と理由を残します。重複した見出し、必須列の欠落、列数が合わない行など、表全体を受理できない場合は処理が止まります。

予測出力の入力指紋は実際に読み取ったCSVに対応します。CSVの構造は全列で確認し、出力の `inputs.csv` には操作で使った値と指定した識別列を保存します。配布された数量を同じ式状態で再計算する場合は、通常の回答に添えた操作を使います。元の値・単位・数量種別を確認でき、式を同梱していない場合は持出しの可否と理由を表示します。

## 8. 困ったときと確認範囲

まずrunの実行記録と保存条件を確認します。通常の任意コマンドの記録は `results/executions/<日時-ID>/container_execution.json` にあります。 `--run-dir` を指定すると記録先を変えられます。例スクリプト自身の出力先は、例の引数で指定します。

| 状態 | 確認するもの |
| --- | --- |
| `blocked` / `not_started` | 共通入力、選んだ手法、単位・既知式・応答条件の併用、必要資産。静的に止まった理由 |
| source・実行環境の不一致 | runに記録されたペイロードと固定profile。使うprofileを `--build` で更新して新しいrunを開始 |
| timeout / OOM / `partial` | 上限、終了理由、回収できた完了候補。探索の完走と保存の成否 |
| 候補なし・適格代表なし | 各候補の拒否理由、要求、元の式と単位、使用できた行 |
| 保存失敗 | hostとguestの空き、最後の正常保存、出力先の状態。出力名が新規かを確認 |
| 図や答えが欠けている | 元の保存値、対象・条件・理由、選んだ出力オプション |

通常の上限はCPU 4、メモリ10gです。必要に応じて `--memory` を指定し、上限到達時の実績を記録します。出力を外部の専用ディレクトリに置く場合は、 `--output-root` にホスト側絶対パスを指定します。その場合の相対 `--run-dir` は外部root基準、Docker内の出力rootは `/run-output` です。入力はプロジェクト側に置きます。容量検査の `--storage-reserve` と `--storage-check-root` は、計算予算と別の指定です。Linux側の一時領域とDocker/WSLの物理格納先は個別に確認します。

保存形式は現行writerの形式に揃えます。形式変更後は元の入力と条件から新規実行します。公開入力にはCSVの単位を `data.units` で指定し、式のみを明示する場合は `schema` に座標を記述します。保存済みの式や結果を参照するときは、作成版とそのペイロード、使用した観測の出典・分割を区別してください。確認の範囲は[実行と検証の記録](validation.md)、外部adapter・evaluator・domainの準備と指定は[拡張例](../examples/extensions/README.md)を参照してください。

`outputs` は空きの新しい結果ディレクトリへ一括発行します。計算と同じ作業ルートの下に `calculation/` と `outputs/` を分けて置けます。`evaluate` が実行障害になった場合は終了コードが非0になり、保存できた結果のパスと失敗理由が返ります。正常に解析を終えた問いの「未確定」は、結果の回答状態から読みます。

## 9. 式のみ・測定・反復の詳細入力

### 9.1 観測なしの数学的性質と数量

```powershell
py -3.13 scripts/run_linux.py --profile core -- python examples/formula.py --run-dir results/formula-example
```

この例の最初の報告 `outputs/report.html` は、 `(x*x-1)/(x-1)` と `x+1` を比較します。 `x=1` の穴を含む比較域では、両式が定義される点での一致と、域全体での代替可否が異なります。元式を約分して得た実行式も、元guardを持つ派生候補として識別します。別の `observed-comparison/output/report.html` では、構成した観測の `x=-1,0,1` で一致する `x` と `x³` が、 `x=1/2` では3/8異なることを、同じ対象の数学比較と対応させます。[例の全入力と出力](../examples/formula.py)

自分の式を使うときは、 `analyze_formula` またはCLIの `formula FORMULA_PLAN.json --run-dir NEW_RUN` に、 `schema`、元式 `expression`、 `parameters`、解析の `options` を渡します。変数と出力の単位・適用域、固定／自由／共有係数、必要なら値・境界・guardを指定します。式は作業座標の単位で表し、解析の点や比較域は公開列名と公開単位で指定します。値のない係数も宣言でき、明示bindで値と適格性を確認した状態は別の対象として保存できます。

式のみで独自単位を使うときは `schema.unit_definitions` に、観測設定と同じ定義の配列を指定します。Studyにだけ登場する独自単位は、定義をProblemに置いてStudy planと一緒に準備すると使用ラベルを凍結できます。外部辞書の近似尺度に依存する比較では、有限点の数値比較に使った尺度と、未確定の実数上の命題を個別に確認できます。

数値非受理のnative返却を考察する場合は、現行Studyと実際の `@native_output` IDを使います。保存した原式・入力条件から数学宣言を作れるかを確認し、元の数値検査と数学解析の状態は別に読みます。[返却原式を読む例](../examples/native_interpretation.py)

符号・単調性・値域・定義可能性を調べるときは、保存係数点か、宣言した係数族全体かを `options.properties` で指定します。元の宣言域が異なる二式では、両元適用域内に比較域Dを指定し、共通実定義域での一致とD全域での代替可否を読みます。未確定の場合は、証明できなかった前提と範囲を確認します。反証を読むときは、反例が元の領域と可行係数条件に属するかを確認してください。

二式の `compare` でも `coefficients: "fixed"` または `"family"` を明示できます。族を指定すれば、保存された自由係数値が異なっていても宣言族を比較します。有限点比較の `tolerance.unit` は相対許容の基準座標です。絶対温度に対する割合なら `K` を指定すると、公開表示を `degC` に換えても合否は変わりません。再パラメータ化の実行物は元の適用域で新しいguardが保たれることを確認できた場合に発行します。

同じ入力列・出力量・数量roleで単位だけが異なる場合、比較側が根拠に用いた変換と両式の元単位を確認できます。同じ凍結領域の厳密なアフィン条件も、対応範囲では実数比較に使います。観測比較の共有probeに有限実行の差があれば、その作業座標と両式の有効性を保存します。公開点から同じ作業座標に戻らない場合は、近似座標と理由が表示されます。

持込み式と同時に元のProblemへ明示したhard探索応答は、式に結び付いた前提として受渡し後も残ります。別のStudyで加えた応答条件は、成果物の条件表に由来と適用段階が表示されます。

Studyに保存した固定有理式を閉区間で検査するには、次の形のJSONを `evaluate STUDY --request request.json --run-dir NEW_RUN` に渡します。式IDは実際の保存IDで置き換えます。この例は入力が無次元の `x` 一列で、閉区間全体を適用域に含む場合です。他の入力がある場合は `at` に各列の固定値を公開単位で指定します。出力では元guardと分母の非零、要求した場合の弱単調性を確認します。[連続区間の根拠と適用範囲](developer_spec.md#固定式の閉区間を検査する)

```json
{
  "kind": "interpretation",
  "ids": ["保存した式ID"],
  "rational_interval": {"column": "x", "unit": "1", "interval": [-0.5, 0.5], "monotonicity": "nondecreasing"}
}
```

初期勾配は `derivative_at`、飽和値などの有限片側極限は `limit_at` で指定します。例えば `x` が唯一の入力で `x≥0` の場合、勾配は `{"derivative_at":{"column":"x","point":{"x":0},"side":"right"}}`、正の無限大への極限は `{"limit_at":{"column":"x","point":{"x":"inf"},"side":"left"}}` です。複数入力なら他の列も固定します。元点が有効であることを要する微分と、穴へ近づく極限では定義条件が異なります。微分の単位は出力差／入力差、極限値は元の出力の単位です。

例えば `(a*a+b*b)*x` で `a*a+b*b=1` を宣言すると、傾きはその係数族で常に1です。未値のa,bを観測から識別したという結果とは区別し、保存点の値、族全体の一定性、観測による推定をそれぞれ確認します。変形式を数値利用する場合は、元式との実数関係、有限精度の値、有効mask、実際に保存されたPredictionを確認します。

### 9.2 測定誤差と次の測定

```powershell
py -3.13 scripts/run_linux.py --profile core -- python examples/measurement_errors.py --run-dir results/eiv-known
py -3.13 scripts/run_linux.py --profile core -- python examples/measurement_errors.py --estimate-errors --run-dir results/eiv-estimated
```

この例は、入力と目的値に測定誤差がある場合に、潜在量を含めて係数を推定するGaussian EIVを扱います。測定列・単位・行内共分散を明示します。既知共分散を与える問いと、反復測定から共分散を推定する問いは分けます。推定時は、同じsiteで潜在条件を共有し、同じerror groupで誤差構造を共有するという前提を確認します。点予測への入力誤差の伝播、係数の推定、構造探索の反復には別々の証拠が必要です。[測定列・誤差・候補の完全な設定](../examples/measurement_errors.py)

既知共分散EIVのプロファイルは、可行な基準fitと同じ尤度から `ΔNLL` の局所的な交差を報告します。有限標本の信頼集合は、独立した一入力の直線観測、既知で行に共通の共分散、傾きまたは傾きと一対一のアフィン数量に対応します。fitで使った係数上下限、対応する有限点のhard応答とtarget支持域から可行域を求め、その域で元の数量が定義されることを確認してから写します。例えば `y=a*x` に `y(2.8)≥9` を課したfitでは、可行な `a` は `9/2.8` 以上で、`a−3` を引数とする対数もその域で定義されます。可行域内に数量の定義域の穴がある場合は、その数量の区間を保留します。

通常の区間表には、基準fit、局所尤度差の交差、信頼集合の成分と可行域を保存します。共通部分が空の場合は、観測とhard条件を満たす集合がその信頼水準では空であることを示します。条件の射影や元の数量の定義域が未確定の場合、または基準fit・有限端点を元の式で数値確認できない場合は、信頼水準の幅による採否を保留します。一般の非線形EIVでも、保存済みの基準点と検証した局所交差を参照できます。 [EIVの実行例](../examples/measurement_errors.py)

既知の独立なx/y誤差を使う直線Demingでは、傾きの信頼集合をGaussian EIVと同じ固定傾きの検定から求めます。局所尤度交差は数値の根拠として別に読みます。推定用途の幅条件は統計的な支持と対応する集合の形を照合します。区間の基準fitに添う診断表は、原表の使用値・計算座標・同じ行の予測・残差を対応づけます。

既知共分散の区間では係数と `x=1` の潜在応答を比較します。profileの `range` と任意の `step` は知りたい数量の単位で指定します。例えば `response80` は `a+b` を `range: [2.7, 3.3]`、`step: 0.05` で調べます。同じ保存曲線点を端点の探索にも使います。`profile-output/report.html` で基準fit・左右端・最大未評価幅を読みます。最大未評価幅は基準から各端までの試行点の間隔です。未評価部分の連結性や大域最適性には別の根拠が要ります。

次の測定を選ぶ問いでは、実観測に基づくfitに加え、有限個の仮想測定の点、測る列、共分散、単位、費用を宣言します。競合式の再fitによる差と、特定の係数・数量の局所情報や分散proxyを、同じ元fitと仮想条件の組で読みます。これらの指標が答えるのは宣言した設計での条件付き比較です。選択理由を付けて保存する測定計画には、候補と前提が残ります。実際に測定した場合の結果は、その測定記録から判断します。

### 9.3 構造の反復

```powershell
py -3.13 scripts/run_linux.py --profile core -- python examples/stability.py --run-dir results/stability-input
py -3.13 scripts/run_stability.py --prepared results/stability-input/parent --plan results/stability-input/stability-plan.json --run-dir results/stability-run
```

一行目で親問題と反復計画を作り、二行目はホストから通常launcherで子実験を実行します。Trainの行・独立群の再標本化と探索seedは独立の軸として読み、どの設定と観測で同じ構造が出たかを確認します。子実験は元のSelectionを使い、Finalにはアクセスしません。出現率は指定した反復条件での頻度です。構造の真偽や将来観測の区間には、それぞれの根拠を確認します。[反復計画例](../examples/stability.py)

### 9.4 将来観測の予測区間

```powershell
py -3.13 scripts/run_linux.py --profile core -- python examples/prediction_intervals.py --output results/prediction-intervals
```

この例では固定した予測器を独立した40群で校正し、別の40群で被覆を監査します。各群は3観測です。区間を表す条件は、校正の独立単位・交換可能性・水準・対象式から確認します。行の被覆率と群全体の同時被覆率では分母が異なります。層・領域の内訳は、観測数、無効行、幅、被覆と一緒に読む診断です。元のFinalの露出、独立の校正、別の監査はそれぞれ保存証拠で区別します。 [予測区間例の観測条件](../examples/prediction_intervals.py)

Studyに独立群または反復測定サイトがある場合は、校正計画の `group_column` にその独立単位を指定します。既知サイトを区画間で共有する設計では、独立した新サイトの予測区間には別の校正設計が必要です。校正に必要な有効単位数が不足した場合や式を実行できない行があった場合は、校正の状態と理由および観測・有効性の記録を確認します。

同じseedの合成観測は共有台帳で照合されます。独立校正に必要な支持が得られない実行では、採用を保留し、Finalを開かずに記述的な区間と被覆監査を発行します。別の合成系列を生成する場合は `--seed` を指定します。

観測targetの受理は、元の観測定義と指定単位で決まります。元の観測域を外れた行がある校正は保留されます。被覆監査は無効な元行と理由、対象全体の分母を保存します。実行できた行の記述と全対象の被覆を区別して読みます。EIVを宣言した場合は、潜在量の範囲と誤差を含む実測値の受理を分けます。

区間を持ち出すときは、保存した校正を `--interval`、同じ校正で行った被覆監査の `coverage.json` を `--coverage` に指定します。単体で渡す場合は、`interval.json`、`prediction.json`、`coverage_observations.json` が揃った `interval` ディレクトリを渡します。履歴は監査を同梱しない場合も明示されます。追加の被覆監査は `interval-audit` の `--run-dir` に新しいディレクトリを指定すると、その中に `coverage.json` を保存します。

```powershell
$calculation = 'results/prediction-intervals/calculation'
py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic export "$calculation/comparison" --decision "$calculation/use" --interval "$calculation/interval" --coverage "$calculation/interval-audit/coverage.json" --run-dir results/prediction-interval-handoff
```

Final監査も発行され、その監査を一緒に渡す場合は `--audit "$calculation/final"` を追加します。

新しい観測CSVには `sample_id`、式の入力列、観測target列と、群で校正した場合は同じ名前の群列を指定します。`audit-options.json` には必要に応じて測定単位 `units`、観測の識別宣言 `observation_identity`、層と領域の `conditions` を記載します。

```powershell
py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic interval-audit results/prediction-interval-handoff/interval --data new-observations.csv --options audit-options.json --run-dir results/new-coverage
```

新CSVの区間を計算するときは、例の `calculation/interval` ディレクトリを `predict_csv` またはCLIの `predict` に渡します。結果packageを渡す場合は、区間が実際に同梱されていることを確認し、`interval=True` または `--interval` で区間を選びます。例の必要入力は `length_cm` 列で、測った単位を指定します。出力の4ファイルと校正参照は[新CSVの保存手順](#7-採用解釈保存)と同じです。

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
.venv/bin/python examples/basic.py --output results/basic
```

実行前に `MANIFEST.json`、 `RELEASE_STATUS.json`、 `NOTICES`、 `THIRD_PARTY.json` で配布物の状態と条件を確認します。主5手法のnativeライブラリ、Julia、GPU環境、チェックポイントは必要に応じてsource側で準備します。
