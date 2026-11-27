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

`results/basic/report.html` を開くと、合成観測に対するmean、linear、dictionaryの候補とSelection比較を読めます。計算記録は `results/basic/calculation/` にあります。使った条件と結果の保存までを確認する例です。再実行時は新しい出力名を使います。[例の一覧](../examples/README.md)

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

標準の固定分割では `split.file` に `sample_id,partition` のCSVを指定し、観測IDを過不足なく一度ずつ割り当てます。 `evaluation.mode` が `holdout` の場合は空でない `train`、 `selection`、 `final` が必要です。内部Finalを持たない `exploratory` は `train` と `selection` を使います。 `split.group_column` を指定する場合、同じ実験・個体・設計などの群を複数区画に分けません。群から分割を生成する場合、 `valid_size` はholdoutの全群に対するFinalの割合、 `selection_size` はFinalを除いた群に対するSelectionの割合です。行数は群の大きさと切上げに左右されます。

### 3.3 条件の範囲を読む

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

### 4.3 単位・既知式・応答条件

| 設定 | 指定する意味 |
| --- | --- |
| `requirements.allowed_operators` / `allowed_variables` | 許す演算と元の入力列。手法と座標変換の組合せに応じて事前検査を受ける |
| `requirements.max_nodes` | 元入力座標に展開した式のASTノード上限。手法固有のtoken数や作業式の節点数は別に読む |
| `requirements.require_units` / `unit_search` | 前者は共通評価で単位適格を要求し、後者は探索段階にも単位を使う必須要求 |
| `requirements.fixed_constants` / `equation_template` | 固定値と単位、既知外枠、未知関数、固定・自由・共有係数 |
| `requirements.required_responses` | 明示した点での値の範囲、指定方向・尺度で計算する有限差分など |

単位適格には次元、尺度、絶対値か差分かという数量の意味が関係します。単位不明や意味が確定しない式はその状態を保持します。 `unit_search` や応答条件について、目的に必要な段階へ伝わる手法を選んでください。未対応の組合せは事前確認で理由を示します。係数に単位の候補がある場合、宣言済みの単位と式から一意に導かれる単位を結果で区別します。

完全に形が既知で係数だけ未知なら、空のslotsを持つ `equation_template` と `known_form` を使います。形の一部を探索する場合は、その関数をslotで宣言します。templateは作業座標の `x0,x1,...` 順で記述します。同名slotの複数の呼出しは同じ関数と係数を共有し、学習・評価は元の観測値に対する全体予測で行います。未知slotを含むtemplateへの明示guardは現時点では事前確認で拒否されます。完全既知templateのguardと、演算自体の定義域は保持されます。手法ごとの外枠、係数境界・共有の対応は仕様を確認してください。[既知外枠の完全な例](../examples/partial_equations.py) [手法別の対応](developer_spec.md#4-5手法の原理と接続)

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

## 5. 探索と比較を実行する

同梱の入力から、通常launcherの準備、探索、比較を一度つなげられます。今回の確認ではlinearの候補が保存され、要求した単位適格が未確定のためSelection代表はありませんでした。候補表の判定と理由を確認する例として使えます。固定代表の比較を読む場合は[最小実行の合成例](#2-導入と最小実行)を使います。[実行と検証の記録](validation.md)

```powershell
py -3.13 scripts/run_linux.py --config examples/input/input_demo.json --run-dir results/input-demo/calculation --compare
```

自分の問題では `--config` に完全な問題設定を渡し、新しい `--run-dir` を使います。 `--compare` を付けると、適格かつ有限なSelection RMSEが最小の候補を手法・seedごとに代表として固定し、同点はID順で決めます。手法ごとの失敗を記録して続行できるかは `search.allow_partial_engines` を確認してください。探索までで止める場合は `--compare` を省略します。標準の比較はSelectionまでです。

同じ設定と観測で、順序付きの観測ペア、領域、固定断面、用途の許容値などを宣言する場合は、 `--compare --study-plan plan.json` を指定します。断面を計算する場合は変える列とその値、他の列の固定値を公開単位で与えます。実際の観測同士の差と、仮想の断面上でのモデル同士の差を読み分けます。観測ペアの指定例は応答のPython例にもあります。[応答・観測差の例](../examples/response.py) [実データと監査の実行](../benchmarks/README.md)

持込み式を調べるには、 `create_study` に観測と分割、 `sources` の `manual` 宣言、比較の条件を渡します。保存係数の式をそのまま比べる場合は式のIDを使い、係数を改めて推定する場合は明示fitを行って別の状態として保存します。 `compare_equations` の `pair_ids` またはCLIの反復 `--pair-id` で、比較する式を選べます。[二つの明示式を扱う例](../examples/support.py)

## 6. グラフと結果を読む

### 6.1 最初に開く場所

`--config --compare` の結果は、指定run内の `outputs/report.html` から読みます。例スクリプトはそれぞれの `--output` または `--run-dir` の規則に従います。HTMLの「問いと答え」で対象と判断できたこと、「対象の式・数量」で元式・係数状態、「条件と単位」で各条件と根拠の範囲、「保存と次の利用」で実際に使える同梱物を確認します。

| 保存物 | 読む内容 |
| --- | --- |
| `report.html` / `README.txt` | 問い、実行・回答状態、対象と説明、必要な資料への入口 |
| `equations.txt` / `tables/equations.csv` | 丸め表示に対応する全精度式、係数情報、元guardと条件 |
| `tables/` / `metadata/tables.json` | 指標、条件、無効理由、観測ID、図の元値と表の対応 |
| `figures/` / `metadata/output_index.json` | 発行した静的画像と対応する図ID・元行・条件・保存ファイル |

出力中の数値が欠けている場合は、未要求、対象外、未確定、無効、失敗のどれに当たるかを条件・理由欄で確認します。元の観測や候補を再計算せず、保存された値からHTML、図、全精度TXT/CSVを読めます。

### 6.2 個別手法と式の比較

**Method results** では、手法・seed・評価条件・適用schemaが同じ候補を一群として読みます。横軸は元入力ASTの複雑度です。Selection誤差との関係、群内のPareto、固定代表を見比べ、例えば数節点小さい式に替えたときの誤差増分を確認できます。図に置けない候補や不適格候補にも台帳の行があります。候補を選ぶと、そのSelection観測対予測と残差に進みます。

保存件数と有限座標を持つ件数を見比べると、候補がParetoに集中した場合と、比較に置ける候補が少ない場合を区別できます。取得範囲は実行時の手法設定に従います。代表的な範囲は、PySRのHall of Fame、ParFamの完了族、TorchSISSOの疎モデル、E2Eの返却式と係数状態、PhySOの複雑度別返却です。保存した座標が重なるときは、同じ位置から各候補を選べます。

**Equation comparison** では固定代表または明示式を比較します。区画とペアを選び、左右の式・係数・条件、共通尺度の観測対予測と残差、同じ観測行での左式−右式の予測差を読みます。監査が保存されていれば区画を切り替え、既露出・履歴不明・未使用の区別も確認します。各式が有限な行数、共同で有限な行数、差が計算できた行数を確認してください。一部に無効行があれば、その理由と比較に使えた行を全値表で読みます。

観測残差は、指定した表示式について予測水準別と公開入力別で読めます。同じレポート内では、散布図、診断、差分図、距離行列、追加解析で同じ保存式に同じ $f_i$ が付きます。ペアや表示する候補を切り替えても番号は固定です。差分図の $f_i-f_j$ は、保存した左の式から右の式を引く向きを示します。HTMLでペアを選ぶと、左右の式、その順に並べた観測対予測と残差、最後に予測差が続きます。画像単体でも、登場する式記号と式をタイトル直下または図の下で確認できます。

長い式は最外演算を残した主式と、その式内だけで使う $s_i$ の定義を続けて表示します。HTMLでは展開した公開座標の式と各部分式の位置も開けます。項を除いた式を表示するときは、保存された元式、計算上の組み立て、除いた符号付き項を図の数式欄から読めます。計算座標の構文位置は明示されます。保存精度の係数と元条件はHTMLの式詳細または `equations.txt` と `tables/equations.csv` にあります。各図の条件TXTにも、式記号・保存ID・公開座標での式が対応しています。

**Cross-method candidate Pareto** は `compare --cross-method-pareto` を指定した場合に開けます。同じ評価・制約条件の保存候補を複数手法にまたがって調べる入口です。異なる条件の候補は別群として読み、各手法の予算と併せて比較してください。図は `figures/comparison/candidates/` に発行します。 [通常CLIでの再比較](../benchmarks/README.md#保存した実行を読む)

指定経路の共通応答と感度は `interpretation` の `ids` と `paths` に宣言します。`paths[].analytic_orders: [1, 2]` は一入力を動かす断面上の解析偏微分で、値・一階・二階のパネルは同じ横軸を使います。`derivative_step` は指定方向の数値微分です。局所指数は公開座標の原点からの入出力差が正の点を使います。`horizontal_scale: "log"` は掃引入力の正の値を対数表示します。灰色はその入力のTrain観測範囲です。候補の最小・最大も調べる場合は `candidate_band: true` を指定し、全対象が有効な点の帯を読みます。 [共通応答・外挿の例](../examples/evaluation_figures.py)

構造ヒートマップは `structure_patterns` の宣言を、保存式の公開座標ASTで照合します。1は一致、0は照合した式に一致なし、空欄は未判定です。予測距離は登録した固定式の同じSelectionの予測を比較し、共通の工学許容幅が保存されていれば、その値で割った無次元RMSを表示します。元のRMSと単位は表に残ります。

`surfaces[].derivatives: [["P"], ["P","T"]]` は指定格子での一階偏微分と混合偏微分です。格子の値、単位、各式の無効点と、同じ格子での式間差を確認できます。`distance` の `domains` に経路・格子を指定すると、各域で全式に共通する有効点上の距離を比べられます。`sensitivity_fingerprint` は無次元化した偏微分のRMS、`disagreement` は明示した候補の重み付き予測標準偏差です。距離の支持行と尺度、標準偏差の候補集合と重みを対応表で確認します。 [明示要求の例](../examples/evaluation_figures.py)

尤度図は (−2\Delta\log L) と同じ尺度に換算した保存閾値・端点を示します。SobolはStudyの `interpretation.sobol`、式のみの場合は `options.sobol` に、全入力の独立一様分布の範囲と公開単位、標本数、seedを明示します。反復計画に `structure_patterns` を指定したときは、手法ごとの固定代表での一致数と予定run数、失敗・未判定数を確認できます。 [指定格子と局所指数](../examples/evaluation_formula_details.py) [尤度走査](../examples/evaluation_profile.py) [Sobol感度](../examples/sobol.py)

評価指標のriskでは、行・独立群・層など、何に重みを置いたかを確認します。行で平均した誤差と群ごとの平均に等しい重みを置いた誤差では、異なる観測設計を重視します。元の代表規則と用途別の評価を確認してから誤差を比較してください。[比較riskの例](../examples/comparison_risk.py)

### 6.3 再描画

```powershell
py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic outputs results/input-demo/calculation/comparison --output results/input-demo-redraw
```

保存した比較を別の出力先へ発行する手順です。特定候補の詳細を先に表示・発行する場合は、実際の式IDを `--show` に渡します。保存した比較対象と評価値はそのまま使います。ファイルの出力先は手法内診断の `figures/methods/`、固定式比較の `figures/comparison/`、個別式の `figures/equations/`、要求別の `figures/requests/` です。図から対応表へ進むと、軸の量・単位・条件と全行を確認できます。 `--no-figures` で独立PNG/SVGを省き、 `--no-html` も合わせるとTXT/CSVのみをNodeなしで出力できます。

### 6.4 解釈の根拠を選ぶ

固定断面での感度や部分式を読むときは、動かした変数、他の変数の固定値、方向・範囲、使用した式の状態を確認します。例えば差分が安定しないときの空欄は感度がゼロという結果と異なります。ALEなどを要求した場合は、Trainを参照する効果の定義と実際の支持条件を読みます。係数順位やJacobianの局所rankはその式と係数点・観測に結び付き、大域的な識別には追加の条件と根拠が必要です。[固定断面と観測参照の例](../examples/support.py)

最終的な用途判断では、観測誤差の差が許容値に対してどれほど大きいか、より小さな式が同じ要求を満たすか、条件が変わっても同じ判断ができるかを問いに照らして読みます。保存された観測が支える説明は、実際に比較した式と観測の範囲までです。

## 7. 採用・解釈・保存

### 用途と観測監査

用途へ採用する場合は、目的、範囲、許容値、判断理由を先に指定します。`choose` の `--id` で採用を検討する式、`--audit-id` で監査対象を指定します。採用式を指定せず保留とし、引き続き検討する式を `--retain` で記録できます。予測用途に区間が必要なら、固定した予測器を独立観測で校正してから用途支持を評価します。`finalize` や明示した `audit` は固定式を使い、保存した有効maskと指標を監査に残します。Finalにすでに露出した場合はその履歴を保持し、別の独立観測の支持と区別します。[固定代表の監査手順](../benchmarks/README.md#固定代表の明示監査) [校正と用途判断の完全な例](../examples/prediction_intervals.py)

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

区間を求めるには、同じQに対して、別の明示requestに観測モデル、水準、推論scope、必要な探索範囲を宣言します。例えば `kind: interval`、 `method: profile` で既知の観測誤差を条件とする区間を調べます。入力を固定した観測モデルと、入力にも誤差を置く潜在関係モデルを区別します。 `local_numerical` は局所の数値的範囲、 `full_parameter_domain` は宣言した係数可行集合全体に対する要求です。応答曲線や数量区間では、回答が使ったTrain基準fitのQ点値、同じfitに結び付く受理済み端点、測定仮定と失敗・未確定理由を確認します。元の要求対象と解析内fitは別の係数状態です。区間を持ち出す場合は、実際に使いたい状態を対象一覧から指定します。[推論条件と端点の仕様](developer_spec.md#35-条件付き尤度と端点の根拠)

区間に関する問いを追加するときは同じStudyを参照し、元観測や候補を作り直さず独立requestを保存できます。用途判断に数量の幅を要求する場合は、量の定義と推論条件を判断前に指定します。複数の係数について個別に得た区間は、同時の可行集合や予測区間とは別です。

### 式を渡す、新しいCSVで使う

通常の `export_outputs` は、保存された回答を読む資料を発行します。式を実行物として一緒に渡す場合は、 `export_result(source, subjects={受取名: 保存ID}, run_dir=...)` を使います。比較の相手や未採用式も明示して含められます。対象により、数値Prediction、未値の式宣言、関係残差、数値非受理の原記録のどれが含まれるかが異なります。校正済み区間を同梱する場合は、同じ対象と校正の記録を指定します。同梱と用途採用はそれぞれの記録で確認します。

持出し時には、一ファイル100,000,000 byteの上限があります。数値Prediction、式宣言、関係残差、区間に付属するPredictionなどには20,000,000 byteの読込上限もあります。閲覧対象や同梱対象を絞っても、保存された回答と全値表は保持します。読解資料の一ファイルが上限を超えると発行が止まります。[持出し上限と残件](analysis_design.md#利用に影響する未解決事項)

受取側はHTMLまたは `README.txt` の「保存と次の利用」にある実ファイル、受取名、必要な列・単位・拡張を確認します。 `load_result` はパッケージ全体を読み、操作に対応した保存物へ進みます。点予測は、保存された対象、新CSV、対応する実行環境を用意して実行します。次の例で `handoff` は受け取ったディレクトリ、 `model_a` は同梱された受取名、 `input-units.json` は新CSVの入力列名から実測単位への対応です。個別のPredictionファイルを使うときはそのファイルを入力にし、 `--subject` を省きます。

```powershell
python -m ml_platform_symbolic predict handoff --subject model_a --data new-input.csv --units input-units.json --run-dir predictions
```

追加の文字列IDを保持する場合は `--id-column` を指定します。 `sample_id` が存在すれば自動で保持します。点予測、明示ペアの第2点−第1点、関係残差、凍結済み観測区間は操作ごとに必要なデータが異なります。元観測、資産、拡張コードを入手する必要があるのは、選んだ操作がそれらを要求する場合です。新CSVでの計算には公開の `predict_csv` とCLIが同じ読込・実行経路を使います。[元式と比較式を同梱して実行する例](../examples/formula.py)

新しい結果は `README.txt`、 `inputs.csv`、 `predictions.csv`、 `prediction_info.json` を組で渡します。使った入力列と実単位、行対応、式・係数状態、元保存物の参照を値とともに確認できます。無効な行も理由付きで残ります。 `valid` は凍結した式・条件によるその行の有限実行を表します。新しい入力での精度・被覆・用途適合を判断するには、その観測での別の根拠が必要です。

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

保存形式は現行のみを扱います。形式変更後は元の入力と条件から新規実行します。保存済みの式や結果を参照するときは、作成版とそのペイロード、使用した観測の出典・分割を区別してください。確認の範囲は[実行と検証の記録](validation.md)、外部adapter・evaluator・domainの準備と指定は[拡張例](../examples/extensions/README.md)を参照してください。

## 9. 式のみ・測定・反復の詳細入力

### 9.1 観測なしの数学的性質と数量

```powershell
py -3.13 scripts/run_linux.py --profile core -- python examples/formula.py --run-dir results/formula-example
```

この例の最初の報告 `outputs/report.html` は、 `(x*x-1)/(x-1)` と `x+1` を比較します。 `x=1` の穴を含む比較域では、両式が定義される点での一致と、域全体での代替可否が異なります。元式を約分して得た実行式も、元guardを持つ派生候補として識別します。別の `observed-comparison/output/report.html` では、構成した観測の `x=-1,0,1` で一致する `x` と `x³` が、 `x=1/2` では3/8異なることを、同じ対象の数学比較と対応させます。[例の全入力と出力](../examples/formula.py)

自分の式を使うときは、 `analyze_formula` またはCLIの `formula FORMULA_PLAN.json --run-dir NEW_RUN` に、 `schema`、元式 `expression`、 `parameters`、解析の `options` を渡します。変数と出力の単位・適用域、固定／自由／共有係数、必要なら値・境界・guardを指定します。式は作業座標の単位で表し、解析の点や比較域は公開列名と公開単位で指定します。値のない係数も宣言でき、明示bindで値と適格性を確認した状態は別の対象として保存できます。

数値非受理のnative返却を考察する場合は、現行Studyと実際の `@native_output` IDを使います。保存した原式・入力条件から数学宣言を作れるかを確認し、元の数値検査と数学解析の状態は別に読みます。[返却原式を読む例](../examples/native_interpretation.py)

符号・単調性・値域・定義可能性を調べるときは、保存係数点か、宣言した係数族全体かを `options.properties` で指定します。元の宣言域が異なる二式では、両元適用域内に比較域Dを指定し、共通実定義域での一致とD全域での代替可否を読みます。未確定の場合は、証明できなかった前提と範囲を確認します。反証を読むときは、反例が元の領域と可行係数条件に属するかを確認してください。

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

この例では固定した予測器を独立した40群で校正し、別の40群で被覆を監査します。各群は3観測です。区間を表す条件は、校正の独立単位・交換可能性・水準・対象式から確認します。行の被覆率と群全体の同時被覆率では分母が異なります。層・領域の内訳は、観測数、無効行、幅、被覆と一緒に読む診断です。元のFinalの露出、独立の校正、別の監査はそれぞれ保存証拠で区別します。[予測区間例の観測条件](../examples/prediction_intervals.py)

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
