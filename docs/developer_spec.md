# 関数同定基盤 開発者仕様書

対象は `ml-platform-symbolic 2.2.0`。ここでは、どの入力で式を比較できるか、実装のどこで条件と根拠を確定するか、保存後にどの操作が可能かを定めます。実行手順は[利用者マニュアル](user_manual.md)、実行した構成・結果・未確認の範囲は[検証記録](validation.md)を参照してください。

## 1. 基盤の目的

研究・技術者が、探索で得た式と持込み式を同じ変数・単位・条件で調べ、何を説明できるかを判断するための基盤です。観測があれば、固定した同じ行での予測・残差、簡潔な対案、適格性、必要な計算費用を比較します。観測がなくても、式が定義される領域、係数族が共有する性質、指定した数量の関係を問えます。

比較の結果は、対象となる式と係数状態、観測と分割、適用条件、得られた答えと根拠に結びます。用途への採用には別途許容条件が要ります。有限点の一致、実数上の証明、観測仮定の下での統計的支持には、それぞれ示せる範囲があります。

| 変更する対象 | 最初に確認するもの |
| --- | --- |
| 観測、単位、領域、探索条件 | [入力の共通仕様](#3-共通意味の仕様)と[応答制約](#33-応答制約)。元の値と条件が探索、評価、受取時に同じ意味を持つか |
| 探索手法、既知外枠、実行環境 | [試行の発行](#native返却と数値受理)、[固定5手法](#4-5手法の原理と接続)、[adapterの接続手順](#adapterを追加変更する)。手法が実際に評価した式・段階・点を保存できるか |
| 代表選択、数量や成立域の解析 | [比較と固定監査](#観測比較と固定監査)、[数量推定](#35-条件付き尤度と端点の根拠)、[追加解析](#追加解析と保存回答)。決定前に使える観測と、回答が支持する命題は何か |
| 表示、保存後に使う式・区間 | [発行の責務](#比較解釈表示の現行境界)と[保存形式と実行物](#保存形式と実行物)。読み手が選んだ式状態・条件に対応する実物を再読込できるか |

## 2. アーキテクチャと責務

![公開入力、探索・持込み式、共通評価、数学解析、保存再利用の流れ](figures/architecture.svg)

#### 観測分割・採点・実行手順の追加

時系列の割当は凍結した時刻列の順序と同値関係で決まります。十進時刻の末尾ゼロ、日時のUTCオフセットが違っても同じ時刻は同じ区画に入り、微小な時刻差と元の字面は保存されます。外側採点では観測行の重み付けと、各探索試行が代表を返せたかの判定に別々の入力を使います。実験の完了状態・予定数・完了数は集計が確定し、CLIとホストはその状態を伝えます。指標の未定義や候補の不適格は各手順の成績に記録します。

`validation_plan.py` は親Trainの元IDと群・時刻から内外の割当を保存し、各子を凍結済みの元CSV字面とProblemから準備します。子の入力に渡す観測は学習用と内部Selectionだけです。`validation.py` は子の実行と集計を担当し、係数fitには `fit_hypotheses`、探索には既存のtaskと代表比較を使います。外側採点に進む前に試行・Study・選択した式の指紋を固定します。複数profileを使うlauncherは同じ子の準備を受け取り、普通の探索taskを実行してから評価に戻ります。各反復の予定行を共有し、無効予測や不足した子を保持して `metrics.score_prediction` で集計します。新しい分割方式の変更先は割当生成と入力検証、新しいモデルの変更先は通常のadapter、可視化の入力は保存した予測と条件です。 [実行設定の例](../examples/yacht-validation.json)

`scoring.primary` はRMSE、MAE、加重絶対誤差95%点（`abs_error_p95`）から選び、`scoring.report` は主指標を含む重複のない点予測指標の部分集合（R²を含められます）です。指定値は小文字です。点予測の誤差指標は元ターゲットの差の単位、R²は無次元です。内部Selectionで代表を選ぶ尺度と、固定した式に対する用途閾値の尺度を独立に解決します。絶対閾値には `metric`・`value`・`unit`、対照改善には `metric`・`minimum_improvement`・対照・領域が必要です。既定の選択指標はStudy入力の解決時に固定し、図・集計は保存された指定を読みます。保存・読取は現行形式を使用します。相対閾値は両式が指定域の全行で有効なときだけ、同じ指標の対照値から対象値を引いて評価します。 [比較と監査](../pkgs/symbolic/src/ml_platform_symbolic/selection.py)

| 追加したいもの | 変更先と受入条件 |
| --- | --- |
| 新しい探索モデル | 通常のengine登録、能力宣言、実行profile、nativeから式への変換を実装します。元入力で実行可能な凍結Predictionを返せば、探索結果をそのまま各子のSelection・外側採点・結果発行へ渡せます。点予測を一意に定められない関係には既存の残差など専用の評価を使います。 [adapterの接続](#adapterを追加変更する) |
| 新しい分割方式 | `validation_plan._SPLIT_METHODS` に必要列・サイズ・外側／内側の割当関数・時間順序を対応付けます。`validation_options` が設定を解決し、`validation_folds` は親Trainの元行、独立群、内外foldの対応を保持します。`rolling` の外側は全長の学習窓と評価窓を使い、内側の探索代表選択・設定選択は外側学習窓内の拡大型forward分割です。独立単位の越境、内外の所属、未評価行、反復と予定試行数をラベル値に依存しない例で照合します。 [分割の実装](../pkgs/symbolic/src/ml_platform_symbolic/validation_plan.py) |
| 新しい点予測指標 | `metrics.POINT_METRICS` に名称、数式表示、差単位の有無、改善方向、適用可能な役割を宣言します。採点は `score_prediction` が所有し、絶対誤差の分位は既存の重み付き逆経験CDFから一度だけ計算します。`PointMetric.rank` と `improvement` を代表・Pareto・内側CV・対照改善で共用します。現在の選択対象は差の単位で表せる小さい方がよい誤差です。報告専用指標は採点・列名・単位を追加します。異なる方向や単位の指標を選択・監査に使う拡張には、代表・対照改善・Paretoの順序、閾値の単位と未定義の扱いも定義します。 [指標と重み](../pkgs/symbolic/src/ml_platform_symbolic/metrics.py) |
| 新しい比較図 | `report_data` に保存表・対象・区画・座標との対応を指定します。描画に必要な新しい表現がある場合だけrendererを拡張します。HTML、指定した一図の読取、CSV/TXTと静的図が同じ元行・単位・式に対応することを調べます。 [発行の責務](#比較解釈表示の現行境界) |

### 処理順と信頼境界

nested CVの内側選択は、該当設定が一つもなかったことも結果として確定します。このとき外側の選択手順には式を割り当てず、事前指定の対照は独自のStudyと式状態で評価します。両方とも採点不能でも計画行・群は分母に残ります。launcherはコマンド・複数工程のどちらでも検証したイメージの参照を終了まで所有し、同時のprofile更新から実行を独立させます。

公開CLIの各操作には、利用目的と受け取る入力（Problem、準備済み観測、Study、比較、決定、実験、受取packageなど）を対応付けます。CLIはファイルの意味を所有するSDKへ渡します。例えば安定性実験の領域は `prepare_stability` が元の十進値で読み、係数fitの保存先は実験台帳の試行IDで解決します。受取側が新しく宣言する単位は、`predict` がJSONの十進値を保ったまま共通の単位解決に渡します。

同じ種類のモデルを加える場合は、能力宣言と探索workerへの入力、元の式への変換をそのadapterが担当します。異なる種類の問いには回答の数量・適用範囲・根拠を返すevaluatorを登録し、必要な領域判定はregion登録を使います。外部packageの例はこの三つを別々に登録し、受取側まで通ります。拡張を外す場合は登録宣言・利用する設定・教材を対応させます。追加・削減後に確かめる点は、通常モデルだけで動くケース、依存する対象を指定したときの結果、凍結した依存名・版・識別情報です。 [三種類の登録](../examples/extensions/installed_extension/workbench_demo_extension.py) · [実行と受取](../examples/extensions/README.md)

| 工程・公開入口 | ここで確定する判断 | 保存物と実装 |
| --- | --- | --- |
| 入力確認・`prepare_problem` | 確定した元表とsplitから単位・座標、行と区画、共通要求、タスクの比較方針を凍結。手法とseedの各組でTrain・能力・実装・資産を事前確認する | `run.json` が `study_plan.json` を指紋付きで参照し、`input_review.json` は準備の指紋を参照する。[準備](../pkgs/symbolic/src/ml_platform_symbolic/stage.py)・[入力レビュー](../pkgs/symbolic/src/ml_platform_symbolic/input_review.py) |
| 試行の確定・探索 | `prepare_discovery_task` が全予定jobを確定し、`run_task_discovery` が予定した試行を実行する。手法はTrainだけを受け、nativeの探索と変換を担当する。runnerは元Train、実際に渡した条件、候補と回収根拠を所有する | `state.json` が `jobs/<engine>/<seed>/job.json` を指紋付きで参照する。発行物には同じjobと `engine_summary.json`、候補、原返却を含める。`run_discovery` で得た独立試行は明示した出典としてStudyに取り込む。[runner](../pkgs/symbolic/src/ml_platform_symbolic/engines/runner.py)・[共通候補](../pkgs/symbolic/src/ml_platform_symbolic/engines/base.py) |
| 登録・`create_study` | 探索式、持込み式、凍結式などを一つの比較条件へ結ぶ。束縛した変数・単位・領域・観測で各対象を評価する | `study.json` と `evidence.zip` に式状態、出典、評価行と配列を保存。[取込と評価](../pkgs/symbolic/src/ml_platform_symbolic/equation_evaluation/api.py)・[Study保存](../pkgs/symbolic/src/ml_platform_symbolic/equation_evaluation/study_storage.py) |
| 比較・`compare_equations` | 探索実行と適用条件ごとに代表を固定。指定ペアの観測上の差、簡潔な対案、保存候補のPareto関係を固定する | `comparison.json`、`pair_arrays.npz`。予定の全試行を束ねるSDK入口は `freeze_discovery_comparison`。[比較](../pkgs/symbolic/src/ml_platform_symbolic/equation_comparison.py) |
| 追加解析・用途判断・監査 | `evaluate_equations` はStudyと要求に応じて回答を保存。観測なしの式宣言は `analyze_formula`。用途選択は `choose_hypothesis`、採用式の確定は `finalize_hypothesis`。Finalまたは外部観測は対象を固定した後に開く | 解析結果、決定、必要に応じ固定pool・監査。Study作成後にFinal露出が増えた標準holdoutで、新たな予測採用には独立校正が必要。[式のみの解析](../pkgs/symbolic/src/ml_platform_symbolic/formula.py)・[選択と監査](../pkgs/symbolic/src/ml_platform_symbolic/selection.py) |
| 発行・受渡し | `publish_discovery_comparison` は固定済みの比較を発行。`export_outputs` は保存回答のHTML・表・図を、`export_result` は指定した式状態と使用可能な操作を同梱する | 通常の入口は `report.html`。受取側のファイルは `result_manifest.json` で照合。[発行](../pkgs/symbolic/src/ml_platform_symbolic/reporting.py)・[受渡し](../pkgs/symbolic/src/ml_platform_symbolic/portable_results.py) |

通常のランチャーは手法ごとの環境を選び、停止・再開・回収と工程の記録を担当します。比較と発行を別工程とし、`comparison_summary.json` に比較の指紋と発行後の出力先を記録します。`--interpretation` で指定した追加解析のworkerが技術的に失敗した場合も、基礎比較を発行し、失敗理由と非ゼロ終了を残します。[ホスト側の実行制御](../scripts/run_linux.py)・[コンテナ内の工程](../scripts/container_stage.py)

領域・断面・追加条件・微分刻みで必要な元の十進値は、JSON・YAML入力から準備時の比較方針、Studyの要求、反復実験と結果へ引き継ぎます。数値計算には必要な座標の値を使い、元の領域に属するかは元宣言と観測の読み値で判定します。再開時は準備から確定した比較方針を元の精度で照合します。

### native返却と数値受理

一試行は「凍結した準備 × 手法 × seed × その実装・実効設定」の一回の実行です。実行前に発行するjobの `attempt_id` は同設定の再実行でも異なり、回収は元のIDを引き継ぎます。比較の `attempt_id` に使う公開要約のSHA-256は、その試行について固定した発行内容を識別します。候補IDは試行内で一意で、Studyは発行内容と候補を結びます。

| 記録 | 書くときと読むときの約束 |
| --- | --- |
| `job.json` | 実行ごとのID、準備の指紋、手法・seed、実装、要求、採用設定と事前判定を束縛する。実行先の排他取得後に確定jobを配置し、実装・資産と判定を照合する。既存準備を使う新規タスクは現在の環境で再判定する |
| `worker_result.json`・途中snapshot | workerと親の受渡し。回収時も完了済み作業の式・元返却・照合点を保存した時点の根拠で検証する。親が最終要約を発行するまでは下流の入力にしない |
| `engine_summary.json` | 親が最後に原子的に発行。job、実施された探索段階と費用、終了状態、候補集合、宣言されたnativeファイルと中断時の記録の指紋を持つ。試行内の参照は相対パス |
| `candidates.jsonl` | `ok`・`partial` の比較対象。0件の部分発行は空ファイルも照合する。既定の `all` は受理された全件を保持。`pareto_diverse` はTrainの検査・誤差・元ASTサイズ・自由係数数・構造を用いて配分し、上限適用前の全候補を `portable_candidates.jsonl` に保存する |

`read_discovery_publication` は再開・集計・Studyへの取込が共用する読取です。候補・アーカイブの件数、ファイルの指紋、計画と実施の整合を検査します。`discovery_records` はタスクの確定済み予定から発行済み試行と未開始を読み、タスク比較と集計がこれを使います。人向け一覧 `discovery_results.csv` も同じ根拠から作ります。`freeze_discovery_comparison(run_dir)` が使う比較方針は準備時に確定し、探索後に問いを追加する場合は発行済み出典を指定して別のStudyを作ります。明示Studyでは、各試行の出自、比較先と元の観測・分割・座標・Trainの一致、および元要求との差を確認します。Studyへの取込時は候補を復元して保持ID・係数・照合根拠も確認します。SDKの `run_discovery` の戻り値は `summary` と、成功・部分発行時の `candidates` です。[発行の読取](../pkgs/symbolic/src/ml_platform_symbolic/profile_evidence.py)・[Train上の候補配分](../pkgs/symbolic/src/ml_platform_symbolic/candidate_pool.py)

元準備の行、workerが読んだ行、手法に供給した行、手法が使用を確認した行、Studyの評価行を区別します。比較は実使用行を `native_effective_rows` から読み、計測できなかった値は未確定とします。実行費用は試行に結び、反復やfit回数は手法が数えた単位と意味を保ちます。

実行の `status` は `ok`、`partial`、`failed`、`timeout`、`blocked`、`unsupported`。実行可能な候補の公開には `ok` または `partial` が必要です。`native_execution_status` は実際のnativeの状態です。未開始時は原返却も候補もありません。完走して数値候補が得られないときも、確認できた原返却、検査段階と理由を残します。`allow_partial_engines` は記録後の実行継続を制御します。

数値候補は、独立参照で照合したnative原式（`native`）、共通ASTで直接構成した式（`constructed`）、親の式・係数から変更した状態（`derived`）を区別します。候補の照合には式状態の指紋、点表と行の由来、値・実数有効性の対応を使います。親で合格した数値照合やfit実績は子の係数点へ移しません。元の `native_admission`、現在の `numerical_availability`、意味を確認できた数学宣言は別に保存します。比較集合の外の原返却は記録として保持します。実数上の意味を確認して数学宣言に変換できたものは、原式・実入力・検査点・元schemaを持つ `native_evidence` とともに数学解析へ渡せます。[原返却・照合と式状態](../pkgs/symbolic/src/ml_platform_symbolic/engines/base.py)・[原式の数学宣言](../pkgs/symbolic/src/ml_platform_symbolic/formula.py)

## 3. 共通意味の仕様

標準は固定holdout、1 seed（既定42）です。手法名は明示します。探索・前処理・係数fitはTrain、代表選択はSelection、固定済み対象の監査はFinalまたは明示外部観測で行います。`exploratory` を選んだ場合や使用履歴が不明な場合の指標には実際の証拠区分を付けます。公開要求はProblemの `requirements` に宣言し、内部設定とadapter向けの解決値に変換します。保持した元宣言は証明・比較・保存後の再利用にも使います。[Problem](../pkgs/symbolic/src/ml_platform_symbolic/problem.py)・[共通の既定値](../pkgs/symbolic/src/ml_platform_symbolic/config.py)

### 元観測、固定分割、使用履歴

観測の識別列、target、目的に応じた独立単位は準備時に解決します。共通CSV readerは、列を絞る前に見出し・レコード幅・NULを検査します。 `split.group_column` があればその群、なければ宣言した反復サイトを独立単位に使います。群とサイトの両方がある場合は、各サイトを一つの群へ所属させます。固定分割の `existing_sites` は既知サイトの記述評価で、区間校正の独立新サイトには使いません。観測の独立単位と比較指標の重み付けは、それぞれの指定を読んで決めます。

共通のCSV読取で、表・splitの指紋と実際に使う原値、行ID、単位、群・層を同じ取得時点に結びます。Train・SelectionのStudyは元文字列、問題単位のFloat64、幾何変換後の座標を区別します。Finalは `present` の文字列または `deferred` の後受領として記録し、固定後の監査で初めて数値化します。`data.source_metadata` があれば表と必要なsplitを照合します。後段で新しい観測属性が必要ならその列を含む準備を作ります。[観測と準備](../pkgs/symbolic/src/ml_platform_symbolic/data.py)

履歴は、CSVファイルのSHA、列と出典の対応、物理換算前の測定記録に由来する識別、実際に使用した時点を区別します。測定値の指紋は、行ID・列・量の種別と役割、元の十進値を凍結した単位定義で共通の物理座標に揃えて作ります。同じFloat64に丸まる異なる原値を区別し、校正・入力幾何による変換に先立つ観測を照合します。履歴を確定できない出典ではその範囲を保持します。

通常ランチャーが使う共通台帳は `results/.observation-history/observations.sqlite3`、SDKの既定範囲は元CSVの親です。`SYMBOLIC_OBSERVATION_HISTORY` で共通ファイルを指定できます。使用の予約と、数値読取後の指紋確定をそれぞれ取引単位にし、名前空間・行・独立群・地点・目的変数で照合します。凍結式は元Train・Selection・宣言Finalと同梱監査の履歴を引き継ぎます。台帳外の使用と学習済みモデルの露出は申告・不明の範囲を残します。[観測の識別と利用の記録](../pkgs/symbolic/src/ml_platform_symbolic/data.py)

### 3.1 座標・単位・複雑度

公開入力と出力の単位、式を計算するworking座標、手法内の座標を明示します。共通の変換は宣言された単位・幾何・校正に基づきます。手法がTrainで内部正規化したときは元座標の式へ反映します。`max_nodes` の共通尺度は、換算・固定外枠・共有呼出しを反映した元入力座標の値ASTです。native token数、working式サイズ、slot局所上限、guardと実行演算量は別に扱います。

`require_units` は共通評価の適格性、`unit_search` は探索での利用要求です。`units.py` が標準定義と固定Astropy 7.2.3の登録単位、`data.unit_definitions` の明示定義を解決します。次元の有理指数、尺度・原点、角度とcycle、値と差のrole、定義の出典を `unit_coordinates.unit_definitions` に凍結します。未解決の単位ラベルはnullです。SI外の独立基底には辞書または手順の名前空間を使います。`quantity_kind` は列や式の数量宣言に属し、同じ次元の別の量を区別できます。PySRとPhySOは公式のSI7への射影、TorchSISSOは記述子の次元代数を使います。nativeが使う次元の検査と、固定式での量・役割・条件の比較はそれぞれの段階に属します。

同じ量の座標変換は、例えば eV から J、mmol/g から mol/kg へのaffine換算です。エネルギーから温度や標準流量からモル流量への関係は基準条件や定数を既知式に明示します。対数単位などの非affine換算はこの境界の対象外です。`value` と `difference` に別の換算を使い、差にoffsetを加えません。生の式宣言をbindする場合も共通 `quantity_conversion` で凍結し、既存の明示校正mapを保持します。 [Astropyの単位定義](https://docs.astropy.org/en/stable/units/combining_and_defining.html) · [文脈を伴う単位間の関係](https://docs.astropy.org/en/stable/units/equivalencies.html)

凍結した単位の尺度と原点から `quantity_coefficients` が換算を解決します。有理係数と π を含む関係を合成し、分角と秒角の60進比のように定義から求まる関係を保存します。単位の内部表現は厳密係数と参照因子を正本とし、Float64の尺度・原点を数値実行用に導きます。式中の数量に役割を付けるときも同じ正本を引き継ぎます。外部辞書の近似尺度は名前付きの因子として凍結し、同じ因子が消去できる換算だけを厳密な命題に使えます。数学解析では元の宣言境界・guardと厳密な写像で命題を組み立てます。`unit_coordinates.columns` の `origin` は物理換算の `unit` と明示校正の `calibration` を区別します。校正と入力チャートの演算条件は個別に保存します。点・差・幅・微分は用途に対応する写像を選び、既知のEIV共分散は符号付き尺度を各軸に対応させて変換します。固定点の数量は凍結予測と同じ出力校正を経ます。 [SIの単位定義](https://www.bipm.org/en/si-brochure-9) · [厳密な温度換算定義](https://www.nist.gov/pml/owm/si-units-temperature)

公開点と有限差分点は、元値・宣言単位・差の方向と幅を座標写像に渡します。式のみの解析やStudyの経路・断面で、設定ファイルに記した十進値をこの写像まで保持します。変位を単位換算、校正、入力幾何に合成して作業座標に丸めます。元の適用域・比較域、左右それぞれの作業域と実行可能性を個別に判定します。探索と明示fitは解決済みの点列と幅を受け取り、丸めた作業座標から元の適用域を逆算しません。指定幅を最終座標で分解できないときは理由付きの未確定または事前拒否です。

近似参照を含む座標の数値所属は、凍結した名目尺度で判定します。参照因子を消去できず、丸めの範囲で境界の符号を確定できない場合は所属未確定とします。浮動小数点の丸め幅は、取込元の単位定義や測定校正の不確かさを表す値とは独立です。 外部監査の閉端点では、等価な分角・秒角と、同じFloat64に丸まる厳密な域外値を区別します。

追加単位は `id`、`symbols`、`source` と、必要に応じ `reference`、`multiplier`、`offset`、`prefixes` を持ちます。名前衝突・循環・非有限/ゼロ倍率・差の座標に対する原点指定を入力時に検査します。使用単位と参照定義を凍結し、新入力の `predict_csv`・外部監査で追加した定義も当該の計算結果に残します。

`requirements` は元宣言と実行条件を同じ識別子に結びます。ファイル入力の `domain`、`input_map`、`data.domain`、共通要求にある十進値を元宣言に保存し、数値実行の値を準備時に導きます。Studyで追加した条件の由来・適用段階は元の探索要求と別に保持します。[公開座標と適用schema](../pkgs/symbolic/src/ml_platform_symbolic/coordinates.py)

式の単位と `value` / `difference` は、共通演算規則で同じASTを後順走査して判定します。未知関数の仮引数・出力も `coordinate_role` と任意の `quantity_kind` を宣言し、各adapterへ同じslot schemaを渡します。呼出し引数の明示された量の種別は探索前に照合します。式中では宣言済み変数・係数、同じ種別の加減算、明示した無次元scalarによる積・商など、種別を引き継げる範囲で判定します。直接確定できない種別はunknownとし、宣言済みの必須条件には適格にしません。

未知係数の単位は、元AST・宣言単位・共有係数をSymPy 1.14.0の有理連立制約へ変換し、一意なものだけ補完します。例えば $y=a+bcx$ で $x$ が無次元、$y$ が m のとき、$a$ と $bc$ は m と分かりますが、$b$ と $c$ 個別は未確定です。数量に使う式の単位も元の推論解全体から帰結する場合に限って認めます。補完を元宣言・係数の数値識別と区別し、合成後の各状態と導出根拠を保存します。

### 3.2 式とdomain

portable ASTは許可演算と全精度係数のデータ表現です。演算途中の定義域と明示guardを保持し、相殺で隠れる `0/0` や不正なlog引数も有効にはしません。未知slotが形式引数を使わない場合でも、その非自明な入力条件を除けないexportは拒否します。

`coordinates.resolve_prediction_schema` が元候補とStudyの変数・target domain、数量role、列、単位、幾何を解決します。`record.applicable_schema` の `public_units`、`unit_coordinates`、`input_geometry`、`execution_domain` を式・係数・viewとともにsubjectへ結び、fit、校正、評価、Predictionが同じ条件を読みます。元のsource schemaと探索制約は由来に保持します。

affine membershipは宣言された物理atolとFloatの演算誤差を別に扱います。元点の所属をchart前に検査し、混合後の集合をboxで近似しません。次元削減に使えるのは厳密等式（atol=0）で、各観測の元working値をforward/inverseで復元できることも確認します。正のatolは帯域として残し、観測差を消しません。保存されたFloatをCSVから復元するため、数値はround-tripで読みます。

`regions`、`slices`、`derivative_steps` は公開入力の単位で指定します。共通Jacobianはworking target単位を公開入力単位で割ります。自動刻みはTrain尺度・有限domain・ULPから定め、領域内で $h$ と $h/2$ の中心差分を照合します。丸め支配や不一致は `jacobian_valid=false`。明示した有限差と数学的導関数は各要求の点・条件を使います。

### 3.3 応答制約

![生成・探索目的と係数fit・共通検査の区別](figures/constraints.svg)

応答要求の既定 `response_mode` は `search`、enforcement省略またはnullはhardです。hardは各手法が宣言した対応段階で可行性を要求し、softは対応する探索・fitの罰則へ伝えます。明示 `filter` は事後対照です。各adapterの対応段階と未対応併用は[手法ごとの接続](#4-5手法の原理と接続)を参照してください。

目的変数の宣言域とstencilでの有限実行は、soft応答を指定しても必須です。共通コンパイラは目的変数の支持条件と応答条件を別に持ち、soft罰則の分母にはsoft項を使います。共通のSelectionで有限なsoft違反を評価し、その違反だけで不適格にはしません。Studyで追加する応答条件は公開単位から別に解決して保存し、明示した追加適格性の検査に使います。元探索・元Train fitで作用した条件は、追加Study条件と区別して記録します。

探索用の明示点と独立監査点を分けます。自動domain点は宣言域、入力幾何、Train等から生成し、有限性とtarget.domainの検査に使います。応答boundsは元の宣言点と追加Studyの点にそれぞれ適用し、微分stencilの全点で元領域を検査します。soft応答の尺度は `input_map` 前の問題座標とTrainから定め、working stencil、刻みと許容差、凍結inverseを保持します。

`response_arithmetic` は凍結AST、係数、作業点の演算と各guardを使い、指定点の値や差分と閾値の関係を確かめます。有理演算は厳密に計算し、超越演算などは外向きの区間を段階的に絞ります。PySRでは実際の探索木をFloat64区間から評価し、必要な点でMPFRと厳密有理演算を使います。二次応答は凍結した刻みの平方を包絡し、閉境界の判定を保ちます。確定できない応答はhard条件を満たした証拠になりません。TorchSISSOは差分行を記述子から計算して線形fitへ渡し、ParFam、E2E、PhySOは各手法の対応する係数評価や報酬へ共通の演算を接続します。

絶対値のhard境界は、元の閾値の包絡と実際のFloat64予測を照合します。準備した点・閾値・目的値の域は、Float64に投影した値と有理数表現を同じ要求に保存します。Float64で同じ点に丸められる別要求へ、実施の根拠を移しません。実数値が境界内でも、凍結式の実行値が外れる場合は、同じ条件の実行対象として受理しません。差分の符号は元の点・幅と丸め前の演算から判定します。

`requirements.required_responses.sampling` または個別checkの `sampling` では、全featureの公開単位box、明示seed、1〜4096の2冪のSobol点数と0〜256のcorner予算を指定できます。cornersを含める指定では必要な頂点数を満たし、差分中心領域は空でないことを要求します。明示点は維持し、生成点同士の重複を抑え、宣言と点数を保存します。これは有限点での証拠です。

共通の `data.domain` のtarget境界は観測と凍結式の実行条件です。`requirements.search_target_domain: true` は探索時の作用を要求し、PySRが明示応答点とは独立に解決した有限点でhard境界を適用します。応答stencilでのtarget確認や、Studyの共通domain確認はそれぞれの実際の点と段階に帰属します。元のTrain測定が潜在chartから外れる場合、通常探索は投影値を学習に供給せず、非開始の理由を保存します。EIVでは元の測定行をモデルの測定誤差と潜在制約で扱います。

応答・探索に指定したtarget域・既知外枠の有限guardについては、作用を示す `constraint_activity` と、候補式の事後確認を区別します。adapterは `constraint_activity(measurement, count, unit=…, stage=…, source=…)` で実測値を返します。`direct` は直接計数、`finite_witness` は実施を裏づける観測済みの有限返却の件数、`unknown` は計数不能で `count=null` です。証拠となる有限返却が0件なら実施回数は未確定です。`stage` は構造生成、探索fitness、係数最適化、複数段階にまたがる探索を区別し、実際に計測した処理は `source` へ記します。通常・途中回収・再読込の共通処理は件数と判定の矛盾を拒否します。Studyの探索式で要求段階の証拠が未確定の場合、点予測や誤差を保持し、要求適格な比較代表から外します。探索を行わない持込み式は共通の数値条件で比較します。[実働の保存と検証](../pkgs/symbolic/src/ml_platform_symbolic/engines/base.py)・[Studyの数値評価](../pkgs/symbolic/src/ml_platform_symbolic/equation_evaluation/numerical.py)

#### 固定式の閉区間を検査する

`interpretation` の `rational_interval` は、固定した式の一つの公開入力を閉区間で動かし、他入力を公開単位で固定する要求です。有理ASTと凍結係数・座標を厳密有理数で扱い、全中間分母の零点と、指定時は弱単調性を検査します。相殺前の穴、証明・反例・予算による未確定・対象外を保持します。結果の範囲は指定断面の実数演算です。

事前のStudy planの `required_answers` には、用途で必要な問いを `{"kind":"rational_interval","request":{...}}` または `{"kind":"path_execution","request":{...}}` として指定できます。 `subject` は元係数点 `source`、採用する係数 `fit`、宣言係数族 `family` を区別します。係数の用途では `fit`、他の用途では `source` が既定です。族の回答は対応する閉区間の実数証明を使います。 `choose` と `finalize` は同じ要求・式状態・根拠範囲を検証し、fitを使う場合は係数区間と同じfitの保存回答を要求します。

### 3.4 fit・評価・識別性

`Problem.fit_risk` は `rows` または `equal_groups` です。群等重みでは `split.group_column` のTrain群の総質量を等しくし、通常最小二乗の行を削らず平方根重みを残差と設計行へ適用します。定数・線形・dictionaryの候補選択と候補pool配分にも同じ重みを使います。名前付きfitは観測索引の指紋とfitの目的を束縛します。共通のSelection・監査は引き続きStudyの `comparison_risk` に従います。群等重みのfitは明示least-squaresと対応を宣言した探索経路が対象です。 共同fitと対再標本化の保存依頼には、実際に使うStudyの `fit_risk` を固定します。依頼の指定値とStudyの目的が異なる場合は、実行を作る前に差を示します。

`group_fit` は単一の固定明示式とTrain群を使う解析です。全群共有の係数は一つの最適化座標、群別係数は各群に一つの座標を持ちます。元の係数bounds、guard、解決した応答条件を、同じ係数の対応で全群へ適用します。target支持域は各群の観測点とユーザー指定の共通点で検査します。可行接空間で観測残差の感度を評価し、soft応答罰則で得られる感度は観測rankに加えません。独立な係数座標で局所識別を確認した場合、または独立な係数組合せへの厳密な縮約とその観測rankを確認した場合に、既知群別の凍結Predictionを作ります。群ラベルは実行条件です。対応範囲は観測座標の最小二乗で、群別係数のnorm等式は未対応です。Class SRの構造探索を検討する場合は、既知式に対する共同fitと独立に検証します。 [Class SR原著](https://arxiv.org/abs/2312.01816)

通常fit、群fit、数量差は、独立な無境界自由係数の重ならない積・和・差を使うアフィン平均について、観測座標上の同じ最小二乗に縮約できます。同じ組合せの可換順・括り・符号を候補式の各出現箇所で照合し、一つの座標から元式の実行を再現します。係数組合せを自由に実現でき、元式での実行・guard・条件が保たれる場合に限ります。係数等式・boundsや係数に関わるguard、hard/soft応答、target支持域を伴う場合は元の制約付き経路を使います。群別の予測を復元した場合は、推定できる組合せと個別係数の代表値を同時に保存します。数量差では、元の数量の値と演算条件が係数組合せへの縮約・代表点への復元で保たれることを確認し、基準fitと各再標本を元数量で評価します。左右で元観測の共通抽出を使い、各数量の点値と差の標本を保存します。

明示fitは、式族の元のhard応答条件と受取側のprepared段階のhard・soft・filterを解決します。元条件の点・単位・範囲は登録時に固定し、受取側の運用適用域と区別します。`fitting.fit_constraints` は解決済みのhard応答とtarget supportをsolverに伝え、終了点を全条件で再確認します。有限点等式による係数固定は凍結式の演算で同値性を確認できる場合に限ります。soft応答は正規化した全Train MSEの罰則、filterとStudyの `additional_constraints` は事後確認です。solverの停止理由、有限値、条件への適合を保存し、大域最適性には別の根拠が必要です。`linear_deming` は2自由係数のaffine式と既知の独立・加法・等分散なx/y誤差に対応します。閉形式の対象外に当たる明示応答条件は保留します。 例えば実数上で `(x+a)-x=a` なので、0.5≤a≤2では値0を要求するhard等式は不可行です。Float64の相殺で出力0となっても受理できません。a=0を含む場合は元の応答と実行値がともに0となる係数点を照合します。

`parameters` は固定・共有・bounds・normで指定する係数の可行集合を所有します。元nativeのnormと保存座標の `normalization_target` は別の記録です。結合制約に参加する係数は値ASTから参照されなくても保持します。solverのtrial評価と完成状態の受理を分け、保存する解は係数可行性を検査します。`estimation` は派生fitを元prepared・Train・列順・座標・要求・親状態に結び、intermediateや別条件を同じfitとして読みません。

局所識別の診断は `parameter_evidence_ids` に指定した係数点と尺度を対象にします。尺度行列を $D$、等式制約を $h$ としたとき、正則な可行接空間の基底 $Z$ は $(\partial h/\partial\theta)D$ の零空間に取り、予測感度 $J_{\theta}DZ$ をambient感度と分けます。活性不等式・未対応joint条件・数値分解能不足は保留です。rankやMSEで分解の一意性や大域の係数精度を判断するには、追加の根拠が必要です。

### 3.5 条件付き尤度と端点の根拠

数量 $Q$ は `quantities` に機能的定義、単位、roleを宣言します。異なる構造を対応づける `definitions` はsubjectごとの計算式と共通定義の指紋を保持します。数量点や係数族を問うだけなら観測は不要です。区間は `questions` で $Q$ のID、観測仮定、信頼水準、推論範囲 `scope.extent` を指定し、`quantity_tolerances` は得られた区間幅に課す用途条件です。`scope.extent` は既定の `full_parameter_domain` または `local_numerical`。走査範囲・solver予算・端点または曲線の取得は解析optionsで指定し、既定は端点です。既知共分散EIVは数量の単位で `step` を指定でき、公式native曲線は独立な自由係数が対象です。[数量と区間の定義](../pkgs/symbolic/src/ml_platform_symbolic/question_results.py)

係数精度で用途判断するStudyは一つの固定明示式と `coefficient_inference` の根拠を持ちます。`prespecified` は事前固定した持込み式、`independent` は元のTrain・Selectionを来歴に持つ凍結Predictionと新しい推定観測の組を要求します。独立経路は観測の同じ名前空間と行・群・地点の意味を照合します。既存の観測履歴が重複や別の設計での参照を示すときは結果の用途を探索に限定します。解析結果と決定は推定用Trainの指紋、設計根拠、適格状態を共有します。採用と最終確定は数量定義、問い、基準fit、統計的支持を同じ照合処理で検証します。反復EIV bootstrapの数値分位点は `numerical_endpoints` に保持し、支持を確定できない回答の `endpoints` は空にします。 [利用者の操作](user_manual.md#数量の点値と条件付き区間)

採用では同じfitの `observational_compatibility` を係数精度と併せて読みます。既知分散・固定設計のGaussianアフィン族では、標準化残差の直交成分に対する自由度 `n−rank` と、保存fitの絶対残差を確認します。一定条件の既知共分散EIVでは、保存した潜在状態を含む可行な絶対残差を使います。水準は `coefficient_inference.compatibility_level` で事前指定し、既定は0.95です。適合が支持される範囲、区間の条件付き被覆、選択後の保証はそれぞれ実際に確かめられた範囲で読みます。飽和設計、一般非線形、推定した誤差共分散などで根拠が不足する場合は用途判断を保留します。

`likelihood_profiler` は固定式・Train・既知Gaussian誤差を用い、標準偏差の単位を幅として換算し、前後の正・有限性を確認します。観測モデルとhard条件が実行経路を決めます。

| 観測モデルと条件 | 実装 | 推定対象 |
| --- | --- | --- |
| 一般のtarget/response hard条件がない `conditional_model` | Julia 1.11.7、LikelihoodProfiler 1.6.1、CICOBase 0.6.1の公式経路 | Xを固定したGaussian尤度、宣言係数box |
| target supportまたは元の式族・受取先のhard応答付き `conditional_model` | SciPy 1.14.1のSLSQPによる基盤拡張 | 最適点・profile・端点に同じ有限点条件を適用 |
| 保存された既知誤差affine familyの `latent_relation` | 同じ基盤拡張 | 宣言したx/y誤差とaffine族の潜在入力も再最適化 |

尤度を定義しないsoft応答を併用するprofileは拒否し、filterは事後条件として保持します。latent経路は元誤差・列・係数・fit bindingを照合します。異なる観測仮定は別jobです。曲線と端点は同じ解決済み数量を使い、内部係数尺度とユーザーの可行boundsを分けます。

CICOには元数量の演算、元座標での走査範囲・幅を渡します。rawの数値と利用者の単位の端点は両方保持し、発行側の受理済み端点は共通換算と元の数量の再実行で照合します。逆換算後に走査範囲の両端を区別できない問いは、同じ実行のほかの問いと独立に理由付きの未回答になります。

CICOでは同一の信頼水準と観測仮定の質問を一つの実行にまとめます。対象式でコンパイルできない数量や物理係数域を越える走査は、該当質問の未回答として保存します。残りの質問は同じ実行で評価します。

端点の出典は尤度閾値交差、係数境界、可行領域境界を区別します。scan限界、局所停留、閾値未達、基準fitより良い端点が見つかった場合は、成立した端点として扱いません。観測・仮定・数量・保存係数と基準fitを照合し、全Trainの値・mask・誤差宣言・NLLを `fit_diagnostics` に記録します。SLSQPの `maxiters` は各solveの目的関数評価予算です。公式CICOの回数と別の費用尺度を持ちます。

一般非凸の候補端点は局所数値結果です。 `scope.extent: full_parameter_domain` を要求した場合、係数にaffineな式・数量・有限点条件と既知Gaussian誤差には、元ASTの有理係数依存、元Float演算の前向き誤差、PSD双対下界を用いて外側包含を補足できます。誤差を有界にできる条件が必要です。元式・元条件で可行な `numerical_endpoints` と外向き丸めの `endpoints` を分け、採否は外側幅で判定します。証明用集合の最適点と元条件のwitnessを別に保存します。外側包含の範囲は宣言係数集合です。端点から統計的被覆、全入力域の制約、係数のjoint信頼集合を判断するにはそれぞれの根拠が必要です。

#### 測定誤差と係数・数量の推論

観測入力の誤差を固定予測へ伝播する問いと、誤差モデルを使って係数を推定する問いを区別します。 `eiv` は明示した陽関数を対象に、行内共分散を持つGaussian測定と行間独立を仮定し、係数と潜在入力を同時に推定する名前付きfitです。測定値が取り得る範囲と潜在量の物理条件を分けます。線形座標変換を $A$ とすると共分散は $A\Sigma A^\mathsf{T}$ で換算します。既知の行別共分散と、反復site内のscatterから推定する共分散は別の観測仮定です。

既知共分散のEIVは同じ基準からの白色化残差の増分を使い、潜在サイトごとの微分は作用する行で求めます。profileは潜在入力も再最適化します。実際の試行点を `step` による追加点と合わせ、基準から外向きに最初に見つけた閾値を挟む点で端点を求めます。途中の解けなかった点や閾値超過をまたぐ方向は保留します。同じ目的と可行集合でより良い可行点が見つかれば、該当する基準fitの全端点を未受理にし、試行を保存します。受理した各端と基準fitの間の最大未評価幅を、試行した実数量と同じ単位で報告します。未評価の点の連結性には別の根拠が必要です。推定共分散のparametric bootstrapは元の反復観測構造からdrawを作り、共分散推定と係数fitを再実行します。点値、区間、失敗、未開始を対応させ、局所区間の仮定とMonte Carlo分解能を添えます。 [プロファイルの端点と数値的な不連続の研究](https://link.springer.com/article/10.1007/s11222-021-10012-y)

独立な一入力直線で各行に共通の既知共分散を持つ固定潜在点のGaussianモデルでは、固定傾きに対する直交残差平方和のχ²分布を反転します。切片固定は自由度 $n$、切片を消去する場合は $n-1$ です。独立等分散のDemingで傾き $a$ を検査するときは $y_i-a x_i$ の偏差を分散 $\sigma_y^2+a^2\sigma_x^2$ で標準化します。両誤差の絶対尺度が必要です。係数箱と有限点hard条件を傾き・切片の有理制約へ写し、消去できる切片・一軸の潜在域を射影します。元の数量で傾きとの一対一アフィン関係と可行な端点を確認できれば、同じ集合を数量単位へ写せます。空・未確定・非連結・無界を区別し、用途の幅判定には有界な一連結区間が必要です。[EIVの実装](../pkgs/symbolic/src/ml_platform_symbolic/eiv.py)・[NISTのDeming点fit](https://www.itl.nist.gov/div898/software/dataplot/refman1/auxillar/demfit.htm)

基準の実測点が可行で、白色化残差が厳密にゼロなら、その係数点を基準fitとして保持します。統計的集合を数値走査より先に保存した場合も、走査が中断した問いの区間採用は保留です。固定X・既知Gaussianの係数アフィン式では、識別できる設計行空間の階数から同時集合を作り、数量への保守的な射影を使えます。観測に作用しない自由係数を必要とする数量では、保存点の値と推定できる範囲を区別します。

複数の数量は、それぞれが宣言した観測仮定・水準・基準fitと端点に照らして判断します。複数区間の同時被覆、探索後の選択を含む被覆には、それぞれ根拠が必要です。固定版のJulia worker、独立な参照計算、保存後の一致を調べる手順は[試験の担当](../tests/README.md)にあります。

## 4. 5手法の原理と接続

標準の候補探索は目的に応じて次の5手法から選びます。表の利用場面は各原理から得られる選択の目安です。対象条件での優位性は固定比較の結果から判断します。 [一次資料と実装の根拠](#7-根拠参考文献)

| 手法・採用版 | 公式方式 | 利用場面と境界 |
| --- | --- | --- |
| PySR 2.7.2 | 式木の進化と定数最適化 | 演算構成を広く探索し、精度と複雑度の異なる候補を比較する。探索と費用は予算・設定に依存 |
| ParFam `e10379a…` | 多項式・有理式・指定関数族の連続非凸最適化 | 想定した族の内部を比較する。宣言族、開始点、探索予算が範囲を定める |
| TorchSISSO 0.1.8 | 特徴展開、SIS、疎線形fit | 少数の記述子を組み合わせる。展開の資源、screening、次元到達性が範囲を定める |
| E2E 固定model1 | 事前学習Transformerの提案とNoRef/BFGS | 他手法と異なる提案分布を加える。CPU、1〜10入力、固定checkpointを使用 |
| PhySO 1.1.11 | 単位prior付きRNN生成、定数fit、rewardによる更新 | 次元情報を構造生成へ使う。定数の単位catalogと系列予算に依存 |

4手法（PySR、ParFam、TorchSISSO、PhySO）は `classic`、E2Eはモデル資産を用意した `e2e` profileで実行します。共通化するのは比較に使う元座標・条件・証拠です。実施段階は、PySRの探索木の目的値、ParFamの族・係数fit、TorchSISSOの制約付き記述子solve、E2Eの提案後の係数fit、PhySOのreward前の係数fitと、それぞれの実績を参照します。有限点での適合と費用は各候補・試行に結びます。[profileと手法](../containers/profiles.json)・[classicの固定依存](../containers/requirements/classic.txt)・[E2Eのビルド](../containers/Dockerfile)

### 4.1 PySR

公式のoperator、入れ子、引数サイズ、実行予算、Hall of Fame、`TemplateExpressionSpec` に接続します。式木と外側parameter vectorを取得し、固定literalと自由係数を区別します。自由係数が既定のwildcardで出る場合は保存時に共通の厳密次元補完を行います。 [PySR固定版](https://github.com/astroautomata/PySR/blob/v2.7.2/pysr/sr.py)

基盤の元座標予算gateとhard応答は違反時にfitnessをInfにし、soft応答は有限罰則を加えます。単位softは公式penalty、hardはfitnessでの厳格化です。templateはslotの実木・演算と仮引数や出力の次元を全体式fitnessの計算前に検査します。共有slot、独立slot、固定/自由な外側係数を同じ元yへの全体目的で扱います。 `unit_search:true` は既定でhardへ解決します。templateと真の変数subsetの併用は拒否します。 [Julia固定版の次元検査](https://github.com/astroautomata/SymbolicRegression.jl/blob/v2.7.2/src/DimensionalAnalysis.jl#L219-L245)

明示guard付きtemplateは固定版の `loss_function_expression` に全体式と各呼出しを渡し、Train全行と探索に入る有限応答点でguardを評価します。外側自由係数の共同fitにも同じ条件を使います。この経路ではbatchingを無効にします。`response_mode: filter` の応答検査は引き続き後段で行います。固定入力で既に矛盾するguardは事前に検出します。任意の連続域におけるguardの成立には別の数学的根拠が必要です。 [PySR固定版の全体目的関数](https://github.com/astroautomata/PySR/blob/v2.7.2/pysr/sr.py#L360-L365)

外側自由係数の片側・両側boundsは、固定SymbolicRegression 2.7.2とOptim 2.2.2に接続し、全Trainの共同fit、変異、再始動、差分評価で維持します。境界ありのnative乱数初期化・multiprocessingは未対応です。`optimizer_f_calls_limit` は各開始点の評価数を制限します。基盤既定はserial/deterministicで100 iterations、8 populations、population 40です。中断回収の対象はrun identityと同世代のCSVを照合できる通常式です。対応演算の入れ子逆数を含むraw算術の照合には公式Julia式木からの独立検査も使い、CSV-only回復は別の証拠区分です。 [PySRの変換と設定](../pkgs/symbolic/src/ml_platform_symbolic/engines/pysr.py)

### 4.2 ParFam

採用版は `e10379a0e19238b50178492c48da0d0444d4898f` の連続関数族探索です。`fixed` と `up_to` で探索する族が異なり、後者は低次数族を含みます。元座標の複雑度はfit前に判定し、hard応答は係数fit、pruning後のfit、族評価に適用します。soft応答と探索時の単位誘導は未対応です。基盤既定はmaxiter 50、repetitions 1です。Trainの受領、winner調整の5,000行上限、native内の80/20と共通Selectionを別に記録します。 [固定依存](../containers/requirements/classic.txt) · [ParFamの実装](https://github.com/Philipp238/parfam)

`max_family_fits` は元座標予算などの事前条件を通過したnative順のfit予定を先頭から制限し、開始点の反復も予定一件に数えます。基盤の固定版パッチが予定、fit開始、fit返却、winner比較に届いた件数と実際の停止原因を取得します。部分返却があれば候補と停止理由を保存し、予定完遂と時間・評価上限を区別します。 [当初の固定版の実行順と停止](https://github.com/Philipp238/parfam/blob/e10379a0e19238b50178492c48da0d0444d4898f/src/parfam/train.py#L1261-L1319)

`sparse_polynomial` を指定した `up_to` では、基盤の拡張として、指定次数以下の非線形単項式を `max_nonlinear_terms` 件まで含む多項式族を列挙します。`max_affine_terms` で一次項数の上限を指定し、`include_intercept` で切片の有無を選べます。省略時は全一次項と切片を含みます。既存の族と重なるものは共用し、追加族数が `max_families` を超える指定は実行前に拒否します。元座標AST上限を通った族を指定の時間・探索予算内で訪れ、固定ParFamの係数fit・枝刈り・winner調整を使います。単項式の列挙は残次数を使って範囲を絞り、nativeの順序・係数対応を保持します。列挙した族と実際にfitした族は実行記録で区別します。対象は `add` と `mul` を許す外枠なしの多項式族です。 [実行設定](../benchmarks/README.md#疎な多項式族の比較)

既知外枠で対応するのは単一shared-slotと固定外側係数です。同名の呼出しは全体式で同じ関数を使い、元yに対するfit・削減を維持します。複数slot、自由外側係数、nested、input map、templateとsubsetの併用は事前拒否します。非有限autogradはそのlocal fitの失敗です。pruningが失敗したときは直前の完了係数を保持します。通常族と既知外枠で厳密実数の除算と演算の無効性を行単位に適用し、同じ係数fit・族評価・簡約・保存ASTへつなぎます。これは固定nativeへの基盤拡張です。回収は完了済み族またはnative選定済みwinnerの保存範囲です。 [ParFamの実行と回収](../pkgs/symbolic/src/ml_platform_symbolic/engines/parfam.py)

### 4.3 TorchSISSO

特徴展開、SIS、記述子の組合せ、線形fit、残差更新を使います。元座標の記述子予算は内部標準化前、組合せ予算はsolve前に適用します。同じ位置順・重複・候補集合をstream処理します。64 MiBは一括solveテンソルの調整目安です。hard応答はLP/SLSQPに渡し、同じsolve内の可逆な係数尺度変換から元係数へ戻して、元条件で再確認します。既定は `n_expansion=2, n_term=3, k=10, dimensional=false` です。 [TorchSISSOの実装](https://github.com/PaulsonLab/TorchSISSO)

`dimensional=true` はtarget次元の記述子を選び、係数は無次元、切片はtarget単位です。事前の有理線形包検査は、実際の入力次元からtargetへ到達不能と分かる場合の拒否に使います。線形包に入る候補が実際に出るかは演算と展開深さで決まります。

既知外枠は `dimensional=true` の固定affine外枠で、単一shared slotを扱います。単一呼出し、同一引数での反復、別の変数を渡す複数の一入力呼出しに対応します。既知の有限倍率は呼出しごとに指定でき、符号も保持します。元観測一行ごとに各記述子の倍率付き和を作り、固定加算項を除いた元yへ当てます。倍率和がゼロならslotの切片は全体式から消え、切片を代表値0に固定して、原点を保持するSISと疎線形solveを使います。再構成した全体式で元AST予算・値・単位・hard応答・無効性を照合します。自由外側係数、独立複数slot、nested、未対応の複合引数、map/subset、softはこのtemplate経路の対象外です。 [TorchSISSOの実行と元式への変換](../pkgs/symbolic/src/ml_platform_symbolic/engines/torchsisso.py)

### 4.4 E2E

公式commit `c4144c99d078dd611795338e24fb3da49a32b9d8` のmodel1から式と係数を提案し、NoRef/BFGSを使います。全Trainの固定正規化、200行以下のbag、microbatch生成、native順位と重複除去、全TrainのBFGSを区別します。 `max_train_rows=1024` は受入上限で、nullを明示すると全行を使用します。基盤は生成にprefix構文、変数、元座標予算、既定operator maskを伝えます。 [E2E固定README](https://github.com/facebookresearch/symbolicregression/blob/c4144c99d078dd611795338e24fb3da49a32b9d8/README.md)

hard応答は数値照合を通った提案の係数を元yでSLSQPによりfitする段階に作用します。NoRef/BFGS原本とfit variantを別状態として保存し、hard fit未実施の原本は同じ探索要求の代表には不適格です。既知外枠は固定非零 $a$ と、全入力の同順列を受ける単一slotを持つ $y=b(X)+ah(X)$ に対応します。working量は明示unit 1です。既知項の有限性と元yの復元を確認してslot観測を作り、保存時は全体式を元yへfitします。外枠・換算込みの元AST予算とslot局所上限を維持します。

任意の `rational_domain_admission` は、一入力の有理AST・有限点hard応答searchに限定します。 `column`、`interval`、`max_calls`、`max_total_operations` を宣言し、実訪問した改善係数の保持と最終受理で、指定閉区間の全中間分母非零を厳密に確認します。証明予算は最終再検査も含みます。decoderの生成やSLSQP目的には有限点の既存条件が作用します。保存された証明は区間・単位・固定式hashに帰属します。比較時再fit、他手法、filterとの併用は未対応です。固定式に対する共通の `rational_interval` は[別の解析要求](#固定式の閉区間を検査する)です。 [E2Eの実行と変換](../pkgs/symbolic/src/ml_platform_symbolic/engines/e2e.py)

### 4.5 PhySO

公式のRNN生成、定数fit、reward、更新を利用します。 `PhysicalUnitsPrior` に入力・出力・固定/自由定数の次元を伝え、元座標予算のweighted prefix priorを加えます。hard応答は完成して単位適格な候補にSLSQPを適用し、元条件と予測を確認して定数を戻し、rewardと更新に伝えます。このfitは公式LBFGSからの基盤拡張です。soft応答は未対応です。 [PhySOの公式機能](https://physo.readthedocs.io/en/latest/r_features.html)

既知外枠では公式 `candidate_wrapper` を使って一つのnative programと係数を共有し、元yへの全体fitとrewardを計算します。外側固定係数、元schemaと同じ仮引数名・順序・単位、変数leafの呼出しに対応します。strict-real中間maskと非有限勾配の検出は固定sourceを確認したsequential worker内の基盤拡張です。独立した複数slot、自由外側係数、nested、複合引数、map/subset、templateのrootn、reentrant利用は範囲外です。

基盤のlightweight既定はconfig0由来のbatch 128、epochs 5、max_n_evaluations 2,000です。設定はpreset、lightweight値、明示options、元座標/演算prior、CPU/threadの順で解決します。elite数が0の設定は拒否します。 `max_time_step` の既定は元座標のmax_nodesと同値で、明示値は系列容量とHardLengthへ伝えます。元式やslotの予算は別に保持します。完走して正のrewardの候補がなければ候補なしと記録します。 [PhySOの実行と報酬](../pkgs/symbolic/src/ml_platform_symbolic/engines/physo.py)

### 4.6 共通の変数制限と任意経路

`allowed_variables` は宣言された元の入力列名を解決し、実際にnativeに渡す列を元schema順に射影します。元列IDと全schema上の共通定義域・stencil・保存推論を保持し、単位誘導はnativeへ渡る列とtargetで検査します。template併用の境界は各手法の節に従います。

`mean` と `linear` は比較基準、`dictionary` は辞書からの候補探索、`known_form` は既知式の係数推定、`template_enumeration` は有限AST文法を担当します。このほか、ProGEDは `classic`、PSEは `gpu`、Flash-ANSRは `flash`、RASRは `rasr`、PySIPSは `posterior` で任意に選べます。SPDML連携と明示登録する外部手法は必要な場合に選びます。[実行profileと対象手法](../containers/profiles.json)・[手法の実装](../pkgs/symbolic/src/ml_platform_symbolic/engines/)・[SPDML連携](../pkgs/spdml_layer/src/ml_platform_spdml/symbolic.py)

`requirements.equation_template` のslotを空にすると `known_form` が未知係数を元yに対してTrainでfitします。rootの `guards` は全体の変数・係数・既知成分、slotの `guards` は仮引数と呼出しの出力を参照します。共有slotでも各実引数にguardを展開します。未知slotを含む明示guardをPySRの全体fitness・共同fitへ渡し、他手法で指定段階へ伝えられない組合せは事前に拒否します。保存した式は演算の自然な定義域と明示guardを保持します。

### adapterを追加・変更する

共通演算で表せる明示式を返す手法なら、次の順で接続します。既存の評価・代表選択・発行・CSV予測が同じ式と条件を受け取るところまでを一つの対照にします。

1. **登録と実行環境を決める。** 組込みは `engines/registry.py` の `ENGINES` と対応profile、必要な固定依存・資産を更新します。外部パッケージは初期化関数から `register_engine(name, module)` を呼び、SDKは `register_runtime_extension`、通常ランチャーは `--runtime-extensions` で明示登録します。新しい手法に既存profileを割り当てるには `search.runtimes.<手法名>.profile` を指定できます。coreでの準備・比較と探索profileの両方が同じ軽量な登録を読める構成にし、重いライブラリは探索時に読み込みます。[手法の登録](../pkgs/symbolic/src/ml_platform_symbolic/engines/registry.py)・[拡張の初期化と指紋](../pkgs/symbolic/src/ml_platform_symbolic/domains.py)
2. **能力と制約の作用を宣言する。** 必須の `capabilities()` は少なくとも `requires_assets` と対応する共通 `operators` を返します。`discover(request, context)` は実際の探索を呼びます。入力依存の制限があれば軽量な `validate_request(request, context)` に置きます。runnerはreviewとworkerで同じ解決を使い、requestにはTrainの配列・行ID・重み、順序付き変数、単位・領域、演算、予算と `equation_template` が入ります。元データと作業用requestを分離し、手法固有の内部正規化・列射影を記録します。既知式は共有slotと外側係数を保ち、元yへの全体目的で接続します。[requestとcontext](../pkgs/symbolic/src/ml_platform_symbolic/engines/base.py)・[事前確認とworker](../pkgs/symbolic/src/ml_platform_symbolic/engines/runner.py)
3. **元返却と係数状態を保存する。** `checked_candidate` に試行内ID・式・requestと参照計算を渡し、構成式または派生式なら由来と該当する親を指定します。native原式は `native_output`、実入力は `native_input_context` に対応させます。照合した点表は共通処理が保存します。`DiscoveryResult` には結果状態と実際に行った仕事を記録し、中断時にも使える完了結果があれば `context.checkpoint` に渡します。通常終了と回収は同じ候補と受理規則を使います。[候補と返却](../pkgs/symbolic/src/ml_platform_symbolic/engines/base.py)・[snapshot](../pkgs/symbolic/src/ml_platform_symbolic/engines/progress.py)
4. **同じ根拠から比較・受渡しできるか調べる。** 通常の準備・探索・Studyに持込み式を加え、同一Selection行の予測差、適格性、元ASTと費用を確認します。検査点以外の有限値・無効点と保存後のCSVを、独立な参照式または固定nativeで照合します。拡張が共有するhelperは `__implementation_files__` で指紋に含めます。拡張domainを実行する受取側は、保存時と同じ実装を明示的に登録します。[インストールする外部手法の実行例](../examples/extensions/README.md)・[拡張と再読込の試験](../tests/test_runtime_extensions.py)

探索手法の実装だけを変えた新規タスクは、既存の凍結Trainで再判定できます。同じ拡張が実行域も提供していればその指紋は領域の意味に含まれます。新実装の領域を採る場合は新たに準備します。追加解析の拡張は `register_evaluator` で解析名・axis・options・実装moduleを登録し、保存された要求・対象・答え・未回答を発行へ渡します。[評価器の登録と要求解決](../pkgs/symbolic/src/ml_platform_symbolic/equation_evaluation/api.py)

`DiscoveryResult.candidates` が直接公開する主な可搬結果は一つずつの明示式です。式集合や陰関係には既存のStudy取込・実行viewがあり、PySIPSの重み付き集団にはnative成果物の専用読取があります。異なる種類の主結果を直接返す手法では、何を予測・比較できるか、重み・分岐・残差の意味をどの保存形式で保持するかをその利用課題ごとに決めます。[実行view](../pkgs/symbolic/src/ml_platform_symbolic/execution_views.py)・[重み付き式集合](../pkgs/symbolic/src/ml_platform_symbolic/ensemble.py)・[手法を接続する設計判断](analysis_product_design.md#探索手法を接続する判断)

## 5. 比較・追加解析・結果の保存

### 観測比較と固定監査

Studyは式状態、共有出典と適用条件、数値行・観測配列を個別に照合して読みます。組込み評価の親とworkerは対象と明示された参照式、および使用する配列を開きます。保存係数点の数量を計算する場合は観測値の展開を要しません。

`comparison_risk` はすべての点予測指標に共通する行等重みまたは群等重みを代表選択前に固定します。設定は `aggregation` と群等重みのときの `group_column` です。二式の誤差平方差は対比較で定義と二乗単位を持つ数量として保存します。二式比較には観測、両式の予測・有効性、Studyで固定した行／群の規則を渡します。群等重みは部分集合内の各群で配分し直します。全行と部分集合の誤差平方差・有効性・重みの根拠を保存します。安定性実験の図表は親の凍結した観測条件から選択指標を読みます。通常比較と安定性実験は公開座標への換算を共有し、符号つきbiasには差の尺度、誤差と分位には尺度の絶対値を適用します。対象行・群を先に確定し、候補のmask、有効行数、群数、分母を保存します。比較のweightsはfit、測定共分散、尤度には使いません。RMSE・MAE・R²・絶対誤差95%点、残差bias・絶対誤差分位・宣言閾値超過率、全行中の有効率、適格性、native目的、元AST複雑度にはそれぞれの意味があります。

標準比較は、同一試行・適用schema・比較条件の中で、適格かつ有限なSelectionの主指標（既定RMSE）が最小の候補を代表に固定します。同値はID順です。同じ群の全保存候補から元ASTノード数と選択指標の非優越候補を求め、代表より簡潔な適格な対案を選べます。座標が有限な非Pareto点も、比較できなかった候補の状態も残します。`cross_method_pareto=True` は手法をまたぐ追加診断で、共通schema・要求・評価条件・seedごとに支配関係を保存します。`compare_equations` に複数対象を渡す場合は `by_method=True`、対象集合 `pair_ids`、順序付き `pairs` のいずれかを選びます。[代表と監査](../pkgs/symbolic/src/ml_platform_symbolic/selection.py)・[比較・ペア・Pareto](../pkgs/symbolic/src/ml_platform_symbolic/equation_comparison.py)

順序付き二式を比較するときは、同じ観測の予測差と二乗誤差差を保存します。差の向きは左式−右式、残差は観測−予測です。予測の共同有効性、差と二乗誤差差の表現可否を分けます。群・指定層・領域・Trainの各軸範囲の区分も比較処理で保存します。公開単位へ換算するときは符号付き差にscale、幅に絶対scale、二乗差にscale²を適用します。ensembleはworking集約後に一度公開換算し、member分布とnative working分位の違いを保ちます。

Final・外部観測は観測を開く前に、元比較・対象ID・同じ順序付きペアを凍結します。全候補、明示対象、方式別の固定代表、採用した一式の範囲を、凍結poolと比較hashで照合します。用途閾値を指定した監査では、指定領域や層での全行の有限予測、指定誤差の上限、対照に対する最小改善幅を個別に扱います。空領域や無効予測のある比較は理由付きの保留です。 `selection._score_frozen_pool` が露出記録と観測・予測・mask・指標・監査保存を共用します。監査readerは `audit.json` と `predictions.npz` の相互binding、役割、行、指標、履歴を照合します。通常発行と持出しはその監査を直接参照します。用途の採否は同じ観測監査と結び付けられますが、監査で変更されません。

採用確定では開封前に対象を `frozen_pool.json` に固定し、受取側で使う式を `prediction.json` に保存します。`result_summary.json` の指紋で式・確定結果と元の採用判断を照合します。相対閾値には対照式、範囲と単位、同一行・同一重みの両RMSE、共同有効数、対照−対象の改善幅を保存します。開封前に、相対閾値では両式の比較域全行、絶対閾値では有効な予測行、明示した陰関係の残差では凍結入力条件を満たす行について実行可能性を確認します。閾値付き予測監査で残差だけが計算可能なら目的値を開きません。採用した式はFinal未採点でもその理由とともに受け渡せます。

外部観測には同じ凍結比較、実単位、表hash、行ID・群IDの重複検査、元target domainの確認が必要です。元観測とは別の出典・履歴を保存します。IDの非重複から統計的独立性や学習時の未露出は分かりません。Trainの各実行座標の最小・最大は外挿を記述する目安で、共同分布の支持には別の根拠が必要です。 [共通の実行と監査](../benchmarks/README.md)

`audit STUDY --comparison COMPARISON` は方式別の固定代表を、`audit STUDY --decision DECISION` は判断が固定した範囲を監査します。SDKの対応は `score_representatives` と `audit_hypotheses` です。適格な対象や必須対照がなく観測の開封前に止めた場合は `AuditUnavailable` に理由を出します。観測アクセスは共有台帳で追跡し、発行物の有無だけから履歴を決めません。ベンチマークの独立参照は保存比較と内部Finalの保存監査を使い、元表・splitの指紋、行IDと元の読み値、対象範囲、maskを照合します。[採点と集計](../benchmarks/README.md)

### 追加解析と保存回答

`evaluate_equations(study_dir, request, *, run_dir)` は、凍結Studyを入力に `quantity`、`quantity_difference`、`group_fit`、`interval`、`measurement`、`interpretation`、`effects`、`structure` または明示登録した解析を解決します。用途の前提はStudyに固定し、後から行う解析は独立した要求として保存します。`required_answers` は回答ID・対象状態・根拠範囲の成立、`quantity_tolerances` は数量区間の幅を照合します。[評価要求の解決](../pkgs/symbolic/src/ml_platform_symbolic/equation_evaluation/api.py)

`read_evaluation_result` は保存manifest、request hash、元対象とfit後状態のbinding、同じ数量・推論条件・観測行の整合を保存データで照合します。 `observation_context` は観測種別、出典、データ・分割・prepared hash、利用可能な区画と行・群、作成時の露出を保持します。実際に使った区画は各回答から分かります。単独の解析結果を読むときも、この文脈と実使用を区別します。

数量点、推定区間と式のみの解析は、計算側で要求項目・式状態・回答ID・未回答理由・根拠位置を確定します。順序付き比較は分析側で左右の回答IDと解析の指紋、実データの位置を固定します。通常発行と持出しはこの参照から条件、基準fit、区間端点と詳細を表示します。Studyの候補一覧・用途判断・校正は出典の指紋を照合し、必要な値だけを選択読込します。

`interpretation` は式構造、guard、working部分式値、指定した応答・断面を保存します。サーフェスは軸と固定条件の原値・実単位を凍結Predictionに渡し、四点差の各項を個別に判定します。表示用軸はその後で作ります。二式の数学比較は `math.compare` の右subjectを同じStudyから固定します。独立した `analyze_formula` では右式宣言を閉じた参照として保存します。持出しで要求を再束縛する場合は左右のsubjectを対応させます。AST/schema照合、有限点の近さ、共通実定義域の数学的同値、明示領域での代替可否、係数族は別々の根拠に結びます。

比較する量の名前・roleが共通し、座標対応を凍結できる式は比較座標を使います。既存の厳密処理が扱えるアフィン共同領域、元条件上の厳密可逆が確認できるchart、有限hard等式の可行性を比較に適用します。正の許容幅は帯域として扱います。観測比較の `execution_probe_difference` は保存maskの差と作業点を指し、実数の命題は明示数学要求の回答に属します。再入力に使える公開点は凍結した座標の往復で確認します。

手書き式を初めてStudyへ登録するとき、元のProblemで探索作用とhardを指定した応答条件は、解決した元座標・適用範囲・要求参照を式の宣言前提に保存します。この前提は受渡し後の再fitにも適用します。元のnative探索で作用した条件や別のStudyで観測とともに作用した条件は、適用段階の記録として保存します。係数族の厳密判定は、宣言前提を証明側で表せる範囲です。

経路・断面は公開列と単位、固定値、範囲、方向、換算と点を明示し、共通のPredictionで有効性を判定します。両式の応答・差・微分・部分式の比較は対応する同じ経路を参照します。観測分布に基づくALE/RHALEには効果とともに支持・分散を保存します。 `effector` 0.6.0の `zero_integral` は有効feature範囲の等間隔区間での中点平均を基準とします。

### 式のみの解析と派生式

持込み式のJSONでは、入力軸および目的変数の十進境界を読込時に分離し、原制約と数値実行用の端点を凍結します。比較相手を同じファイルに記述した場合も同じ読込を使います。公開行の所属は元の読値と元制約、目的値の判定は実際に計算した数量と元の範囲を使います。受取側の列仕様と報告表は同じ軸範囲から作成します。


`formula` は観測を持たない式宣言と数学解析、 `bind-formula` は値が揃い可行な式を数値Predictionへ結ぶ入口です。working座標で式を宣言し、数値queryには公開単位を使います。未値係数があっても、式、元guard、固定/自由/共有係数、可行集合を宣言できます。変形した式は、元領域・係数ID・条件を保つ別状態として保存し、観測で再fitした状態と区別します。

`properties` は定義性、符号、単調性、値域の限定した要求を扱います。 `whole` は宣言域全体の定義を含み、 `admissible` は元guard後の実数域です。単調性は同じ係数と他入力を固定した順序対の命題です。導関数の符号を使うには連続区間や微分可能な内部などの前提を照合します。反例は対象領域と実行条件を満たす入力・係数点を伴います。有限点の差、十分条件を確認できないこと、元の主張の反例は異なる状態です。

元の演算条件から実定義域を構成し、通常powの負底での整数指数、明示rootn、非整数べきの実枝を区別します。計算した導関数の形式、古典導関数としての成立域、除外点、保留は別に保存します。積分と片側極限では元guard、開閉境界、近づく方向、存在する接近経路を確認します。広義積分は除外点が有限と確定し、その点の局所収束条件を確認できる範囲に限ります。公開表示の正確な原点・換算・式を保持し、元要求の計算座標とは別に示します。

数量 $Q$ の元の機能的定義と計算用の表現を分けます。族全体では未確定でも、保存係数点を代入して証明できた点値を保持できます。元条件、有限点hard応答と厳密代入できる場合の帰結、追加Studyの条件を元の適用段階・座標とともに保持します。元の可行集合の非空性・反例点の所属が不明の場合は保留です。外側集合上で成立した十分条件には実際に証明した範囲を添えます。厳密反例は係数・入力のworking/publicの値、単位、role、元式とschemaへの参照を保存します。

### 経路・格子・構造の追加要求

一つの公開入力だけを動かす `paths` では `analytic_orders` で一階・二階の解析偏微分を指定できます。数値差分の `derivative_step` は別の指定です。 `local_exponent` は正の入力差 $x-x_0$ と出力差 $f-f_0$ が成立する点で、保存された一階微分を用いて $(x-x_0)(\partial f/\partial x)/(f-f_0)$ を求めます。 `horizontal_scale: "log"` は動かす入力が一つで、保存する公開入力値がすべて正の場合の表示指定です。 [経路の入力と計算](../pkgs/symbolic/src/ml_platform_symbolic/equation_evaluation/backends/interpretation.py) · [数値処理](../pkgs/symbolic/src/ml_platform_symbolic/equation_evaluation/numerical.py)

`formula` と `interpretation` の `surfaces` は異なる二つの公開列、各軸の昇順の有限値2〜101個と単位、全入力の基準 `at` から格子を作ります。任意の `derivatives` は軸名を一つまたは二つ並べた重複なしの配列です。公開軸で古典的な接近が扱える明示スカラー式に対し、元予測が有効で元guard・領域・滑らかな枝を検査できた点の偏微分を保存します。coupled条件やchartで接近を確立できない場合などは無効理由を保持します。単位は出力の差単位を指定入力の差単位の積で割ったものです。`Δ(単位式)` は共通の単位解決で尺度と参照因子を引き継ぎ、原点を除きます。名前空間付きIDは `Δ('lab:temperature')` のように引用します。 `reference` を使う四点有限差は、基準を含む四つの値の差で、元の出力差単位を持ちます。 [格子の入力と保存](../pkgs/symbolic/src/ml_platform_symbolic/formula.py) · [偏微分の計算](../pkgs/symbolic/src/ml_platform_symbolic/equation_evaluation/numerical.py)

`interpretation.structure_patterns` は名前付きのASTパターンを、公開入力座標の値式のrootまたはsubtreeで照合します。順序付き演算、宣言変数、有限literal、係数と部分木の束縛を使い、同名束縛は同じ部分木を要求します。式成分と元AST上の位置を保存し、該当・非該当・照合不能を区別します。元guardの構造、数学的性質、物理機構を評価する問いには別の根拠が必要です。 [構文照合](../pkgs/symbolic/src/ml_platform_symbolic/expression_graph.py)

`interpretation.candidate_band: true` は二つ以上の明示IDと一つ以上の `paths` を要求します。同一の順序付き公開点・出力単位で、指定集合の全式が有効な点だけに最小・最大と母分散を保存し、候補IDと無効理由を保持します。幅は凍結式の集合に対する記述量です。Trainの帯は動かす一軸の周辺範囲を示します。確率的な被覆を問う場合は独立の校正根拠を使います。 [候補集合と経路の照合](../pkgs/symbolic/src/ml_platform_symbolic/equation_evaluation/backends/interpretation.py)

式のみの `formula.options.sobol` は、全公開入力の `independent_uniform` の範囲と公開単位、64〜8,192の2冪の `base_size`、uint32の `seed` を受け付けます。入力数を $d$、base sizeを $N$ としたとき、評価数 $N(d+2)$ の上限は131,072です。固定式・係数の下でscrambled Sobolの点を使い、Jansenの一次・総効果指標を求めます。数値実行できる式、設計全点で有効な予測、分解できる出力分散が必要です。結果の範囲は宣言した独立分布です。観測分布を使うALE/RHALEには観測に基づく別の条件が適用されます。 [実装](../pkgs/symbolic/src/ml_platform_symbolic/equation_evaluation/sensitivity.py) · [Jansenの一次資料](https://doi.org/10.1016/S0010-4655(98)00154-4)

| 要求 | 保存する量と条件 |
| --- | --- |
| `distance` | `domains` に既存の `kind`（`path` または `surface`）と `id`、必要な `derivatives` を指定します。共通有効点での予測差・解析偏微分差のRMSを、正の `output_scale` と微分入力の `input_scales` で無次元化します。両域を同じ色範囲で表示します。`structure: true` は公開値ASTの順序付き編集距離を別に保存します。 |
| `sensitivity_fingerprint` | 同じ `domains` と偏微分列、公開入出力尺度を使い、各式の一階・二階・混合偏微分の無次元RMSを保存します。対象全式の共通有効点、除外理由、分母を保存します。 |
| `disagreement` | `surfaces` の格子IDと、任意の `weights` を指定します。重みは明示対象に既定で等配分し、正の重みの式が有効な点で重み付き予測平均と母標準偏差を保存します。各式の有効性を保持します。 |
| `sobol` | 全入力の独立一様分布と公開単位、base size、seedを指定します。同じ設計のスクランブル済みSobol点とJansen推定を使います。無効試行があれば推定を未成立とし、無効点位置を保存します。 |

入出力尺度は `{ "value": ..., "unit": ... }` で宣言した公開座標の増分です。構造距離、点列上の距離、定義域付きの数学的同値は独立の根拠です。順序付き編集距離は同一構造を先に照合し、動的計画の作業量が200万セルを超えるペアは元構造の識別子と理由を保存します。制約の確認行列は要求・適用段階・条件を維持して、有限点での確認、証明、失敗・未評価を区別します。尤度図は `2 × ΔNLL` を図の座標とし、元の保存値および閾値・端点の根拠を保持します。

### 反復、測定計画、予測区間

`stability` は探索seedの変更とTrainの観測再標本化を明示した実験表にし、通常launcherの探索・fit・比較を共用します。子Trainの反復行と元IDを残し、元Selectionと座標を保持します。探索の計画に `structure_patterns` を指定した場合は、手法ごとの固定代表での一致を全予定runに対して数え、照合した元ASTの箇所、失敗・未実行・未判定を保存します。全件を判定できた場合に頻度を確定します。Finalはこの経路へ渡しません。

`measurement_requests` は将来のprotocol、有限候補点、測定列、誤差と費用を指定します。 `measurement_design` は実測Trainの基準fitを起点に、係数や数量の局所情報proxy、または仮想測定下での競合式再fitによる追加不一致を保存します。指定した仮想点・共分散と実測の出典を区別します。選択した条件は理由とともに `measurement_plan` へ保存します。

校正と被覆監査は、元観測のtarget数値化・単位換算・観測域判定を通常監査と共有します。元観測の受理と凍結式の有限実行を個別に判定し、対象行を維持します。行または群を単位に、宣言した十進の `alpha` から校正順位 `ceil((m + 1) * (1 - alpha))` を求めます。群スコアは群内の最大絶対残差です。順位が校正単位数を超える場合や無効行がある場合は、有限幅を確定せず理由を保存します。被覆監査は同じ保存マスク・単位と条件から行・群・指定層の分母を照合します。[校正・被覆・再読込](../pkgs/symbolic/src/ml_platform_symbolic/prediction_intervals.py)

### 比較・解釈・表示の現行境界

発行の入力は保存済みの比較・解析・監査です。`report_data` が要求項目と `answer_items`、式状態 `subjects`、元の回答・根拠 `attachments`、完全値 `sections.tables` を対応させます。数量には元の機能的定義と式別の計算表現、比較相手、元係数・基準fit・受理端点を関連付けます。回答が依拠した状態と実際に同梱した操作を同じ対象から引けるようにします。[回答と表示用データ](../pkgs/symbolic/src/ml_platform_symbolic/report_data.py)

| 発行する結果 | 共有するデータと図の意味 |
| --- | --- |
| 手法内の候補 | 同一探索試行と適用schemaの全保存行。元ASTノード数・誤差、保存Pareto、固定代表と簡潔な対案、費用。点が重なる場合も元行へ戻れる。候補を選んだ観測対予測・残差は `figures/methods/` |
| 固定式の比較 | 比較ペアと区画・同じ行を維持し、左右の式と係数・元条件、同尺度の観測対予測と残差を示す。観測対予測は等アスペクトと等値線、残差は観測−予測、予測差は左−右。区画・式、ペアごとの図は `figures/comparison/` |
| 予測距離行列 | 2式以上で全ペアのSelection出典・順序付き行・risk・差単位が一致し全行が有効な場合、保存した予測差RMSを使う。許容幅で正規化した場合は元値・単位も保持 |
| 追加解析 | 指定した経路の応答や偏微分、部分式、効果と支持、反復、数量の基準fit・端点など、その回答が保存した値だけを表示。無効点で帯を切り、推定区間と候補集合の幅の意味を区別 |

式記号 $f_i$ は固定比較の式状態を優先して共通カタログから割り当てます。図を選択した後も同じ対象は同じ記号です。短い式は組版して凡例または隣接欄へ、長い式は同じ記号と図に隣接する式欄へ対応させます。部分式 $s_i$ は各表示式の中で、公開座標の構文位置・演算・役割に結びます。削減前の式や除去した項は元の式・条件・符号付き項への参照を保持します。

図は英語のタイトル、軸、単位・尺度・目盛、式を示す凡例や直接ラベルを使います。正の誤差が広く分布する図では対数表示が可能で、ゼロを含む図は線形表示で全点を残します。HTML・独立SVGは同じ描画処理とローカルMathJax資産を使い、PNGはそのSVGから発行します。全精度の式・係数・guardは `equations.txt`、`tables/equations.csv` とHTMLに対応し、図索引が式ID・元行・出典を結びます。候補診断図は条件TXTと元表を共有し、指定した図のCSV/TXTを独立して発行できます。レイアウトや初期表示を変えても比較・採点・fitは保存時の状態を使います。[図の生成](../pkgs/symbolic/src/ml_platform_symbolic/figure_output.py)・[利用者向けの結果の読み方](user_manual.md)

### 保存形式と実行物

`execution_views.bind_view` は式・係数・適用schemaと、その状態で評価する操作を束縛します。Xだけの点予測の可否と理由は `hypotheses.point_prediction` が決め、評価・保存・通常発行・持出しが同じ判定を使います。探索由来の明示式は対応する受理済み式状態の指紋、式集合はメンバーの照合を確認します。明示式を新しいデータでfitしたときの係数状態・根拠は、親への参照と独立に保存します。[実行view](../pkgs/symbolic/src/ml_platform_symbolic/execution_views.py)・[点予測の受理と実行](../pkgs/symbolic/src/ml_platform_symbolic/hypotheses.py)

| 凍結した対象 | 受取先で使える操作と必要な条件 |
| --- | --- |
| 明示式、群別のfit | `Prediction.bind(record, schema, metadata)` またはStudyで束縛済みの `Prediction(record, metadata)`。群別なら元の群ラベルも必要。単位・役割の方針は `unit-relations-and-roles/v6`。保存済みファイルは `load_prediction` |
| 重み付き式集合 | 凍結したメンバー・重み・viewの平均または構造分位。各行で全メンバーの有効性を調べ、重みを付け替えない。校正済みの将来観測区間には校正の出典と順位が必要 |
| 陰関係 | `ImplicitRelation.bind`、`.save`、`load_relation`。残差には観測targetが必要で、元の残差尺度・guardを使う。宣言済みで実行可能な明示枝に限りXだけで予測できる |
| 未値係数の式宣言、原返却のみの記録 | 宣言された数学条件や検査記録を読む。数値式へbindするには必要な係数値・可行性を確かめる。原返却の非受理・実行不可の理由を保持 |
| 校正済みの予測区間 | `interval.json`、束縛済み `prediction.json`、校正指紋に結ぶ `coverage_observations.json` を使う。区間のみの持出しでも使用できる。再監査は校正・既使用行や群の履歴を新しい観測と照合 |

共通executorはworking座標の値と入力・式・target・領域の段階maskを保持します。`Prediction.evaluate` は公開座標を変換して値・maskを、`evaluate_rows` は全行の `valid`・無効理由・各軸の `training_range_status` を返します。陰関係は `residual_rows`、全行の有効性を要求する呼出しは `predict`・`residual` です。有限実行、Train各軸の範囲、共同支持、用途への適格性は異なる判断です。[点予測](../pkgs/symbolic/src/ml_platform_symbolic/hypotheses.py)・[陰関係と残差](../pkgs/symbolic/src/ml_platform_symbolic/implicit.py)

`predict_csv` はCLI・生成Python・対応する外部連携が共用する新入力の入口です。共通 `read_observations` でヘッダー、行幅、文字列IDを検査し、使用する数値列の原文字列を対象のPrediction・校正済み区間・関係残差へ渡します。物理換算を要する値は十進値のまま写像を適用し、結果をFloat64へ一度丸めます。 `inputs.csv` は実使用入力の原文字列、行順、 `sample_id` と明示IDを保存し、残差にだけ観測targetを加えます。 `predictions.csv`、 `prediction_info.json`、 `README.txt` と一単位で公開し、演算量、対象状態、由来hash、実入力と出力の単位、校正参照、行・無効理由を対応させます。指定pairは同じworking実行値の第二−第一を差単位へ変換します。

#### 保存物の版と参照

| 対象 | 現行形式 | 版・照合を所有する実装 |
| --- | --- | --- |
| Problem、準備、式AST | Problem 7、prepared run 6、equation 3 | [problem](../pkgs/symbolic/src/ml_platform_symbolic/problem.py)・[data](../pkgs/symbolic/src/ml_platform_symbolic/data.py)・[expressions](../pkgs/symbolic/src/ml_platform_symbolic/expressions.py) |
| 凍結候補pool、Study | hypothesis_pool 2、Study manifest 19 | [hypothesis_storage](../pkgs/symbolic/src/ml_platform_symbolic/hypothesis_storage.py)・[study_storage](../pkgs/symbolic/src/ml_platform_symbolic/equation_evaluation/study_storage.py) |
| 凍結Prediction、予測区間、被覆 | evaluated prediction 3、prediction interval 7、interval coverage 7 | [hypotheses](../pkgs/symbolic/src/ml_platform_symbolic/hypotheses.py)・[prediction_intervals](../pkgs/symbolic/src/ml_platform_symbolic/prediction_intervals.py) |
| 解析と明示Train fit | evaluation job/result 8、fit schema 7、profile question schema 7 | [評価API](../pkgs/symbolic/src/ml_platform_symbolic/equation_evaluation/api.py)・[estimation](../pkgs/symbolic/src/ml_platform_symbolic/estimation.py)・[question_results](../pkgs/symbolic/src/ml_platform_symbolic/question_results.py) |
| 数量・群・測定 | quantity.values/v1（quantity schema 3）、quantity.difference/v1、group.fit/v1、measurement.design/v2、finite measurement plan 3 | [quantity](../pkgs/symbolic/src/ml_platform_symbolic/question_results.py)・[評価backend](../pkgs/symbolic/src/ml_platform_symbolic/equation_evaluation/backends/)・[measurement_design](../pkgs/symbolic/src/ml_platform_symbolic/measurement_design.py) |
| 式のみの解析、構造反復 | formula.analysis/v2、formula.binding/v1、stability experiment 3・result 4 | [formula](../pkgs/symbolic/src/ml_platform_symbolic/formula.py)・[stability](../pkgs/symbolic/src/ml_platform_symbolic/stability.py) |
| 交差検証 | CV計画5・集計5 | [validation_plan](../pkgs/symbolic/src/ml_platform_symbolic/validation_plan.py)・[validation](../pkgs/symbolic/src/ml_platform_symbolic/validation.py) |
| 比較、固定監査、図表 | comparison 11、audit result 9、report view 18、output layout 22 | [selection](../pkgs/symbolic/src/ml_platform_symbolic/selection.py)・[report_data](../pkgs/symbolic/src/ml_platform_symbolic/report_data.py)・[report_storage](../pkgs/symbolic/src/ml_platform_symbolic/report_storage.py) |
| 持出しpackage | frozen_equation_result 20 | [portable_results](../pkgs/symbolic/src/ml_platform_symbolic/portable_results.py) |

`hypothesis_pool` は共通出典・探索記録・凍結schemaを内容の指紋付きで共有し、各候補の式・係数状態を独立に保持します。Studyは `study.json`、`evidence.zip`、`request.json`、`resolved.json` を一組で公開します。観測配列・式記録・評価行は索引から必要な部分を展開できます。準備・Study・比較・採用判断の外部参照は各保存先からの相対パスと指紋で照合します。別ドライブは絶対パスです。反復で派生した準備だけが抽出済みTrainと親Selectionを共有します。

`export_result(source, subjects={alias: selector}, run_dir=...)` は明示した式・係数状態と利用物を同梱します。名前付き式を渡すことと用途への採用は個別に保存します。`result_manifest.json` は `metadata/publication.json` と実行対象ファイルのSHAを持ちます。発行記録は根拠を読む入口 `metadata/report.json` と図表・全ファイルの台帳 `metadata/output_index.json` の指紋を結びます。受取側で一つの式や区間を実行するときは該当メンバーを、`load_result` は全体と保存回答・実行物の対応を検証します。数量の再実行手順は元の解析・回答ID・数量の定義・単位・役割・式状態に結び付けます。

`report_storage` は指定された回答・式・表の元行と欠測を取り出せる索引を所有します。一般の表は最大512行、診断の候補表は同じ候補・区画の最大1,024行ごとのブロック、根拠は最大4,000,000 byteの指紋付きブロックです。観測表は区画・観測順・観測値に対応し、元入力字面と単位を保持します。候補表が予測、保存残差とそれぞれの有効性・理由を所有し、図は対象状態・表・範囲・表示列を指定します。固定したペアの差は比較の保存値を使います。`export_figure_evidence` は指定図の論理行と対象の条件をCSV/TXTへ展開します。`read_report_document` は論理パス、`read_report_evidence` は選んだ対象・表に必要な範囲を展開します。`verify_report` は全ファイルの指紋を照合し、診断図の元表・列・行範囲を保存定義と突き合わせます。自己完結HTMLは同じ保存値を内蔵し、選択した対象に応じて根拠を展開します。[保存と指定読取](../pkgs/symbolic/src/ml_platform_symbolic/report_storage.py)・[発行と検証](../pkgs/symbolic/src/ml_platform_symbolic/reporting.py)

発行形式22では、図定義・モデル・添付解析の結果はIDから個別に引けます。保存層が各論理ブロックを独立に符号化し、同一内容を共有して上限4,000,000 byteのファイルへ順に格納します。索引にはファイル、開始位置、格納長、復号長、符号化と範囲のSHA-256があり、出力台帳はファイル全体のSHA-256を持ちます。指定読取は範囲とその指紋を、全件照合はファイル全体・範囲の連続性・各指紋を確認します。一つの格納ファイル自体が欠落すると、そこに範囲を持つ対象が読めなくなります。部分的に破損した場合は、健全な範囲の指定読取を続けられます。一括抽出は台帳と根拠索引を一度検証し、各図のCSV/TXTを書いた後にその図で展開した根拠を解放します。すべての指定図の書込後に出力先を公開します。

`report_pages` はID・論理パスを整列した索引の作成と読取を担当します。通常の葉は非圧縮で約8 KiBを目安に分割し、大きい単一項目は独立した葉に置きます。親は最大64個の子ページの範囲・復号長・指紋を持ち、索引全体には格納長と復号量の上限を適用します。指定読取は小さい発行記録を照合し、必要なページと科学的根拠の範囲を検証します。図表ファイルの台帳は一覧・全体検証用に別に保持します。全報告を復元するときは物理ファイルを一つずつ検証し、分割したブロックを元の順序へ戻してから組み立てます。指定読取と全件読取は同じ論理パスの復元処理を使います。

`list_subject_figures` は保存された図の対象IDと式記号の対応から、指定した式が載る図を保存順に返します。種類・区画・比較相手は元の図定義から取得し、点の表は展開しません。手法内の図では保存した試行のIDから条件・評価区画を引きます。候補一覧や別の試行の条件は、それぞれの所有項目に保ちます。全件照合では対象から図を引く索引を全図定義と照合します。[ページ形式](../pkgs/symbolic/src/ml_platform_symbolic/report_pages.py)

`publication` は発行先と同じファイルシステムで作業領域、排他、入力・生成コードの指紋、完了ファイルの検査と最終移動を所有します。`reporting` と `figure_output` が表・根拠・図の発行単位を指定し、`portable_results` が実行同梱物とmanifestを確定します。全ファイルを書き終えた後に公開し、中断時は同じ要求で内容照合して再開します。

## 6. 検証・運用

### 検証の層

| 層 | 確認する対象 |
| --- | --- |
| 入力・共通回帰 | 不正な要求、Train隔離、定義域の反例、可行性、保存再読込 |
| 固定native機構試験 | 実際の入力、制約の伝播、独立参照値、可搬式の値とmask |
| 固定比較実験 | 宣言された問題、分割、seed、予算における誤差、簡潔な対案、適格性、時間と完了状態 |
| installed・受取 | import元とsource/wheel/imageの同一性、元project・元観測のない隔離環境での利用 |
| 図表 | 数式、軸・単位、欠測、条件、図の元CSVと保存値、実在する利用物への参照 |

実行ごとに合格・失敗・skip・未実施と実装の指紋を確認します。機構試験、特定データの比較、対象用途での科学的支持は確認する範囲が異なります。現行の評価データと用途はデータ目録、実験のコマンドと採点はベンチマーク手順を使います。元表、split、Problem、Study planを準備した後、共通launcherと固定監査へ接続します。複数runの集計では明示した手法・seedが分母で、未開始・候補なし・未評価・未監査を含めます。 [回帰とnative試験](../tests/README.md) · [データ目録](../data/README.md) · [比較実験](../benchmarks/README.md) · [保存済み実行と適用範囲](validation.md)

固定の `core` imageが導入済みなら、リポジトリ直下のPowerShellで次の二つの対照を実行できます。一つ目は、試行を移した後の全候補・比較集合・nativeファイルの照合と破損検出。二つ目は、明示登録した外部手法・追加解析・保存後の再読込です。テストの書込先はコンテナ内の一時領域です。

```powershell
docker run --rm --mount "type=bind,source=$((Get-Location).Path),target=/work,readonly" symbolic-handoff:core python -m pytest -q tests/test_review_boundaries.py::test_published_trial_moves_with_its_native_files_and_bounded_pool tests/test_runtime_extensions.py::test_external_adapter_runs_discovery_analysis_and_portable_reload
```

### ストレージと保存失敗

共通JSON、候補JSONL、回収snapshot、Predictionは同じ親の一時ファイルへ書き、flush/fsync後に置換します。図表やpackageは私有stagingでinventoryと参照を照合してから公開します。既存の正常ファイル、原観測、固定split、履歴、全精度の式・条件・数値根拠はそれぞれの保存境界で保護します。PNGなどを再生成する場合も既存manifestから一部を直接抜き取りません。

launcherはホスト出力先と明示した追加領域、コンテナ出力・Linux scratch・rootの空きを別に観測します。 `--storage-reserve` は各filesystemへ残す空き量、 `--storage-check-root` は観測するホスト領域、 `--output-root` は専用出力先です。外部指定の出力領域を `/run-output` としてマウントし、nativeの一時領域は所有コンテナ内のLinux `/tmp` を使います。確認できる容量と将来の未知増分を実行記録に分けます。

実行状態はnativeとworker・コンテナの終了、OOM、timeout、`storage_error`、`storage_capacity` を区別します。ランチャーは所有するコンテナの停止と削除を確かめ、同一imageで完全性を照合した完了済みsnapshotから回収を試みます。容量停止後は後続手法を実行しません。記録の保存にも失敗した場合は復元した範囲を残します。[所有するプロセスと実行記録](../scripts/run_linux.py)・[回収と発行の仕様](#native返却と数値受理)

### 配布・更新

固定profileの定義は `containers/profiles.json`、依存は `containers/requirements/` です。固定profileを更新して共有し、同じ実行の各stageは版とpath込みの共通payload指紋を照合します。profileごとのnative依存は別です。通常launcherは解決したimageに一時参照を付け、終了後に解除します。source・wheel・imageの同一性は版名に加え、manifest、ファイルhash、import元から確認します。 [profileと依存](../containers/profiles.json)

source exportは `scripts/export_source.py` のallowlistで、現行sourceと指定された公開観測・由来・fixtureを収録します。実行結果、weights、ローカルruntimeとcacheは手元の別の資産です。lean offline bundleはLinux x86-64 / Python 3.11 / glibc 2.28以上向けの固定wheelhouseで、native探索、Julia、GPU実行、checkpointは追加導入が必要です。完成済み自己完結HTMLを読むための依存と、新しい図表を生成するNodeランタイムを区別します。権利、NOTICE、対象payloadは配布物のMANIFESTとTHIRD_PARTYで確認します。 [オフライン配布の手順](user_manual.md)

## 7. 根拠・参考文献

以下は手法の原理の一次資料です。基盤が採用した版・接続・適用範囲は第4節と固定依存、実行した範囲は保存記録に従います。

1. Miles Cranmer (2023), *Interpretable Machine Learning for Science with PySR and SymbolicRegression.jl*. [論文](https://arxiv.org/abs/2305.01582)
2. Philipp Scholl, Katharina Bieker, Hillary Hauger, Gitta Kutyniok, *ParFam — (Neural Guided) Symbolic Regression Based on Continuous Global Optimization*. [論文](https://arxiv.org/abs/2310.05537)
3. Madhav Muthyala, Farshud Sorourifar, Joel A. Paulson (2024), *TorchSISSO*. Digital Chemical Engineering 13, 100198. [論文](https://arxiv.org/abs/2410.01752) · [DOI](https://doi.org/10.1016/j.dche.2024.100198)
4. Pierre-Alexandre Kamienny, Stéphane d'Ascoli, Guillaume Lample, François Charton (2022), *End-to-end symbolic regression with transformers*. [論文](https://arxiv.org/abs/2204.10532)
5. Wassim Tenachi, Rodrigo Ibata, Foivos I. Diakogiannis (2023), *Deep symbolic regression for physics guided by units constraints*. ApJ 959, 99. [論文](https://arxiv.org/abs/2303.03192) · [DOI](https://doi.org/10.3847/1538-4357/acf8c0)

現在の設計を採用した理由と、検討段階の選択肢は設計記録に置きます。[試行と式状態の統合](analysis_design.md#試行と式状態の統合)・[手法を接続する判断](analysis_product_design.md#探索手法を接続する判断)・[検証結果と未確認範囲](validation.md)
