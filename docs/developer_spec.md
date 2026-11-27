# 関数同定基盤 開発者仕様書

この文書は `ml-platform-symbolic 2.2.0` の共通入力、手法接続、評価、保存の仕様を定めます。開発者が変更の影響を判断し、技術評価者が式と結論の根拠を確かめられるよう、実装上の担当と適用条件を各仕様に添えます。実際に走らせた構成、結果、未確認範囲は実行記録で確認してください。 [操作手順](user_manual.md) · [実行と検証の範囲](validation.md)

## 1. 背景と目的

関数同定では、係数に加えどの演算や部分式が観測を説明するかを調べます。探索法によって構造の候補、制約を適用できる段階、係数の推定方法が異なります。異なる手法の出力をそのまま並べると、観測行、単位、複雑度、無効値の扱いの差が、式の違いとして現れます。

本基盤は、探索式と利用者が指定した式を、同じ観測・変数・単位・既知式・要求の下で比較します。候補の観測誤差、簡潔な対案、要求への適格性、成立条件と応答、実行費用を辿れる証拠に結び付けます。観測のない式は数学的な定義域、数量、係数族の問いとして扱えます。用途への採用は、比較とは独立に許容条件と根拠を指定して判断します。手法の原理は一次資料、ここでの接続は固定依存とadapter、科学的な有用性は対象用途の評価に基づきます。 [手法の原理と接続](#4-5手法の原理と接続) · [開発方針](../AGENTS.md)

## 2. アーキテクチャと責務

公開入力から観測の分割、式の状態と評価条件を確定し、その内容を保存後の再利用まで伝えます。図は探索を伴う経路と持込み式の経路が評価へ合流する位置、観測なしの記号解析、固定式の監査を示します。

![公開入力、探索・持込み式、共通評価、数学解析、保存再利用の流れ](figures/architecture.svg)

### 処理順と信頼境界

1. **validate・prepare** で入力、単位、座標、固定分割、要求と各手法の実効設定を解決します。reviewとworkerは同じTrain値・行ID・演算部分集合・凍結座標で能力を検査します。通常launcherは対応する固定profileの実装指紋も確認します。
2. **discover・共通候補への変換** ではTrainだけをnative探索へ渡します。adapterは返却原式、全精度係数、実入力と照合根拠を保存し、受理できる式を共通候補へ変換します。未開始、失敗、回収不能も同じjob・summaryの発行境界で記録します。部分継続の選択は記録後の実行制御です。
3. **Study・compare** では探索結果または明示式を、固定された式と実行条件へ結びます。要件に沿って評価し、標準比較では適格な有限Selection RMSEが最小の候補を手法・seedの代表に固定します。同点はID順です。明示fitは別の式状態を作ります。追加解析は同じStudyと独立した要求を使います。
4. **用途判断・監査** では必要に応じて `choose` で許容条件と対象IDを確定します。固定済みの対象に対してのみ `finalize` または明示監査を実行し、観測の使用履歴と指標を保存します。標準holdoutでStudy作成後にFinal露出が増えた場合、同じ比較からの新しい予測採用には独立校正が必要です。
5. **出力・再利用** は保存済みの式、要求、答え、観測根拠を読みます。数値実行物は受理済みの凍結状態を明示して同梱します。式のみの解析は観測を介さず、数値実行が必要なときにだけ有限な係数値と可行条件を確認してbindします。

以下のmodule名は、別記のない限り `pkgs/symbolic/src/ml_platform_symbolic/` 内を指します。

| 担当 | 所有する入力・判断・保存物 |
| --- | --- |
| `config`、`problem`、`input_review`、`data` | 公開要求、CSV/ID/群、固定分割とTrainだけの準備。reviewとworkerでTrain requestを共用 |
| `units`、`operators`、`coordinates`、`domains`、`constraints` | 単位の凍結換算、演算条件、入力幾何、元領域と実行条件、単位・数量roleの検査 |
| `engines`、`scripts/run_linux.py`、`scripts/container_stage.py` | 固定native接続、事前拒否、実行状態、原記録・照合・回収と共通候補 |
| `execution_views`、`hypotheses`、`model` | 候補と条件を結んだsubject、同じ実行器での値と段階別mask、Prediction |
| `parameters`、`fitting`、`estimation`、`equation_evaluation` | 係数可行集合、明示fitと親のbinding、観測のある追加解析と科学的根拠 |
| `formula`、`question_results` | 観測なしの式宣言、条件を保つ数学解析、両経路で使う数量定義と個別回答 |
| `equation_comparison`、`metrics`、`selection` | 評価指標と比較、代表と用途の判断、固定対象のFinal・外部監査 |
| `hypothesis_storage`、`portable_results`、`report_data`、`reporting`、`figure_output` | 検証可能な共有出典と式状態、凍結実行物、要求・回答・条件と保存値の図表投影 |

### native返却と数値受理

`native_admission` は返却時の受理事実、`numerical_availability` は対象状態の数値実行の可否です。受理前のnative原モデルと実入力context、意味を確認した実数の数学宣言、数値受理済みPredictionを記録します。原記録には検査の段階、点、数値クラスを残し、未検査や保守的な非受理と実際の不一致を区別します。比較集合外に置いたaccepted返却も保存された数学解析の対象として扱います。

数学解析では、原native状態の `native_state` と現在の式・係数・schemaとの対応 `mathematical_state` を結びます。単独の数学成果に必要な原式・実入力・検査点・元schemaは `native_evidence` が保持します。数学的な解釈や別係数点でのfitは、新しい状態に応じた根拠を持ち、原nativeの数値照合は原状態に帰属します。

事前確認で解決した設定、実際に使われた探索段階、事後確認を別々に記録します。`profile_evidence.search_application` は要求と能力の対応を、`response_search` は共通stencil・罰則・boundsの数値処理を扱います。実効作業の根拠にはadapterが保存した `native_work` と完全なnative summaryを使います。

## 3. 共通意味の仕様

入力は `holdout` と `exploratory` の評価modeを持ちます。標準は固定holdout・1seedです。探索と係数fitはTrain、代表の固定はSelection、結果の採点は固定されたFinalまたは明示外部観測で行います。監査の証拠区分は `final_history` と保存した露出証拠から解決します。

### 3.1 座標・単位・複雑度

公開入力と出力の単位、式を計算するworking座標、手法内の座標を明示します。共通の変換は宣言された単位・幾何・校正に基づきます。手法がTrainで内部正規化したときは元座標の式へ反映します。`max_nodes` の共通尺度は、換算・固定外枠・共有呼出しを反映した元入力座標の値ASTです。native token数、working式サイズ、slot局所上限、guardと実行演算量は別に扱います。

`require_units` は共通評価の適格性、`unit_search` は探索での利用要求です。単位名は固定Astropy 7.2.3で解決し、次元の有理指数、scale/offset、角度とcycle、数量roleを `unit_coordinates.unit_resolver` と `unit_definitions` に凍結します。未知はnullです。SI外の独立基底は `astropy:` 名前空間に保持します。nativeにSI7を渡す入口では共通単位を射影できる範囲を検査します。PySRは `m,kg,s,K,mol,A,cd`、TorchSISSOは独立SymPy次元、PhySOは固定版の7要素ベクトルを用います。

同じ量の座標変換は、例えば eV から J、mmol/g から mol/kg へのaffine換算です。エネルギーから温度や標準流量からモル流量への関係は基準条件や定数を既知式に明示します。対数単位などの非affine換算はこの境界の対象外です。`value` と `difference` に別の換算を使い、差にoffsetを加えません。生の式宣言をbindする場合も共通 `quantity_conversion` で凍結し、既存の明示校正mapを保持します。 [Astropyの単位定義](https://docs.astropy.org/en/stable/units/combining_and_defining.html) · [文脈を伴う単位間の関係](https://docs.astropy.org/en/stable/units/equivalencies.html)

式の単位と `value` / `difference` は、共通演算規則で同じASTを後順走査して判定します。未知関数の仮引数・出力も `coordinate_role` を宣言し、各adapterへ同じslot schemaを渡します。例えばcoherentな無次元scalarとの積や、differenceをこのscalarで割った量はdifferenceを保持します。必要なroleを確定できない式はunknownとして必須条件には適格にしません。

未知係数の単位は、元AST・宣言単位・共有係数をSymPy 1.14.0の有理連立制約へ変換し、一意なものだけ補完します。例えば $y=a+bcx$ で $x$ が無次元、$y$ が m のとき、$a$ と $bc$ は m と分かりますが、$b$ と $c$ 個別は未確定です。数量に使う式の単位も元の推論解全体から帰結する場合に限って認めます。補完を元宣言・係数の数値識別と区別し、合成後の各状態と導出根拠を保存します。

### 3.2 式とdomain

portable ASTは許可演算と全精度係数のデータ表現です。演算途中の定義域と明示guardを保持し、相殺で隠れる `0/0` や不正なlog引数も有効にはしません。未知slotが形式引数を使わない場合でも、その非自明な入力条件を除けないexportは拒否します。

`coordinates.resolve_prediction_schema` が元候補とStudyの変数・target domain、数量role、列、単位、幾何を解決します。`record.applicable_schema` の `public_units`、`unit_coordinates`、`input_geometry`、`execution_domain` を式・係数・viewとともにsubjectへ結び、fit、校正、評価、Predictionが同じ条件を読みます。元のsource schemaと探索制約は由来に保持します。

affine membershipは宣言された物理atolとFloatの演算誤差を別に扱います。元点の所属をchart前に検査し、混合後の集合をboxで近似しません。次元削減に使えるのは厳密等式（atol=0）で、各観測の元working値をforward/inverseで復元できることも確認します。正のatolは帯域として残し、観測差を消しません。保存されたFloatをCSVから復元するため、数値はround-tripで読みます。

`regions`、`slices`、`derivative_steps` は公開入力の単位で解決します。共通Jacobianの分母は公開入力単位、出力はworking target単位です。自動刻みはTrain尺度・有限domain・表現可能なULPを使い、領域内の $h$ と $h/2$ の中心差分で数値的な整合を確認します。丸め支配や不一致は `jacobian_valid=false` として保持します。明示経路の一次・二次差、割線、数学的導関数はそれぞれの条件に対応します。

### 3.3 応答制約

![生成・探索目的と係数fit・共通検査の区別](figures/constraints.svg)

応答要求の既定 `response_mode` は `search`、enforcement省略またはnullはhardです。hardは各手法が宣言した対応段階で可行性を要求し、softは対応する探索・fitの罰則へ伝えます。明示 `filter` は事後対照です。各adapterの対応段階と未対応併用は[手法ごとの接続](#4-5手法の原理と接続)を参照してください。

探索用の明示点と独立監査点を分けます。自動domain点は宣言域、入力幾何、Train等から生成し、有限性とtarget.domainの検査に使います。応答boundsは元の宣言点と追加Studyの点にそれぞれ適用し、微分stencilの全点で元領域を検査します。soft応答の尺度は `input_map` 前の問題座標とTrainから定め、working stencil、刻みと許容差、凍結inverseを保持します。

`requirements.required_responses.sampling` または個別checkの `sampling` では、全featureの公開単位box、明示seed、1〜4096の2冪のSobol点数と0〜256のcorner予算を指定できます。cornersを含める指定では必要な頂点数を満たし、差分中心領域は空でないことを要求します。明示点は維持し、生成点同士の重複を抑え、宣言と点数を保存します。これは有限点での証拠です。

#### 固定式の閉区間を検査する

`interpretation` の `rational_interval` は、固定した式の一つの公開入力を閉区間で動かし、他入力を公開単位で固定する要求です。有理ASTと凍結係数・座標を厳密有理数で扱い、全中間分母の零点と、指定時は弱単調性を検査します。相殺前の穴、証明・反例・予算による未確定・対象外を保持します。結果の範囲は指定断面の実数演算です。

事前のstudy planに `required_rational_interval` がある場合は、同じ候補・実行subject・式hash・公開断面に結び付いた保存結果が必要です。`choose` は定義域の `safe` と、要求された弱単調性の `proven` を照合し、`finalize` はFinalを開く前に再照合します。有限精度での実行や観測の支持には別の証拠を使います。

### 3.4 fit・評価・識別性

`known_form` は未知slotのない `requirements.equation_template` に固定外枠と係数を宣言し、自由係数をTrainで推定する入口です。完全指定式のroot `guards` は本体と同じworking変数・係数・既知成分のscopeで展開します。未知slotを含むrootの明示guardとslotに別記した非空のguardは、現在のnative接続で伝播できないため拒否します。演算が持つ自然な定義域は保持します。

明示fitはprepared段階のhard/soft/filterを継承します。`fitting.fit_constraints` はhardなtarget.domainと応答をsolverに伝え、終了点を元条件で再確認します。soft応答は正規化した全Train MSEの罰則、filterとStudyで初めて追加した条件は事後確認です。solverの停止理由、有限な値、可行な解、大域最適性をそれぞれの根拠に対応させます。 `linear_deming` は2自由係数のaffine式と既知の独立・加法・等分散なx/y誤差に対応し、未対応の係数normやsoft応答、必須hardに反する解は拒否します。

`parameters` は固定・共有・bounds・normで指定する係数の可行集合を所有します。元nativeのnormと保存座標の `normalization_target` は別の記録です。結合制約に参加する係数は値ASTから参照されなくても保持します。solverのtrial評価と完成状態の受理を分け、保存する解は係数可行性を検査します。`estimation` は派生fitを元prepared・Train・列順・座標・要求・親状態に結び、intermediateや別条件を同じfitとして読みません。

局所識別の診断は `parameter_evidence_ids` に指定した係数点と尺度を対象にします。尺度行列を $D$、等式制約を $h$ としたとき、正則な可行接空間の基底 $Z$ は $(\partial h/\partial\theta)D$ の零空間に取り、予測感度 $J_{\theta}DZ$ をambient感度と分けます。活性不等式・未対応joint条件・数値分解能不足は保留です。rankやMSEで分解の一意性や大域の係数精度を判断するには、追加の根拠が必要です。

### 3.5 条件付き尤度と端点の根拠

数量 $Q$ は `quantities` に元の機能的定義、単位、roleを宣言します。構造が異なる式の対応は `definitions` にsubjectごとに明示し、元の定義と共通定義hashを保持します。観測を用いない点値・族の回答にも同じ数量定義を使います。区間要求 $I$ は `questions` で $Q$ のID、観測仮定、信頼水準、scopeを指定します。`quantity_tolerances` はその区間幅への用途条件です。scan範囲とsolver予算は解析optionsに指定します。既定は端点、独立自由係数の曲線が必要なら $Q$ の単位でstepを指定します。

`likelihood_profiler` は宣言した既知Gaussian誤差の下で、Train上の固定式に対し推定します。誤差の標準偏差は幅の単位変換を通し、変換前後で正・有限を要求します。性能条件と推定法は問いによって決まります。

| 観測モデルと条件 | 実装 | 推定対象 |
| --- | --- | --- |
| 一般のtarget/response hard条件がない `conditional_model` | Julia 1.11.7、LikelihoodProfiler 1.6.1、CICOBase 0.6.1の公式経路 | Xを固定したGaussian尤度、宣言係数box |
| target supportまたはprepared hard応答付き `conditional_model` | SciPy 1.14.1のSLSQPによる基盤拡張 | 最適点・profile・端点に同じ有限点条件を適用 |
| 保存された既知誤差affine familyの `latent_relation` | 同じ基盤拡張 | 宣言したx/y誤差とaffine族の潜在入力も再最適化 |

尤度を定義しないsoft応答を併用するprofileは拒否し、filterは事後条件として保持します。latent経路は元誤差・列・係数・fit bindingを照合します。異なる観測仮定は別jobです。曲線と端点は同じ解決済み数量を使い、内部係数尺度とユーザーの可行boundsを分けます。

端点の出典は尤度閾値交差、係数境界、可行領域境界を区別します。scan限界、局所停留、閾値未達、基準fitより良い端点が見つかった場合は、成立した端点として扱いません。観測・仮定・数量・保存係数と基準fitを照合し、全Trainの値・mask・誤差宣言・NLLを `fit_diagnostics` に記録します。SLSQPの `maxiters` は各solveの目的関数評価予算です。公式CICOの回数と別の費用尺度を持ちます。

一般非凸の候補端点は局所数値結果です。 `full` を要求した場合、係数にaffineな式・数量・有限点条件と既知Gaussian誤差には、元ASTの有理係数依存、元Float演算の前向き誤差、PSD双対下界を用いて外側包含を補足できます。誤差を有界にできる条件が必要です。元式・元条件で可行な `numerical_endpoints` と外向き丸めの `endpoints` を分け、採否は外側幅で判定します。証明用集合の最適点と元条件のwitnessを別に保存します。外側包含の範囲は宣言係数集合です。端点から統計的被覆、全入力域の制約、係数のjoint信頼集合を判断するにはそれぞれの根拠が必要です。

保存時は現行の質問schemaと推定方針を使い、元の数量、実際のfit、条件、受理した側の端点と未確定理由を読み出せるようにします。公式経路の確認は固定 `equation-evidence` profileで、隔離したinstalled package、独立な数理対照、Julia workerの実行記録、元native出力、保存再読込、Final隔離を照合します。 [試験の担当](../tests/README.md) · [実行と検証の範囲](validation.md)

## 4. 5手法の原理と接続

標準の候補探索は目的に応じて次の5手法から選びます。表の利用場面は各原理から得られる選択の目安です。対象条件での優位性は固定比較の結果から判断します。 [一次資料と実装の根拠](#7-根拠参考文献)

| 手法・採用版 | 公式方式 | 利用場面と境界 |
| --- | --- | --- |
| PySR 2.7.2 | 式木の進化と定数最適化 | 演算構成を広く探索し、精度と複雑度の異なる候補を比較する。探索と費用は予算・設定に依存 |
| ParFam `e10379a…` | 多項式・有理式・指定関数族の連続非凸最適化 | 想定した族の内部を比較する。宣言族、開始点、探索予算が範囲を定める |
| TorchSISSO 0.1.8 | 特徴展開、SIS、疎線形fit | 少数の記述子を組み合わせる。展開の資源、screening、次元到達性が範囲を定める |
| E2E 固定model1 | 事前学習Transformerの提案とNoRef/BFGS | 他手法と異なる提案分布を加える。CPU、1〜10入力、固定checkpointを使用 |
| PhySO 1.1.11 | 単位prior付きRNN生成、定数fit、rewardによる更新 | 次元情報を構造生成へ使う。定数の単位catalogと系列予算に依存 |

### 4.1 PySR

公式のoperator、入れ子、引数サイズ、実行予算、Hall of Fame、`TemplateExpressionSpec` に接続します。式木と外側parameter vectorを取得し、固定literalと自由係数を区別します。自由係数が既定のwildcardで出る場合は保存時に共通の厳密次元補完を行います。 [PySR固定版](https://github.com/astroautomata/PySR/blob/v2.7.2/pysr/sr.py)

基盤の元座標予算gateとhard応答は違反時にfitnessをInfにし、soft応答は有限罰則を加えます。単位softは公式penalty、hardはfitnessでの厳格化です。templateはslotの実木・演算と仮引数や出力の次元を全体式fitnessの計算前に検査します。共有slot、独立slot、固定/自由な外側係数を同じ元yへの全体目的で扱います。 `unit_search:true` は既定でhardへ解決します。templateと真の変数subsetの併用は拒否します。 [Julia固定版の次元検査](https://github.com/astroautomata/SymbolicRegression.jl/blob/v2.7.2/src/DimensionalAnalysis.jl#L219-L245)

外側自由係数の片側・両側boundsは、固定SymbolicRegression 2.7.2とOptim 2.2.2に接続し、全Trainの共同fit、変異、再始動、差分評価で維持します。境界ありのnative乱数初期化・multiprocessingは未対応です。`optimizer_f_calls_limit` は各開始点の評価数を制限します。基盤既定はserial/deterministicで100 iterations、8 populations、population 40です。中断回収の対象はrun identityと同世代のCSVを照合できる通常式です。対応演算の入れ子逆数を含むraw算術の照合には公式Julia式木からの独立検査も使い、CSV-only回復は別の証拠区分です。

### 4.2 ParFam

採用版は `e10379a0e19238b50178492c48da0d0444d4898f` の連続関数族探索です。`fixed` と `up_to` で探索する族が異なり、後者は低次数族を含みます。元座標の複雑度はfit前に判定し、hard応答は係数fit、pruning後のfit、族評価に適用します。soft応答と探索時の単位誘導は未対応です。基盤既定はmaxiter 50、repetitions 1です。Trainの受領、winner調整の5,000行上限、native内の80/20と共通Selectionを別に記録します。 [固定依存](../containers/requirements/classic.txt) · [ParFamの実装](https://github.com/Philipp238/parfam)

既知外枠で対応するのは単一shared-slotと固定外側係数です。同名の呼出しは全体式で同じ関数を使い、元yに対するfit・削減を維持します。複数slot、自由外側係数、nested、input map、templateとsubsetの併用は事前拒否します。非有限autogradはそのlocal fitの失敗です。pruningが失敗したときは直前の完了係数を保持します。保存時は同じ観測を混合/単独バッチで照合し、点ごとの値や無効性が他行依存する候補を拒否します。回収は完了済み族またはnative選定済みwinnerの保存範囲です。

### 4.3 TorchSISSO

特徴展開、SIS、記述子の組合せ、線形fit、残差更新を使います。元座標の記述子予算は内部標準化前、組合せ予算はsolve前に適用します。同じ位置順・重複・候補集合をstream処理します。64 MiBは一括solveテンソルの調整目安です。hard応答はLP/SLSQPに渡し、同じsolve内の可逆な係数尺度変換から元係数へ戻して、元条件で再確認します。既定は `n_expansion=2, n_term=3, k=10, dimensional=false` です。 [TorchSISSOの実装](https://github.com/PaulsonLab/TorchSISSO)

`dimensional=true` はtarget次元の記述子を選び、係数は無次元、切片はtarget単位です。事前の有理線形包検査は、実際の入力次元からtargetへ到達不能と分かる場合の拒否に使います。線形包に入る候補が実際に出るかは演算と展開深さで決まります。

既知外枠は `dimensional=true` の固定affine外枠で、単一呼出し、同一引数での反復、同じ固定非零倍率で一入力slotを二つの異なる変数に適用する場合に対応します。二変数の場合は各呼出しの同じ記述子を観測ごとに平均し、既知項を除いた観測を合計倍率で割って元の一観測を一行として扱います。再構成した全体式で制約と値・無効性を照合します。異なる倍率、自由外側係数、独立複数slot、nested、未対応の引数構成、map/subset、softはこのtemplate経路の対象外です。

### 4.4 E2E

公式commit `c4144c99d078dd611795338e24fb3da49a32b9d8` のmodel1から式と係数を提案し、NoRef/BFGSを使います。全Trainの固定正規化、200行以下のbag、microbatch生成、native順位と重複除去、全TrainのBFGSを区別します。 `max_train_rows=1024` は受入上限で、nullを明示すると全行を使用します。基盤は生成にprefix構文、変数、元座標予算、既定operator maskを伝えます。 [E2E固定README](https://github.com/facebookresearch/symbolicregression/blob/c4144c99d078dd611795338e24fb3da49a32b9d8/README.md)

hard応答は数値照合を通った提案の係数を元yでSLSQPによりfitする段階に作用します。NoRef/BFGS原本とfit variantを別状態として保存し、hard fit未実施の原本は同じ探索要求の代表には不適格です。既知外枠は固定非零 $a$ と、全入力の同順列を受ける単一slotを持つ $y=b(X)+ah(X)$ に対応します。working量は明示unit 1です。既知項の有限性と元yの復元を確認してslot観測を作り、保存時は全体式を元yへfitします。外枠・換算込みの元AST予算とslot局所上限を維持します。

任意の `rational_domain_admission` は、一入力の有理AST・有限点hard応答searchに限定します。 `column`、`interval`、`max_calls`、`max_total_operations` を宣言し、実訪問した改善係数の保持と最終受理で、指定閉区間の全中間分母非零を厳密に確認します。証明予算は最終再検査も含みます。decoderの生成やSLSQP目的には有限点の既存条件が作用します。保存された証明は区間・単位・固定式hashに帰属します。比較時再fit、他手法、filterとの併用は未対応です。固定式に対する共通の `rational_interval` は[別の解析要求](#固定式の閉区間を検査する)です。

### 4.5 PhySO

公式のRNN生成、定数fit、reward、更新を利用します。 `PhysicalUnitsPrior` に入力・出力・固定/自由定数の次元を伝え、元座標予算のweighted prefix priorを加えます。hard応答は完成して単位適格な候補にSLSQPを適用し、元条件と予測を確認して定数を戻し、rewardと更新に伝えます。このfitは公式LBFGSからの基盤拡張です。soft応答は未対応です。 [PhySOの公式機能](https://physo.readthedocs.io/en/latest/r_features.html)

既知外枠では公式 `candidate_wrapper` を使って一つのnative programと係数を共有し、元yへの全体fitとrewardを計算します。外側固定係数、元schemaと同じ仮引数名・順序・単位、変数leafの呼出しに対応します。strict-real中間maskと非有限勾配の検出は固定sourceを確認したsequential worker内の基盤拡張です。独立した複数slot、自由外側係数、nested、複合引数、map/subset、templateのrootn、reentrant利用は範囲外です。

基盤のlightweight既定はconfig0由来のbatch 128、epochs 5、max_n_evaluations 2,000です。設定はpreset、lightweight値、明示options、元座標/演算prior、CPU/threadの順で解決します。elite数が0の設定は拒否します。 `max_time_step` の既定は元座標のmax_nodesと同値で、明示値は系列容量とHardLengthへ伝えます。元式やslotの予算は別に保持します。完走して正のrewardの候補がなければ候補なしと記録します。

### 4.6 共通の変数制限と任意経路

`allowed_variables` は実際にnativeに渡す列を元schema順に射影します。元列IDと全schema上の共通定義域・stencil・保存推論を保持し、単位誘導はnativeへ渡る列とtargetで検査します。template併用の境界は各手法の節に従います。

mean/linearは比較基準です。 `known_form` は完全指定式の係数推定、`template_enumeration` はcoreの有限AST文法を担当します。任意profileと外部拡張は明示して選択します。 [実行profileと固定依存](../containers/profiles.json) · [実装の入口](../pkgs/symbolic/src/ml_platform_symbolic/engines/)

## 5. 出力・保存

### 観測比較と固定監査

`comparison_risk` は二乗誤差に対する行等重みまたは群等重みの集約を代表選択前に固定します。対象行・群を先に確定し、候補のmask、有効行数、群数、分母を保存します。比較のweightsはfit、測定共分散、尤度には使いません。RMSE・MAE・R²、残差bias・絶対誤差分位・宣言閾値超過率、全行中の有効率、適格性、native目的、元AST複雑度にはそれぞれの意味があります。

通常の比較は固定代表と、同一手法・seed・条件で元ASTの小さい適格なPareto対案を保存します。明示式の比較は指定した対象集合を使います。手法別の候補群は比較集合とは別に、同一Studyの手法・seed・適用schema・比較条件ごとの全保存行を保持します。各群で元ASTノード数と保存Selection RMSEの非優越候補を計算し、適格で有限な点をPareto判定に使います。有限の非Pareto点と描画不能な候補の状態も保存対象です。代表の固定点、個別の描画可否、Paretoは別の情報です。

順序付き二式を比較するときは、同じ観測の予測差と二乗誤差差を保存します。差の向きは左式−右式、残差は観測−予測です。予測の共同有効性、差と二乗誤差差の表現可否を分けます。群・指定層・領域・Trainの各軸範囲の区分も比較処理で保存します。公開単位へ換算するときは符号付き差にscale、幅に絶対scale、二乗差にscale²を適用します。ensembleはworking集約後に一度公開換算し、member分布とnative working分位の違いを保ちます。

Final・外部観測は観測を開く前に、元比較・対象ID・同じ順序付きペアを凍結します。用途閾値を指定した監査では、指定領域や層での全行の有限予測、絶対RMSE、対照に対する最小改善幅を個別に扱います。空領域や無効予測のある比較は理由付きの保留です。 `selection._score_frozen_pool` が露出記録と観測・予測・mask・指標・監査保存を共用します。監査readerは `audit.json` と `predictions.npz` の相互binding、役割、行、指標、履歴を照合します。既露出や履歴不明のFinalは独立評価とは扱いません。

外部観測には同じ凍結比較、実単位、表hash、行ID・群IDの重複検査、元target domainの確認が必要です。元観測とは別の出典・履歴を保存します。IDの非重複から統計的独立性や学習時の未露出は分かりません。Trainの各実行座標の最小・最大は外挿を記述する目安で、共同分布の支持には別の根拠が必要です。 [共通の実行と監査](../benchmarks/README.md)

### 追加解析と保存回答

`evaluate_equations(study_dir, request, *, run_dir)` は、凍結した観測、式状態、座標、比較条件を使います。 `quantity`、`interval`、`measurement`、`interpretation`、`effects`、`structure` または明示拡張を指定します。事前の用途要件はStudyで決まり、後から必要な解析は独立した要求として保存します。 `required_analyses` が照合するのは解析の完了です。科学的な支持や精度の要件は別に宣言します。

`read_evaluation_result` は保存manifest、request hash、元対象とfit後状態のbinding、同じ数量・推論条件・観測行の整合を保存データで照合します。 `observation_context` は観測種別、出典、データ・分割・prepared hash、利用可能な区画と行・群、作成時の露出を保持します。実際に使った区画は各回答から分かります。単独の解析結果を読むときも、この文脈と実使用を区別します。

`interpretation` は式構造、guard、working部分式値、指定した応答・断面を保存します。二式の数学比較は `math.compare` の右subjectを同じStudyから固定します。独立した `analyze_formula` では右式宣言を閉じた参照として保存し、受取時に元のpathを再読込する必要がありません。持出しで要求を再束縛する場合は左右のsubjectを対応させます。AST/schema照合、有限点の近さ、共通実定義域の数学的同値、明示領域での代替可否、係数族は別々の根拠に結びます。

経路・断面は公開列と単位、固定値、範囲、方向、換算と点を明示し、共通のPredictionで有効性を判定します。両式の応答・差・微分・部分式の比較は対応する同じ経路を参照します。観測分布に基づくALE/RHALEには効果とともに支持・分散を保存します。 `effector` 0.6.0の `zero_integral` は有効feature範囲の等間隔区間での中点平均を基準とします。

#### 経路・格子・構造の追加要求

次の入口と適用条件は実装を照合した範囲です。実行した構成と確認範囲は[検証記録](validation.md)に従います。

一つの公開入力だけを動かす `paths` では `analytic_orders` で一階・二階の解析偏微分を指定できます。数値差分の `derivative_step` は別の指定です。 `local_exponent` は正の入力差 $x-x_0$ と出力差 $f-f_0$ が成立する点で、保存された一階微分を用いて $(x-x_0)(\partial f/\partial x)/(f-f_0)$ を求めます。 `horizontal_scale: "log"` は動かす入力が一つで、保存する公開入力値がすべて正の場合の表示指定です。 [経路の入力と計算](../pkgs/symbolic/src/ml_platform_symbolic/equation_evaluation/backends/interpretation.py) · [数値処理](../pkgs/symbolic/src/ml_platform_symbolic/equation_evaluation/numerical.py)

`formula` と `interpretation` の `surfaces` は異なる二つの公開列、各軸の昇順の有限値2〜101個と単位、全入力の基準 `at` から格子を作ります。任意の `derivatives` は軸名を一つまたは二つ並べた重複なしの配列です。公開軸で古典的な接近が扱える明示スカラー式に対し、元予測が有効で元guard・領域・滑らかな枝を検査できた点の偏微分を保存します。coupled条件やchartで接近を確立できない場合などは無効理由を保持します。単位は出力の差単位を指定入力の差単位の積で割ったものです。 `reference` を使う四点有限差は、基準を含む四つの値の差で、元の出力差単位を持ちます。 [格子の入力と保存](../pkgs/symbolic/src/ml_platform_symbolic/formula.py) · [偏微分の計算](../pkgs/symbolic/src/ml_platform_symbolic/equation_evaluation/numerical.py)

`interpretation.structure_patterns` は名前付きのASTパターンを、公開入力座標の値式のrootまたはsubtreeで照合します。順序付き演算、宣言変数、有限literal、係数と部分木の束縛を使い、同名束縛は同じ部分木を要求します。式成分と元AST上の位置を保存し、該当・非該当・照合不能を区別します。元guardの構造、数学的性質、物理機構を評価する問いには別の根拠が必要です。 [構文照合](../pkgs/symbolic/src/ml_platform_symbolic/expression_graph.py)

`interpretation.candidate_band: true` は二つ以上の明示IDと一つ以上の `paths` を要求します。同一の順序付き公開点・出力単位で、指定集合の全式が有効な点だけに最小・最大と母分散を保存し、候補IDと無効理由を保持します。幅は凍結式の集合に対する記述量です。Trainの帯は動かす一軸の周辺範囲を示します。確率的な被覆を問う場合は独立の校正根拠を使います。 [候補集合と経路の照合](../pkgs/symbolic/src/ml_platform_symbolic/equation_evaluation/backends/interpretation.py)

式のみの `formula.options.sobol` は、全公開入力の `independent_uniform` の範囲と公開単位、64〜8,192の2冪の `base_size`、uint32の `seed` を受け付けます。入力数を $d$、base sizeを $N$ としたとき、評価数 $N(d+2)$ の上限は131,072です。固定式・係数の下でscrambled Sobolの点を使い、Jansenの一次・総効果指標を求めます。数値実行できる式、設計全点で有効な予測、分解できる出力分散が必要です。結果の範囲は宣言した独立分布です。観測分布を使うALE/RHALEには観測に基づく別の条件が適用されます。 [実装](../pkgs/symbolic/src/ml_platform_symbolic/equation_evaluation/sensitivity.py) · [Jansenの一次資料](https://doi.org/10.1016/S0010-4655(98)00154-4)

構造比較は `interpretation` が保存した公開入力ASTの構文を使い、変数・演算子が現れる値式の成分、元guard、解析出典を保持します。指定経路の二式微分は保存済みの同一経路・微分設定に結び、公開座標、各式の有効性と元解析をそのまま投影します。

### 比較・解釈・表示の現行境界

自己完結 `report.html` を主入口とします。式のID・状態・条件・比較相手を式欄、図、完全なTXT/CSVへ共通に結びます。 `report_data` は要求項目から `answer_items` を作り、答え・未回答理由・条件表・図・根拠を一度投影します。 `sections.tables` は完全値、 `attachments` は解析ownerの証拠、 `subjects` は式状態への参照です。元の数量定義は計算用にコンパイルした式と別欄に保持します。同じ数量の比較は明示した対応と保存ペアに基づき、元の係数点、実fit、族、区間の根拠を区別します。Fitのある回答と実際に同梱された利用物は、対象固有の参照で結びます。

**Method results** は手法群の全候補図と保存Paretoを示し、選んだ候補の観測対予測・残差へ進めます。同じXYに複数行がある場合は位置を保ち、重なり数と元候補を表示します。 **Equation comparison** は独立した比較集合を保持します。評価区画の条件・指標を入口とし、保存ペアを選ぶと左右の式・係数状態・元条件を一組の数式欄で示します。同じ左右順で観測対予測と残差を各行に並べ、その下に左−右の保存差を示します。同尺度は区画内の固定比較対象から決まり、候補・ペア切替で比較集合と代表は変わりません。代表がない実行や図がない比較も、保存された状態・理由を読み出せます。

観測上の予測距離行列は、2式以上で全ペアのSelection出典、順序付き行ID、risk、差の単位と全行の有効性が揃うとき、保存された予測差RMSをセルに対応させます。`cross_method_pareto=True` は比較計算が独立して保存する追加診断です。同じ凍結Studyの適用schema、共通要求・評価条件、seedで群を作り、手法固有の設定と予算を保存します。適格な有限点から各群の支配関係を求めます。座標のある不適格点も表示し、座標のない候補は状態を保持します。ゼロを持つ横断図の誤差軸は線形とします。

要求別の図は保存した応答・微分・割線、有限差、効果・支持・分散、反復、測定候補などを必要に応じて表示します。区間図は同じ基準fitで保存された $Q$ の値と受理済み端点を使い、予測区間の被覆図は保存監査の観測・予測・端点に対応します。未確定端点や未保存の予測は欠測理由と対応させます。

図は英語のタイトル、軸、目盛、単位、必要な凡例・直接ラベルで構成します。式記号 $f_i$ は保存された式状態を指します。レポートのプロット投影時に固定比較集合を優先し、残りの式状態を保存カタログ順に割り当てます。概要、診断、ペア差、要求別の図には共通対応から必要な記号を渡します。HTMLの絞り込み、図の組み合わせ、静的画像の発行は番号を振り直しません。符号付きの差は保存された演算順序で式記号を表示します。

| 固定比較の図 | 数式と描画対象の対応 |
| --- | --- |
| 誤差と式の複雑度 | 手法名とマーカーを式記号に結びます。5式以下の比較では、短い式の組版後の幅と空き領域に応じて凡例に置きます。凡例が点を覆う場合は、置ける点に短い直接ラベルを用います。正の誤差の分布が広い場合は対数表示を使い、ゼロを含む場合は線形表示で全点を保ちます。 |
| 観測対予測・残差 | パネルの式記号により同じ式を追います。観測対予測は同範囲・等アスペクトと等値線、残差は観測値−予測値とゼロ線を用います。 |
| 予測差 | 比較全体で付けた左右の式記号を順に示します。縦軸は左−右、横軸は共通観測の行順序、ゼロ線は予測差ゼロです。 |
| 予測距離行列 | 行・列は同じ式記号で、5式以下では各軸の目盛に収まる短い式も組版します。カラーバーは予測差のRMSと保存単位、許容幅で正規化したときはその比を示します。 |

PNG/SVGには、式記号が付く式をその部分式定義まで組版します。診断図・予測差図で式と図が収まるときはタイトル直下に置き、長い式や概要図では図下を使います。式の実測幅に応じて数式欄を1列または2列に配置します。パネル群は実際に含まれる式を一つの欄にまとめます。長い式の $s_i$ は当該表示式だけに属し、先頭行に最外演算を残します。保存される部分式位置は、公開座標へ展開した表示構文での親演算・役割・子インデックスです。保存した式変形の元式は実際の式・schema・保存参照の照合で結び付けます。削減が除く項には、元式の計算座標での組み立てと符号付き項を示し、その構文位置を表示用の $s_i$ の位置と区別します。

HTMLは図に隣接する数式欄またはペアに共通の数式欄から、記号式、展開式、全精度の係数とguardを読めます。係数が丸められた表示式は近似と明示し、 `equations.txt` と `tables/equations.csv` に元の値と条件を保持します。図の条件TXTには式記号、保存ID、公開座標の式と適用可能な元式への対応を保持します。軸offset、尺度と差単位を表示し、成立条件、露出履歴、無効理由を対応表に保存します。 `figure_render.js` の幾何をNodeとHTMLが共有し、PNGは同じSVGから発行します。MathJaxの固定ローカル資産で式と軸を組版し、独立SVGは必要な局所参照を閉じます。値、fit、指標、代表は各計算ownerの保存結果です。

指定経路・格子の解析偏微分は元の公開座標、係数状態、元guardと微分の成立条件に結びます。 `candidate_band` は明示した式集合・共通の経路識別子・順序・単位を確認し、各点の有効なメンバー、全メンバーでの最小・最大と母分散を保存します。描画はメンバーを入れ替えず、有効でない点で帯を切ります。Trainの灰色帯は掃引入力の一軸範囲です。

構造図は明示パターンの公開ASTでの一致場所と束縛の保存結果を使います。観測上の距離図は保存された工学許容幅とRMS比を使い、元の差の単位と値を保持します。宣言領域の解析は、`interpretation` の `ids` で固定式を指定し、次の要求を保存します。

| 要求 | 保存する量と条件 |
| --- | --- |
| `distance` | `domains` に既存の `kind`（`path` または `surface`）と `id`、必要な `derivatives` を指定します。共通有効点での予測差・解析偏微分差のRMSを、正の `output_scale` と微分入力の `input_scales` で無次元化します。両域を同じ色範囲で表示します。`structure: true` は公開値ASTの順序付き編集距離を別に保存します。 |
| `sensitivity_fingerprint` | 同じ `domains` と偏微分列、公開入出力尺度を使い、各式の一階・二階・混合偏微分の無次元RMSを保存します。対象全式の共通有効点、除外理由、分母を保存します。 |
| `disagreement` | `surfaces` の格子IDと、任意の `weights` を指定します。重みは明示対象に既定で等配分し、正の重みの式が有効な点で重み付き予測平均と母標準偏差を保存します。各式の有効性を保持します。 |
| `sobol` | 全入力の独立一様分布と公開単位、base size、seedを指定します。同じ設計のスクランブル済みSobol点とJansen推定を使います。無効試行があれば推定を未成立とし、無効点位置を保存します。 |

入出力尺度は `{ "value": ..., "unit": ... }` で宣言した公開座標の増分です。構造距離、点列上の距離、定義域付きの数学的同値は独立の根拠です。順序付き編集距離は同一構造を先に照合し、動的計画の作業量が200万セルを超えるペアは元構造の識別子と理由を保存します。制約の確認行列は要求・適用段階・条件を維持して、有限点での確認、証明、失敗・未評価を区別します。尤度図は `2 × ΔNLL` を図の座標とし、元の保存値および閾値・端点の根拠を保持します。

手法群とその候補詳細の静的画像は `figures/methods/`、固定比較は `figures/comparison/` に発行します。比較の観測診断は区画・式ごと、差は保存ペアごとです。 `metadata/output_index.json` は図ID、対応行CSV・条件TXT、発行ファイルとSHAを結びます。 `--show` は初期表示と出力対象の指定です。 `--no-figures` は独立PNG/SVGを省き、HTMLと完全表を発行します。 `--no-html --no-figures` を使うTXT/CSV分岐には組版用Nodeが不要です。 [操作と図表の読み方](user_manual.md)

### 保存形式と実行物

共通出典・探索台帳・凍結schemaは、 `hypothesis_pool` に不変contextとして一度保存し、内容digestを検証します。候補ごとの式・係数・状態は独立です。reportは式状態、完全要求、根拠、表の元行・型・欠測を共有参照で結びます。現行writerに対応するreaderで形式、hash、inventory、矛盾参照を検査します。形式更新後は現行入力から新規に実行します。過去にFinalを使用した事実は元データの由来に保持します。

| 保存対象 | 現行形式 |
| --- | --- |
| Problem宣言・式AST | Problem 2、equation 3 |
| 凍結候補pool・Study | hypothesis_pool 2、Study manifest 8 |
| 実行Prediction・観測予測区間 | evaluated prediction 3、prediction interval 1 |
| 追加解析・明示Train fit | evaluation job/result 3、fit schema 2、quantity.values/v1、profile question schema 4 |
| 式のみの解析・反復・測定計画 | formula.analysis/v2、stability experiment/result 2、finite measurement plan 2 |
| 比較・表示 | comparison 3、report view 11、output layout 13 |
| 持出しpackage | frozen_equation_result 12 |

新規式は `Prediction.bind(record, schema, metadata)` で実行条件を固定します。Studyで固定済みのrecordからは `Prediction(record, metadata)` を使い、 `save_prediction(path, prediction)` と `load_prediction(path)` の入出力は固定済みPredictionです。単位とroleの判定方針 `unit-relations-and-roles/v4` を保存し、値・式・単位・幾何・領域を共通検査します。陰関係は `ImplicitRelation.bind`、 `.save`、 `load_relation` で元残差・元guardと任意の明示予測枝を保持します。明示枝がないときに計算できるのは観測targetを使う元残差です。

共通executorはworking座標の値と式・入力・target・領域の段階maskを計算します。 `Prediction.evaluate` は公開座標の変換を含めて値とmaskを、 `evaluate_rows` は全行の `valid`、無効理由、 `training_range_status` も返します。 `predict` は無効行を拒否する入口です。 `valid` は凍結式の有限実行を記述します。

`export_result(source, subjects={alias: selector}, run_dir=...)` は名前付きで選んだ式状態と確定した利用物を、通常の読解資料とまとめます。未採用式、未値宣言、陰関係、native-only、区間のみの持出しはそれぞれ実行能力に応じた入口を持ちます。選定された実行物と完全な保存回答の集合は別です。対象固有の必要列・単位・拡張・校正・操作を記述し、 `load_result` が返す予測器・宣言・関係・recordは個別ファイルのloaderと同じ実行状態を使います。式のない返却は原根拠と状態を読めます。元データへのアクセスやnative環境が必要な再推論は、凍結予測の実行とは別の操作です。

packageは `metadata/report.json` と出力索引、 `result_manifest` が同梱する内容を照合してから公開します。個別ファイル上限は100,000,000 bytesです。上限を超える場合は発行を中止し、 `subjects` や `--show`、独立画像の抑制を保存回答の削減には使えません。この制限と確認範囲は変更記録を参照してください。 [変更と未達の記録](analysis_design.md)

`predict_csv` はCLI・生成Python・対応する外部連携が共用する新入力の入口です。共通 `read_observations` でヘッダー、行幅、文字列ID、数値round-tripを検査し、対象のPrediction・校正済み区間・関係残差へ渡します。 `inputs.csv` は実使用入力、実単位、行順、 `sample_id` と明示IDを保存し、残差にだけ観測targetを加えます。 `predictions.csv`、 `prediction_info.json`、 `README.txt` と一単位で公開し、演算量、対象状態、由来hash、実入力と出力の単位、校正参照、行・無効理由を対応させます。指定pairは同じworking実行値の第二−第一を差単位へ変換します。

## 6. 検証・拡張・運用

### 式のみの解析と派生式

`formula` は観測を持たない式宣言と数学解析、 `bind-formula` は値が揃い可行な式を数値Predictionへ結ぶ入口です。working座標で式を宣言し、数値queryには公開単位を使います。未値係数があっても、式、元guard、固定/自由/共有係数、可行集合を宣言できます。変形した式は、元領域・係数ID・条件を保つ別状態として保存し、観測で再fitした状態と区別します。

`properties` は定義性、符号、単調性、値域の限定した要求を扱います。 `whole` は宣言域全体の定義を含み、 `admissible` は元guard後の実数域です。単調性は同じ係数と他入力を固定した順序対の命題です。導関数の符号を使うには連続区間や微分可能な内部などの前提を照合します。反例は対象領域と実行条件を満たす入力・係数点を伴います。有限点の差、十分条件を確認できないこと、元の主張の反例は異なる状態です。

元の演算条件から実定義域を構成し、通常powの負底での整数指数、明示rootn、非整数べきの実枝を区別します。計算した導関数の形式、古典導関数としての成立域、除外点、保留は別に保存します。積分と片側極限では元guard、開閉境界、近づく方向、存在する接近経路を確認します。広義積分は除外点が有限と確定し、その点の局所収束条件を確認できる範囲に限ります。公開表示の正確な原点・換算・式を保持し、元要求の計算座標とは別に示します。

数量 $Q$ の元の機能的定義と計算用の表現を分けます。族全体では未確定でも、保存係数点を代入して証明できた点値を保持できます。元条件、有限点hard応答と厳密代入できる場合の帰結、追加Studyの条件を元の適用段階・座標とともに保持します。元の可行集合の非空性・反例点の所属が不明の場合は保留です。外側集合上で成立した十分条件には実際に証明した範囲を添えます。厳密反例は係数・入力のworking/publicの値、単位、role、元式とschemaへの参照を保存します。

### 測定誤差・構造反復・測定候補

観測入力の誤差を固定予測へ伝播する問いと、誤差モデルを使って係数を推定する問いを区別します。 `eiv` は明示した陽関数を対象に、行内共分散を持つGaussian測定と行間独立を仮定し、係数と潜在入力を同時に推定する名前付きfitです。測定値が取り得る範囲と潜在量の物理条件を分けます。線形座標変換を $A$ とすると共分散は $A\Sigma A^\mathsf{T}$ で換算します。既知の行別共分散と、反復site内のscatterから推定する共分散は別の観測仮定です。

既知共分散のprofileは潜在入力も再最適化します。受理できた尤度閾値端点と、側ごとの未確定、scan範囲・許容差・根拠を保存します。推定共分散のparametric bootstrapは元の反復観測構造を使ってdrawを生成し、共分散推定と係数fitを再実行します。点値は対応する検証済み基準fitから計算し、区間の成否と別に記録します。実行前のdraw数、失敗、未開始も保存し、局所百分位区間の仮定とMonte Carlo分解能を添えます。

`stability` は探索seedの変更とTrainの観測再標本化を明示した実験表にし、通常launcherの探索・fit・比較を共用します。子Trainの反復行と元IDを残し、元Selectionと座標を保持します。探索の計画に `structure_patterns` を指定した場合は、手法ごとの固定代表での一致を全予定runに対して数え、照合した元ASTの箇所、失敗・未実行・未判定を保存します。全件を判定できた場合に頻度を確定します。Finalはこの経路へ渡しません。

`measurement_requests` は将来のprotocol、有限候補点、測定列、誤差と費用を指定します。 `measurement_design` は実測Trainの基準fitを起点に、係数や数量の局所情報proxy、または仮想測定下での競合式再fitによる追加不一致を保存します。指定した仮想点・共分散と実測の出典を区別します。選択した条件は理由とともに `measurement_plan` へ保存します。

### 検証の層

| 層 | 確認する対象 |
| --- | --- |
| 入力・共通回帰 | 不正な要求、Train隔離、定義域の反例、可行性、保存再読込 |
| 固定native機構試験 | 実際の入力、制約の伝播、独立参照値、可搬式の値とmask |
| 固定比較実験 | 宣言された問題、分割、seed、予算における誤差、簡潔な対案、適格性、時間と完了状態 |
| installed・受取 | import元とsource/wheel/imageの同一性、元project・元観測のない隔離環境での利用 |
| 図表 | 数式、軸・単位、欠測、条件、図の元CSVと保存値、実在する利用物への参照 |

実行ごとに合格・失敗・skip・未実施と実装の指紋を確認します。機構試験、特定データの比較、対象用途での科学的支持は確認する範囲が異なります。現行の評価データと用途はデータ目録、実験のコマンドと採点はベンチマーク手順を使います。元表、split、Problem、Study planを準備した後、共通launcherと固定監査へ接続します。複数runの集計では明示した手法・seedが分母で、未開始・候補なし・未評価・未監査を含めます。 [回帰とnative試験](../tests/README.md) · [データ目録](../data/README.md) · [比較実験](../benchmarks/README.md) · [保存済み実行と適用範囲](validation.md)

### adapterを追加・変更する

固定nativeの接続点から、同じ要求がどの探索段階へ伝わるかを確認します。adapterは既存の `capabilities`、 `discover`、 `validate_request` とrunner、共通候補の受理・保存を使います。外部adapterに静的validatorがない場合は未確認として記録します。値・mask・適用段階は実native、元ASTと独立参照値、再読込で照合します。追加解析は既存evaluatorで元要求、対象状態、条件、数量、保存回答と未回答理由を担当し、reportへ必要な表・図の参照を渡します。

通常launcherの `--runtime-extensions` は、明示した拡張をprepare前と後続stageへ渡し、module・version・source・helperの指紋を確認します。SDKでは `register_runtime_extension` で明示登録します。拡張domainに依存する凍結式は同じ指紋を保持し、受取側で宣言した実装と照合します。保存物を開く際に拡張コードを自動実行しません。外部SPDML連携はoptional境界です。 [拡張例](../examples/extensions/README.md)

### ストレージと保存失敗

共通JSON、候補JSONL、回収snapshot、Predictionは同じ親の一時ファイルへ書き、flush/fsync後に置換します。図表やpackageは私有stagingでinventoryと参照を照合してから公開します。既存の正常ファイル、原観測、固定split、履歴、全精度の式・条件・数値根拠はそれぞれの保存境界で保護します。PNGなどを再生成する場合も既存manifestから一部を直接抜き取りません。

launcherはホスト出力先と明示した追加領域、コンテナ出力・Linux scratch・rootの空きを別に観測します。 `--storage-reserve` は各filesystemへ残す空き量、 `--storage-check-root` は観測するホスト領域、 `--output-root` は専用出力先です。外部指定の出力領域を `/run-output` としてマウントし、nativeの一時領域は所有コンテナ内のLinux `/tmp` を使います。確認できる容量と将来の未知増分を実行記録に分けます。

実行状態はnative完了、worker/コンテナ終了、OOM、timeout、 `storage_error`、 `storage_capacity` を区別します。launcherは所有CIDの停止と削除を確認し、同一imageで完全性を照合できるcompleted snapshotから回収を試みます。出力されたpartialには完了済みの候補が含まれます。容量停止後は後続手法を実行しません。保存失敗時に回収や分類に必要な記録まで失われる場合は、復元できた範囲を明示します。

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

実装上の境界に関する作業記録と、比較・図の設計判断を参照できます。 [変更と未達の記録](analysis_design.md) · [設計判断](analysis_product_design.md) · [検証と結果](validation.md)
