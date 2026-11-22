# 関数同定基盤 開発者仕様書

対象: `ml-platform-symbolic 0.97.0`。通常の中心手法は PySR / ParFam / TorchSISSO / E2E / PhySO。
操作手順は[ユーザーマニュアル](user_manual.md)、変更方針は[AGENTS.md](../AGENTS.md)を参照します。

本書では、**公式手法の原理**、**本基盤の実装**、**限定された実証**を区別します。共通化するのは入力・保存・評価の意味で、探索アルゴリズムではありません。記載した運用上の効果は設計と実装から分かる効果であり、工数削減率や全データでの性能改善を測定した主張ではありません。

現在の[構成](architecture_review.md)では、共通入力の意味を主5手法のnative探索、評価・代表間比較、保存後の再利用まで保ちます。実行schema、Train requestと実行前状態、固定予測の監査、派生fitのbindingを既存の所有元へ集約しています。新しいworkflow・診断・契約のframeworkは追加していません。実行証拠と限界は[現行形式での実行と検証](validation.md)へ分けます。旧成果物の読込・移行・再保存は行いません。構造の整理、native接続の受入、対象用途での科学的有用性は別に判断します。

試験は[責務別の所有方針](../tests/README.md)に従います。旧公開入口を廃止する変更では対応する旧入力・内部構造の試験も同時に削除し、数値・無効値・伝播・保存・Final隔離の独立した受入を残します。既存テストを全件維持すること自体を、新設計の要件にしません。

## 1. 背景と目的

通常の回帰は形を決めて係数を推定します。関数同定では構造も未知になり、表現力・計算量・精度・解釈性を同時に扱います。シンボリック回帰には式木進化、関数族の連続最適化、疎記述子探索、事前学習提案、単位誘導生成など異なる方式があります。[PySR論文](https://arxiv.org/abs/2305.01582)、[ParFam論文](https://arxiv.org/abs/2310.05537)、[TorchSISSO論文](https://arxiv.org/abs/2410.01752)、[E2E論文](https://arxiv.org/abs/2204.10532)、[PhySO論文](https://arxiv.org/abs/2303.03192)。

個別ライブラリを並べるだけでは、列・単位・複雑度・失敗・制約段階・評価行が揃いません。本基盤は一つの要求から各native手法へ接続し、元の問題の意味を保持して共通評価へ戻すことを目的とします。特定のモデルを常に勝者にする設計ではありません。

### 従来の接続・運用上の問題と本実装

| 問題 | 本基盤の工夫 | 実務上できること / 残る限界 |
| --- | --- | --- |
| 手法ごとに列・単位・splitを作り直す | prepareでschema、座標、ID、群、分割、要求を凍結 | 同じ入力条件で再実行できる。誤った科学的仮定までは検出しない |
| 制約を出力フィルターだけで「対応」と呼ぶ | 生成、fitness、係数fit、事後評価を区別し、非対応併用を事前拒否 | 実際の適用段階を判断できる。有限点は全域保証ではない |
| 正規化後の小さな式と元座標の式を混同 | 元入力座標のASTで共通複雑度を計上 | 換算・外枠を含む同じ尺度で比較。native token数とは一致しない |
| 表示文字列の丸めで予測が変わる | native構造と全精度係数をportable ASTへ変換し独立予測照合 | 保存後の再予測が可能。有限点一致は全域同値証明ではない |
| 計算失敗や無効行が集計から消える | failed / partial / OOM / timeout / 不適格を保持 | 成功例だけの報告を避ける。候補回収は収束・再開ではない |
| Finalや描画の段階で選び直す | Train探索、Selection代表固定、明示Final、保存値のみ描画 | 情報漏洩と結果の変動を抑える。既露出Finalは未知testへ戻せない |
| native環境がないと結果を読めない | data-onlyの式・評価・図表、hash付き保存 | scalar式の推論にnative/checkpoint不要。外部拡張は明示導入が必要 |

## 2. アーキテクチャと責務

通常の流れは入力凍結 → native探索/書出し → 共通評価/比較 → 保存と再利用です。区間交差はdomains.intersect_bounds、実行schemaの解決はcoordinates、指標はmetrics.prediction_metrics、次元帰結はparameters、演算次元とguardはoperators、派生fitの保存・問題binding・読込照合はestimationが所有します。旧中継moduleやベンチマーク独自の代表選択を通常経路へ増やしません。[現在の構成](architecture_review.md)を参照します。

![構成。公開入力から共通準備、手法別worker、portable候補、評価・比較、保存値の表示へ一方向に進む。](figures/architecture.svg)

コードの基準ディレクトリは `pkgs/symbolic/src/ml_platform_symbolic/` です。

| 責務 | 主な所有元 | 入出力・境界 |
| --- | --- | --- |
| CLIと通常起動 | `__main__.py`, `scripts/run_linux.py`, `scripts/container_stage.py` | profile/資源/新規出力を指定。`--compare`は採用・Finalをしない |
| 厳密入力と事前確認 | `config.py`, `input_review.py`, `problem.py`, `engines/runner.py` | 重複キー・不正値を拒否。reviewとworkerが同じTrain requestと座標contextで静的検証 |
| データ準備・凍結 | `data.py` | CSV/ID/群/split、Train/Selection/Final、hashを保存 |
| 単位・座標・領域 | `units.py`, `coordinates.py`, `domains.py` | unitsが公開単位・凍結換算、coordinatesが入力列・geometryを所有。変換でdomainを消さない |
| native探索 | `engines/<method>.py`, `engines/runner.py`, `engines/worker.py` | Trainだけを渡し、予算・状態・native成果を回収 |
| native変換と照合 | 各adapterと `engines/symbolic_tree.py` 等 | 固定/自由/共有係数、operator、全精度をportable表現へ |
| 明示係数推定 | `estimation.py` | 別fit variantと推定条件を保存。共通readerでTrain・座標・要求・親のbindingを照合 |
| 共通評価 | `equation_evaluation/`, `metrics.py` | 凍結subject/view/条件で数値・指標を保存。evidenceは入力解決・実行・検証保存を分ける |
| 比較・用途判断・監査 | `equation_comparison.py`, `selection.py` | 保存候補の比較と明示decision。固定予測の採点を共用し、探索へ順位を返さない |
| 保存 | `hypothesis_storage.py`, `model.py`, `portable_results.py` | schema/hash/参照を検証。現行writerとreaderを検証 |
| 式・図・表 | `report_data.py`, `reporting.py`, `equation_output.py`, `figure_output.py` | 保存値だけを表示。再予測・fit・選択をしない |
| 任意外部連携 | `pkgs/spdml_layer` | 解析coreと分離。domain処理はClearML非依存 |

共有coreの固定commitは `91aa29a235527b9ecd6fc7f6d17101beb0cfe9a0`。optional依存は選択adapterでimportします。profile定義は `containers/profiles.json`、固定依存は `containers/requirements/` が正本です。SciPyは共通区間計算が検証する1.14.1へpackage metadataも固定し、実行時はsolve前に版を検査します。source exportはpackage version・file hash・Git状態を保存し、未追跡/未commitのexportをHEADだけで再現可能とは扱いません。

prepareの実行payloadも同じruntime_identityへ記録し、Python連結hashやcheckout探索によるGit推測は行いません。通常launcherは_version.runtime_identityのstdlib readerをhostと隔離image probeで共用し、common packageの版と、pathを含むPython/Julia/HTML payloadのhashを照合します。native依存の違いは許容しますが、common実装の異なるprofileは同じtaskへ混ぜません。不一致は解析command・探索前に既存execution記録へ残して拒否します。mountedのlauncher/stage/readerおよび期待するpayloadの途中変更も検出します。現行source以外の実装を同じ実行へ混ぜません。runtime_identityはpathを含む実行payloadのhashを使います。

response_searchはstencil・penalty・boundsの数値処理、profile_evidence.search_applicationは要求と能力宣言から共通の適用段階を記録する責務です。native_effective_workはadapterが保存したnative_workだけを使い、手法別keyのallowlistから実効設定を再構成しません。完全なnative summaryは出典に保持します。手法名でdecoder mask、dimensional、unit_modeの意味を再構成しません。要求設定は保存済みresolved options、実行事実はadapterのnative metadataで確認し、宣言・実績・事後検査を区別します。coordinatesからdata、数値responseからengine能力への逆依存は持ちません。換算はquantity_conversion / apply_coordinateへ集約します。

### 処理順と信頼境界

1. **validate / prepare**: runnerのdiscovery_job / discovery_request / discovery_contextをreviewとworkerで共用し、同じTrain値・ID・演算部分集合・凍結座標で入力を検査。各手法のresolved optionsと静的検証を保存し、通常launcherは実行イメージも探索前に確認します。validateの一時成果は破棄し、探索や採点はしません。
2. **discover**: `_finalize_discovery`がjobとsummaryの唯一の発行境界です。SDK、hostの未開始/失敗、回収不能の試行も同じ完全な要求とhashを保存します。既存jobの不一致を再生成で隠さず、実行状態・実imageと要求profileを分けます。launcherと直接SDKは同じ保存reviewのblockerを使い、阻害された手法/seedを`blocked / not_started`として残します。`allow_partial_engines`は記録後の継続可否を決めます。workerも利用可能なadapterの静的validate_requestを初期化中に呼び、通過してから`native_search`へ進みます。validatorなしの外部adapterは明示的な`not_available`で、native準備完了とは呼びません。初期化失敗をnative失敗の回収へ送りません。異なる入力、予算、要求への部分patchは拒否します。
3. **export / check**: native表現を変換し、独立native oracleとportable予測をTrain・指定domain点・境界等で照合。失敗候補を成功式へ補正しません。
4. **study / compare**: 共通指標・適格性・source複雑度を保存し、比較します。通常launcherは任意の `--study-plan` を準備時に保存し、このrunの凍結データと候補に結び付けます。手法/seedごとに適格なSelection RMSE代表を `comparison.json` の `display_ids` に固定します。観測差などの用途別指標も保存し、標準代表規則は明示します。
5. **outputs**: 保存された証拠のみを式/PNG/SVG/CSV/任意HTMLにします。
6. **choose / finalize**: 必要時だけ用途の許容条件を固定し、独立校正や最終監査へ進みます。chooseは現時点の露出を保存します。標準holdoutでStudy作成後にFinal露出が増えた場合、同じ比較からの新しい予測採用には独立校正が必要です。既露出の探索的判断と独立Final支持を区別し、後者として候補を選び直しません。

## 3. 共通意味の仕様

evaluationはholdout / exploratoryのmodeだけを持ちます。代表はselection.select_representativesの適格・有限Selection RMSE最小、同率ID順に統一します。係数の追加fitは明示したvariantです。Problem2 readerは現writerの完全なrequirements宣言だけを読み、欠落keyを補完しません。Study6はfinal_historyと保存した露出証拠だけで監査の独立性を決めます。表示・保存履歴のための別modeは持ちません。

### 3.1 座標・単位・複雑度

公開単位、working座標、native内部正規化を区別します。共通標準化は導入していません。手法が必要とするTrain-only正規化は保存式へ反映します。`value`と`difference`では単位のoffsetの意味が異なります。

`max_nodes`の共通尺度は、元入力座標へ換算・外枠・共有呼出しを反映した式ASTです。native token数、ParFamの圧縮storage、slot局所サイズ、PhySO生成系列容量とは別です。固定literal・指数・換算定数を自由係数へ変更しません。

`require_units`は共通適格性、`unit_search`は探索時利用の要求です。未知単位、係数単位の曖昧さ、角度/cycleを無次元と勝手に同一視しません。手法が扱う基本次元の整合性は、量の物理的意味や正しい法則の証明ではありません。

単位名の解決は固定版 **Astropy 7.2.3** を使います。`Unit.dimensions` は非零の `(次元名, Fraction)` の正規化済み組で、物質量・電流・光度を含むSI基本次元や追加の独立次元を保持します。単位の積・商・有理べきはbounded grammarで評価し、数値配列には凍結したscale/offsetを一度適用します。Quantityを探索の数値計算へ持ち込みません。`degC`、`delta_degC`、`pct`等の既存表記は保持します。ドット積表記 `Ohm.m` も使用できます。

SI外の独立基底は `astropy:` 名前空間へ保持し、独立単位の名前が `length` 等でもSI軸に同一化しません。独自の式列挙の係数次元推論は、入力・出力の名前付き次元の和集合を局所基底にし、SI7へ制限しません。`mmag`等の対数派生単位もaffine単位にはしません。保存単位のUnicode識別子はNFKCで照合し、同義キーの矛盾は拒否します。

式の単位座標とvalue/differenceはconstraintsの一つの後順走査で計算し、parameters.expression_coordinate_roleはその投影だけを返します。子式のscalar判定のための再帰的な再解析は行いません。明示target roleが未確定ならunknownとし、必須単位条件を満たしません。templateの仮引数・出力もcoordinate_roleを受け取り、slot_schemaの一つの投影を各adapterへ渡します。

native接続だけで `length,mass,time,temperature,amount,current,luminous_intensity` の7軸へ射影します。PySRは同順の `m,kg,s,K,mol,A,cd` の式、TorchSISSOは独立SymPy次元、PhySOは固定版の7要素ベクトルへ伝播します。7軸外の独立次元は共通評価に保持し、当該native入口では未対応として拒否します。角度/cycleと温度のvalue/differenceの検査はSI7の射影だけで完了したことにしません。

prepare/model writerは `unit_coordinates.unit_resolver` と使用した全単位の `unit_definitions`（次元名と有理指数・scale/offset・angle/cycle・役割・未知=null）を保存します。同じlabelを後から別解釈へ変えません。readerは現行resolverと全宣言単位の凍結定義を要求します。未知単位はnullとして保持します。旧resolverによる読込はありません。

換算は同じ量の座標変換です。`eV`→`J`、`gauss`→`T`、`mTorr`→`Pa`、`mmol/g`→`mol/kg` は直接換算できます。エネルギー→温度、標準流量→モル流量、粒子密度→物質量密度には定数・基準温度/圧力等を既知式として明示します。暗黙のequivalencyは有効化しません。`dBm`等の非線形座標はこのaffine変換には未対応であり、未知のまま保持します。[Astropyの単位定義](https://docs.astropy.org/en/stable/units/combining_and_defining.html)・[明示的equivalency](https://docs.astropy.org/en/stable/units/equivalencies.html)。

新規studyの `regions`、`slices`、`derivative_steps` は公開入力の列・単位で解決し、凍結した座標変換で式を評価します。有効領域は元の条件で判定します。共通Jacobianの差分分母は公開入力単位、出力はworking target単位です。任意のALE/RHALEは実行座標を明示します。保存値は現行Study6と凍結座標の意味だけで読みます。

新規候補はparameters.complete_coefficient_unitsで、元AST・宣言単位・共有係数から一意に定まる未知係数の単位だけを補完します。native出口と新規studyのnative/manual/fit/imported入口で共用し、studyはsubject固定前にtyped copyと次元証拠を凍結します。nativeが既に保存した補完根拠を空の再推論結果で消しません。宣言と推論は区別し、矛盾したnativeは拒否、手入力の不成立仮説は不適格行として保持します。既知templateの外枠宣言を勝手に補完しません。derivedの元fit証拠は変更しません。

operatorsの共有次元規則とSymPy 1.14.0の厳密有理連立制約を使い、SI外を含む名前付き次元を保持します。nullspaceが残っても一意な係数と、積・比の次元関係は保存します。例えばy=a+b*c*x（x:1、y:m）はa:mとb*c:mを示せますが、b/c各個の単位や物理的な識別は未確定です。coherentなdifference量は次元だけを補完して既存role検査を通します。value、angle/cycle、非coherent座標、自由べきの未対応を推測で補いません。未使用のrole付き入力は推論を妨げません。固定rootn・固定有理べき・asinh/tan等は同じ演算規則に従います。

parameters.infer_quantity_unitは、合成量の次元が元式の全ての次元解で一定かを確認します。query自身の加算や関数が要求する条件も元式から帰結するときだけ認め、queryを使って係数次元を決め直しません。AST・値・固定/自由/共有関係は変えず、単位帰結を係数の数値識別や物理機構と区別します。

新規studyの自動感度刻みはTrain尺度、有限domain、表現可能なULPから決め、canonical座標の一律絶対下限を使いません。各点でdomain内のh/h2中心差分を照合し、丸め誤差が支配する場合や不一致はNaNと `jacobian_valid=false` で保持します。`derivative_steps` に指定した公開単位の有限刻みはそのまま使用します。保存contextは `derivative_step_policy=scale-aware-central/v1` を必須とし、欠落を過去方式で補いません。数値的一致は解析的・全域的な微分保証ではありません。

### 3.2 式とdomain

portable ASTは許可演算のdata-only表現です。任意文字列evalやartifact内codeの自動importをしません。保護演算とstrict-real中間maskは区別し、相殺で隠れた `0/0` やlogの不正引数を有効へ変えません。元membershipをchart前に検査し、affine混合後の集合を便宜的なboxへ置換しません。

新Studyは、元候補とStudyの変数/target domain・数量role・列順・単位・geometryを`coordinates.resolve_prediction_schema`で解決し、`record.applicable_schema`へ固定します。schemaは`unit_coordinates`、`public_units`、`input_geometry`、`execution_domain`を含む完全な実行条件です。`execution_views.bind_view`はこのschemaを式・係数・viewとともにsubjectへ結び付け、数値評価・fit・監査・校正・Predictionは`prediction_schema`で同じ固定値を読みます。後段で別schemaを渡してdomainを拡大したり換算を付け替えたりしません。元のsource_schema・探索制約は由来として保持し、現在の実行条件と混同しません。

affine membershipは宣言された物理atolを保持し、Float演算の有限な分解能を別に扱う数値判定です。単位換算後の正当な点を丸めだけで拒否せず、内積の次元に応じた演算境界と安定な和を使います。非有限の誤差境界を受理の理由にせず、積や和が表現範囲を超える場合は元の値の有理数計算へ移します。近似membershipを、厳密な実数集合の証明や入力削減の正当性とは扱いません。

chartの構造は宣言された厳密等式（atol=0）上で確認し、実際に入力次元を減らす場合は、そのforward/inverseが各観測のchart直前のsource working数値を完全一致で復元することも確認します。戻せない点は原観測へ投影せず、入口では拒否、invalidを許す評価経路ではmaskに残します。完全次元の通常座標変換へ完全一致を要求しません。CSV readerはround_tripで数値を読み、保存したFloatが読込で変わらないようにします。単位換算はFloat64で行います。保存物へ不足情報を足したり、式を修復したりしません。

coordinatesの共通検査はrole、元列/実行列の順序・単位、domain、forward/inverseの有限性と可逆性を保持します。次元削減に使う等式はatol=0だけです。正のatolは元の帯域membershipとして残し、その内部の観測差を消しません。scalarとgeneric predictionの新writer/current readerは、このgeometry・凍結数量map・AST/templateの既知矛盾を共用して検査します。欠落した実行schemaや旧形式を補完するreaderは持ちません。

通常式の入れ子の逆数は、固定版と対応演算を確認したPySR・PhySOでraw演算と共通の有効性を別々に照合できます。PySRは元Julia Hall of Fameがある場合に、早期終了・融合を無効にした診断用のJulia評価と、共通有効点での既定Julia・公式予測を照合します。PhySOは照合済みの公式非保護演算と既定のProgramを使う範囲です。対応範囲外・照合不一致・PySRのCSV-only回復では、native ordinary arithmeticの一致を保証しません。共通予測では中間の無効点を保持します。

未知slotが引数を使わなくなっても、その引数に非自明なdomain制約がある場合は単純消去できません。現在はこのようなexportを拒否します。外枠・固定値・共有関係は保存再読込でも保持します。

### 3.3 応答制約

![制約段階。生成、係数fit/fitness、共通検査を区別する。有限点適合から全域保証への矢印はない。](figures/constraints.svg)

新規入力の応答は `response_mode=search`、enforcement省略/nullはhardです。softは対応手法だけ、filterは明示した事後対照です。古い保存物は当時の意味を維持します。

探索点はユーザーの指定点を共有し、独立監査点は探索へ渡しません。 自動domain点は宣言領域や入力幾何・Train等から生成し、未指定端をTrain範囲で補う場合があります。保存配列domain_Xは実行座標・単位であり、公開座標と混同しません。domainからの自動有効性点は有限性・target.domainの確認用で、応答boundsを暗黙に全域化しません。微分は全差分stencilで元領域を検査します。

新prepareはinput_geometry.response_scale_policy=source-problem/v1を保存します。soft応答のTrain尺度はinput_map前のcanonical問題座標と元の方向で決め、working stencilと生のstep/toleranceを保持します。可逆chartからのpullbackには凍結inverseを使います。mapped responseは凍結したsource尺度方針を必須とします。これは浮動小数点の表現限界を超える厳密不変性や全域保証ではありません。

既存の応答点と追加のstudyの点には、それぞれのboundsを適用します。中心差分は、保存された点の差を取ってからscaleを適用します。中心と同じ値に丸まる点は不正指定として扱います。候補を他のprepared問題から取り込む場合、各候補の探索要求とresponse modeを、study側の共通評価要求と別々に記録します。要求が異なる対照にはその事実を表示します。

任意の点生成省略形は `requirements.required_responses.sampling` または各checkの `sampling`。全featureの公開単位box、明示seed、1〜4096の2冪のSobol点数、全頂点を賄うcorner予算0〜256を受理します。不足するcorner予算や空の差分中心領域は拒否。明示点を動かさず、生成点だけ重複を抑止し、宣言と点数をprovenanceへ保存します。有限点coverageは連続領域保証ではありません。

### 3.4 fit・評価・識別性

native fit、SLSQP、制約付き線形solve、明示推定器を一括してleast-squaresと呼びません。solver success、有限なbest点、制約適合、収束、大域最適は別です。元候補に明示refitした結果は別variantにします。

`known_form` は完全指定された式を対象に、Trainの観測値で自由係数をfitします。明示fitと同じhard callbackを使い、target.domainは応答条件の有無によらずTrainと宣言search点で適用します。hard応答は共通stencilをSLSQPと可行性の再確認へ渡し、filterは応答の事後確認を維持します。既存の明示 `fit` は指定推定器で作った別variantです。探索手法のnative係数最適化をこの点推定器へ一律置換しません。

明示fitはpreparedのhard/soft/filterを継承し、estimationが条件を解決、fitting.fit_constraintsがhard条件を一つのcallbackへ合成します。target.domainはTrain・事前宣言点でhard、response softは全Trainの正規化MSEへ加える罰則、filterはfit後の確認です。hard targetとsoft応答は同時に適用できます。SLSQP内部尺度の停止許容と元の物理条件を区別し、境界外で終了した場合は内側の同じ条件を宣言初期値から再試行します。戻り値は元の条件でも再確認します。fit_constraintsがhard/soft/filterの共通条件を所有します。Studyだけに追加した条件は事後確認のままです。

estimation.write_fitとfit_bindingは、LS/Deming/profileの派生式を同じprepared/Train・列順・数量・凍結座標・requirements・response modeへ結び付けます。estimation.read_fitが保存形式、data/split、bindingと座標を照合し、importと係数採用はこのreaderを使います。元Studyの解析採用では期待する親subject・式・Study hashと解析の検証値も渡し、新Studyへのimportで存在しない親を補いません。同じ意味の別directoryへのprepareは認めますが、列や座標や要求の付替えは拒否します。問い・confidence・scope・可行性と用途採否は各ownerのままです。bindingを持たないderivedは受理しません。

linear_demingは、明示された2自由係数のaffine式と、既知の独立・加法・等分散x/y測定誤差に限定します。内部で軸と誤差比を安全に尺度化し、元座標へ戻します。共通入力標準化、OLSへの切替、解のclip、一般非線形/相関EIVへの拡張ではありません。必須hard条件に反する閉形式解とsoft応答の併用は拒否します。

良いRMSEや単位整合だけでは `a*x+h(x)` / `f(x)+g(x)` の分解は一意になりません。局所係数診断は `parameter_evidence_ids` で明示した固定候補だけに計算し、未指定は `not_computed`。数値Jacobianのrankは刻み・scale・設計に依存し、大域識別性や有意性ではありません。

### 3.5 条件付き尤度と端点の根拠

likelihood_profilerは、既知Gaussian sigmaを宣言したTrainの観測モデルと固定式を対象にします。選択した残差からsigmaを推定して区間を狭めません。実装はOSでなく問いで固定します。

| 問い | 実装 | 保持する意味 |
| --- | --- | --- |
| 一般のtarget/response hard条件がないconditional_model（係数boxは保持） | 公式Julia LikelihoodProfiler 1.6.1 / CICO、固定Julia 1.11.7のProject/Manifest | Xを固定したGaussian観測尤度。native rawを保存 |
| target supportまたはpreparedのhard応答付きconditional_model | backends/likelihood.pyの共通SciPy 1.14.1 SLSQP拡張 | 最適点・profile・端点へ元の有限点条件を適用。公式CICOとは区別 |
| 保存された既知誤差affine familyのlatent_relation | 同じSLSQP拡張 | 宣言した既知x/y誤差とaffine族のlatent設計をnuisanceとしてprofile。Deming由来のprofile fitも再利用できる |

hard/latentの拡張は全OSで同じ経路です。Juliaが使えない環境を理由に別solverへ切り替えません。soft応答罰則は観測尤度として定義されていないためprofileを拒否し、filterは事後確認を保持します。latentは保存されたfamily/estimand・元の誤差宣言・対応する列と係数・fit bindingを照合し、method名だけで可否を決めません。混合chartへスカラー誤差を代入しません。

Studyのquestionsが数量定義・観測仮定・confidence・scopeの唯一の正本です。quantity_tolerancesはqidに対する幅基準だけを持ちます。採用幅のない探索的な問いもquestionsへ宣言します。解析はqidとscan範囲・solver予算を受け、数量定義・sigma/confidenceはStudyのquestionsに宣言します。既定は区間端点だけを求め、曲線が必要な独立自由係数にはquantitiesの該当idへstepを明示します。stepはその問いの出力単位です。明示curveはnative parameter profile、端点は既存functional CICO/SLSQPへ接続し、対応しない曲線へ無言で置換しません。異なる観測仮定のqidは別jobとして計算し、同じ問いへ混用しません。scope.extentはlocal_numerical/full_parameter_domainで、実計算範囲はquestion.scopeへ保存します。問いと採用する証拠は同じ数量定義へ固定します。

曲線・端点とaffine補足は同じ解決済みquantity definitionを使用します。係数profileから単位・scopeを欠く別definitionを再構成しません。曲線の座標は、元の換算を一度適用して同じ量として検証します。局所要求は曲線指定で全係数域の主張へ変わりません。内部parameter scaleは科学的boundsと分離し、有限bounds・非ゼロ初期値だけで決められない場合もTrain予測の感度と既知誤差で調整します。有効な感度を得られないときの数値基準尺度1は識別性を認定しません。ユーザーの初期値・boundsや元の式は変更しません。

Gaussian/Demingのsigmaは幅として既存apply_coordinateでcanonical化し、入力の正・有限・非boolと換算後の非零・有限性を確認します。正の誤差が換算で0へ消える要求やoverflowを、同じ観測モデルへ正規化して保持しません。offsetは加えず、値をclipせずに表現限界として拒否します。これは入力検査であり、推定方針v3を使用します。

一般非凸のnative端点はlocal_numericalです。sin(a*x)の別解がある局所区間を、係数可行集合全体の精度として採用しません。fullを要求したθ-affineな固定式・既知Gaussian誤差・affine量/box/affine有限点条件には、likelihood.affine_intervalsがnative結果とは別に全係数集合の数値外側範囲を補足します。元ASTの係数依存は有理数で抽出し、元Float演算の前向き誤差を別に包含します。Float差分のゼロや数値rankだけで固定量を認定せず、元ASTも簡約しません。x²やexp(x)等の入力基底を扱い、free×free等の非affine演算を推測しません。有限box、または観測rowspaceで誤差が有界と確認できる場合だけ外側集合を作り、PSD Lagrangianの双対下界で範囲を認定します。近似KKT残差やpinvだけでは認定しません。

affineの双対乗数は非活性尤度条件へ正の乗数を割り当てず、相補性を使って求めます。独立自由係数そのものの量では、外側範囲と厳密な宣言係数domainの交差も使います。これは外側集合の絞込みであり、solverの係数解や可行witnessをclipする処理ではありません。元Floatの可行性と双対gapの基準を緩和しません。

full結果では、元AST・元条件で可行なnumerical_endpointsと、双対下界を外向きに丸めたendpointsを分け、精度採否は外側幅を使います。丸め誤差を包含する証明用集合の最適点は、元条件の可行witnessとは別に保存します。native最適点やユーザー制約は変えません。係数boundsによる制限と尤度閾値を区別し、外側誤差も保存します。この範囲は宣言した係数可行集合上であり、全入力域の制約や有限標本χ²被覆の証明ではありません。非有界な丸め依存や未対応response等は未確定です。一般native係数の量は構造/宣言identityへ結び付け、同名・同単位だけで手法間比較しません。prediction_atは共通target/input、既知外枠の宣言係数は共通specificationを照合します。同じstudyの数量は、解析を一括/分割して保存しても同じ定義・binding・scopeで比較し、異なるfitや区間を上書きせず元解析参照を残します。

Python側で、元式のTrain NLL、元の必須条件、保存thetaから再計算した量の値・端点を確認します。共通SLSQPは同じevaluate/NLL関数を使うため、この再確認を独立native実装との照合とは呼びません。Gaussian/Demingの解析解との対照は別に保存します。 SLSQP経路のmaxitersは各solveの目的関数評価予算で、数値微分の評価も含みます。公式CICOの反復数と同じ計算費用ではありません。実消費はsolver diagnosticsのnfev_scopeで確認します。native/SLSQPの生の端点は局所数値解と独立可行性確認の範囲で、全係数集合の極値を保証しません。尤度閾値交差、係数境界(parameter_bound)、可行領域境界(feasible_boundary)を区別します。局所端点では、scan端と合成量の局所停留点(stationary_unverified)を区間成立としません。feasible_boundaryでも量がMLE値から動かず閾値未達なら未確定です。affine補足では、構造的固定量や独立dual外側範囲が成立した場合をこの局所停止と区別します。端点のNLLがbaselineより良い場合も、baselineが確立していないため認定を拒否します。生の候補とstatusは保存し、solverのIdentifiable表示だけで精度を採用しません。

新しい質問はquestion_results.QUESTION_SCHEMA_VERSION=3で、保存theta、観測モデル、信頼水準、量の定義・単位・scopeと推定方針を結び付けます。現行v3以外の成功したprofile質問は読込時に拒否し、表示や採用のために補完しません。fullには前向き誤差を含む外側包含の根拠が必要です。decisionには実際に一致して精度条件を満たした問いだけを保存します。通常TXT/CSV/HTMLにもinference_policy_versionを投影します。profile_workerとJulia workerのsource hashも別に記録し、実行していないworkerを実行証拠にしません。

公式経路の維持対象はtests/cico_acceptance.pyとtest_equation_evaluators_nativeのinstalled受入です。固定Julia 1.11.7 / LikelihoodProfiler 1.6.1 / CICOBase 0.6.1、canonical Project/Manifest、標準equation-evidence --buildを使います。PYTHONPATH/PYTHONHOMEを外した隔離childでinstalled packageとcheckoutのhash、Julia worker実行証拠、native raw不変、区間の独立対照、保存再読込、Final未アクセスを検証します。ゼロ初期値・境界端点・曲線scopeも同じdriverが担当し、過去reviewの一時probeを恒久入口へ増やしません。[現行形式での実行と検証](validation.md)を分けて参照します。全手法の探索性能評価ではありません。


## 4. 5手法の原理と接続

### 比較表

| 手法・採用版 | 公式方式 | 長所を生かす場面 | 短所・本基盤の重要限定 |
| --- | --- | --- | --- |
| PySR 2.7.2 | 進化的な式木と定数最適化 | 演算構成が未知、複数の精度/複雑度候補がほしい | 確率探索と資源に依存。native Paretoと共通Paretoは別 |
| ParFam `e10379a…` | パラメトリック関数族の連続最適化と削減 | 多項式・有理式・指定関数が妥当 | 指定族外は対象外。非凸最適化、early stopで未訪問族が残る |
| TorchSISSO 0.1.8 | 特徴展開→SIS→疎線形fit | 少数記述子からなる関係を比較したい | 展開のメモリとheuristic screening。native次元探索は係数無次元の記述子選択 |
| E2E 固定model1 | Transformerが式と係数を提案→BFGS | 異なる提案分布を比較へ加えたい | 事前学習分布、1〜10入力、CPU。重みの再学習・一般単位誘導はしない |
| PhySO 1.1.11 | 単位prior付きRNN→定数fit→reward→更新 | 次元情報を構造探索へ使いたい | 定数単位catalogと資源に依存。priorの整合と物理正解は別 |

原理は文献[1]〜[5]、以下の接続・限定は本基盤adapterと回帰テストを根拠とします。論文の比較結果を本基盤の性能結果へ転用しません。

### 4.1 PySR

- 公式接続: operator、入れ子、引数サイズ、予算、Hall of Fame、`TemplateExpressionSpec`。式木と外側parameter vectorから保存し、文字列表示を再解釈しません。[公式固定版](https://github.com/MilesCranmer/PySR/blob/v2.7.2/pysr/sr.py)
- 基盤拡張: source予算gate、hard応答のInf fitness、soft有限罰則。`unit_mode=soft`は公式次元罰則、hardはfitness内で次元違反をInfにする厳格化で、生成文法による禁止ではありません。
- 定数単位: 公式既定の `dimensionless_constants_only=False` では自由係数はwildcard。書出しは共通の厳密次元補完を使い、templateの各slotも合成前に補完します。非一意な係数次元や物理的な意味を推測しません。
- 単位探索: 通常式は固定nativeの次元fitness、templateは固定版の `violates_dimensional_constraints` を各slotの実木・仮引数単位・出力単位へ接続します。hardは全体式fitnessで違反をInf、softは一度の有限罰則とし、構造探索と共同係数最適化に作用します。固定外枠は宣言したslot・外側係数単位で事前確認し、不明・矛盾を拒否します。共有/独立slotと外側自由係数を保持します。公式の通常template動作に自動で備わる機能ではなく、本基盤の明示接続です。[固定2.7.2の接続点](https://github.com/MilesCranmer/SymbolicRegression.jl/blob/v2.7.2/src/DimensionalAnalysis.jl#L219-L245)
- 境界: template＋真の変数subsetは事前拒否。通常式の応答条件は元schemaで検査した後、native入力列だけを射影します。元座標の予算と目的関数はpreflightで解決します。共通 `unit_search:true` 要求時は既定でhardへ解決します。
- 未知slotの局所演算制約はJuliaの全体式fitnessが各slotの実木を検査します。許可外の演算やformalの範囲外の変数を含む提案はInfです。共有slotの複数呼出し、独立slot、固定外側係数、自由外側係数を同時に使い、元の観測値と全体式で評価できます。自由外側係数は既定で宣言値 `value` から開始します。無境界だけのときは `template_parameter_initialization: native` も指定できます。
- 外側自由係数に上下限があるときは、基盤が固定SymbolicRegression 2.7.2とOptim 2.2.2に専用の型で接続し、全Trainで元の観測値と全体式を閉区間内で共同fitします。片側・両側と無境界の係数を併用できます。変異の提案、再始動点、差分評価の段階で境界を維持します。上下同値は固定係数を宣言します。境界付きのnative乱数初期化とmultiprocessingは事前に拒否します。差分は追加の全体目的評価を使い、native予算への評価回数に含めます。`optimizer_f_calls_limit` で各開始点の評価回数を明示できます。有限点の応答条件を併用した場合、可行解の発見や収束は保証しません。
- 基盤既定: serial/deterministic、100 iterations、8 populations、population40。公式の品質推奨ではありません。soft重みはnative lossの尺度次第で相対強度が変わります。
- 中断: 通常式はrun identityと同世代CSV/backupを検証し、writer停止後にCSV-onlyで回収。pickleを読みません。回収はpartialで、template・実行markerなし・破損世代を救済しません。回収の可否とnative固有ファイルの検査はadapterのcan_recover/recoverが所有し、共通workerは手法名やCSV名で分岐しません。

### 4.2 ParFam

- 公式の多項式/有理式/指定関数族を使い、DL-ParFamの学習済み誘導とは区別します。採用commitは `e10379a0e19238b50178492c48da0d0444d4898f`。
- 基盤拡張: 族のsource予算をfit前に判定。`family_search=up_to` は低次数族を補完し、`fixed`と探索集合が異なります。hard応答は係数fit、pruning refit、family評価へ同じ有限点条件を適用します。softとunit_searchは未対応。
- 既知外枠: 単一shared-slot・外側固定係数を全体yに対するstrict-real予測へ接続。native族探索・共同係数fit・削減を維持します。複数slot、外側free、nested、input map、template＋subsetは拒否。
- 係数次元: nativeが単位を出さない係数は共通の厳密補完の対象です。slot出力と全formalが明示unit1の規約も保持します。非一意・未知・rad等を恣意的な単位へ置き換えず、native unit_search対応とは呼びません。
- 非有限autogradはlocal fit失敗。別hop/startは継続できますが、数値差分・epsilon・勾配ゼロ化へ無言に切り替えません。pruning失敗は直前の完了係数を保持。
- 明示の `filter` は応答点の有無でnativeの目的関数を変えません。内側有理式は同一観測を混合・単独バッチでも照合し、値や無効性が他の行に依存する場合は点ごとの式として受理しません。この照合は検査点に限定します。
- 基盤既定maxiter50/repetitions1。全Train受領とwinner調整5000行上限、native内部80/20と共通Selectionを区別。solve要求数・optimizer返値数・可行性・収束は別記録です。
- 中断時は、`completed_families` では完了・照合済みの族と当該fit記録を、`winner` ではnativeが選定済みのwinnerを、後続の調整前から保存します。回収した候補はpartialとして評価できます。未完了のfitやoptimizer状態は復元しません。

### 4.3 TorchSISSO

- nativeの特徴展開、SIS screening、少数記述子の組合せ、線形fit、残差更新を維持します。[公式実装](https://github.com/PaulsonLab/TorchSISSO)
- hard応答のLP/SLSQPは同じsolve内でβ=β0+Dγへ可逆変換し、中心化教師・目的・行列・boundsを一貫して扱います。元係数・元条件へ戻して厳密再確認し、収束と可行seedを区別します。templateだけのobjective_scale指定は削除しました。全Train・候補・SIS・探索条件は変更しません。
- 基盤拡張: descriptorのsource予算を標準化前、組合せ予算をsolve前へ適用。組合せはnativeと同じ位置順・重複・全候補をstreamで列挙し、同じ最小二乗を分割実行します。最初の同点/NaNの選択も保持します。64MiBは同時solveテンソルの資源目安で、候補予算でも単一solve/LAPACK/特徴bankの上限でもありません。hard応答も同じ組合せstreamを使い、screening・残差更新を維持します。全中間特徴メモリの上限でも、全構造の網羅でもありません。
- 次元: `dimensional=true` はtarget次元の記述子を選ぶ方式で、係数無次元・切片target単位。任意の単位付き係数を追加しません。例えば密度と時間の乗除・べきだけから圧力へ次元到達しない問題は解決できません。
- 次元の事前検査では、実際にnativeへ渡す入力列のSI7基本次元の指数ベクトルを使い、目的の指数ベクトルがその有理線形包の外にある場合だけ到達不能として拒否します。既知外枠ではslotの仮引数と出力を使います。線形包に入る場合はnative展開へ進み、記述子の生成は許可演算や展開深さに依存します。
- nativeの線形式に必要な加算と乗算を事前に検査します。次元付き候補の独立probeでは選ばれた記述子のnative演算を再生し、probeの無効値を点別に照合します。Trainの展開と次元判定は元のnative経路です。
- 既知外枠は `dimensional=true` の固定アフィン外枠です。固定非零係数の単一呼出しと同一引数での反復では、既知項を引いた観測に対してnative SISを使います。
- 等しい固定非零係数で一次元の共有slotを異なる2変数に適用する場合は、各呼出しで同じnative記述子を展開します。対応する記述子を観測ごとに平均し、既知項を引いた元yを合計倍率で割って、元観測1行につき1行でSISと係数fitを行います。元の二乗誤差はこの二乗誤差に合計倍率の二乗を掛けたものです。制約点・書出しの数値照合では元の外枠と両呼出しを復元し、片側の無効性を保持します。非線形外枠、不等な倍率、変数依存倍率、複合引数の異なる反復、外側free、独立複数slot、nested、map/subset、softは適用範囲外です。
- 既定 `n_expansion=2, n_term=3, k=10, dimensional=false`。全精度係数と記述子を保存。寄与を物理機構の重要度とは認定しません。

### 4.4 E2E

- 固定公式commit `c4144c99d078dd611795338e24fb3da49a32b9d8`、model1を使用。式と係数の提案→native NoRef/BFGS。事前学習重みを利用し、入力データで再学習しません。[公式固定README](https://github.com/facebookresearch/symbolicregression/blob/c4144c99d078dd611795338e24fb3da49a32b9d8/README.md)
- 全Trainの固定正規化、200点以下のbag、microbatch生成、全候補統合、native順位/重複除去/refinement。BFGSはdownsample=-1。bagサイズは総行数上限ではありません。`max_train_rows=1024` はguard、nullで全行を明示。threads/microbatch変更は同seedでも候補を変え得ます。
- 基盤拡張: prefix構文、変数参照、source予算、既定operator_maskを生成へ適用。演算maskを明示falseにした経路は事後判定対照です。通常式の `allowed_variables` は正規化・encoder・BFGSに渡す列を限定し、生成・保存式のIDを元列に戻します。既存保存物は当時の入力範囲を保持します。
- hard応答: export/parityを通った全供給候補に元yのSLSQP係数fit variantを作り、NoRef/BFGS原本と別lineageで保存。decoderは応答条件付きではありません。整数literal・scaler定数を自由化しません。
- hard応答fit前の書出し・照合済み原候補と、途中までに完了・受理されたvariantを回収できます。区間証明を必須にしたrunでは証明済みvariantのみ回収対象です。native推論・BFGS内部で実行中の作業は復元しません。
- 通常式では、固定nativeが重複除去したNoRefと、全TrainでBFGSから戻った候補を、最終順位が確定する前にも保存します。中断版のIDは完了順、通常完了版はnative最終順位です。区間証明必須と既知affine外枠の経路では、既存の受理・保存の段階を使います。
- hard応答searchで書き出す通常式の原候補には、係数fit前であることを候補単位で記録します。要求したfitを経ていない原候補は数値と事後検査を保持したまま、同じ探索時要求のあるstudyで代表不適格になります。手法の対応宣言と個々の候補への適用実績を区別します。
- 既知外枠の対象は `y=b(X)+a*h(X)`、固定非零a、単一slot、全X同順の同一呼出し、working各量の明示unit1です。既知項の有限性を宣言範囲で確認し、元の浮動小数点演算順序で元yへの復元を照合したslot観測をnativeへ渡します。外枠を組み立てた後は全Trainの元yに対して係数をfitします。凍結した単位換算・affine chartはsource ASTへ展開し、decoderはslotのworkingノード上限と、外枠・共有呼出し展開後の全体sourceノード上限を両方守ります。出力換算は全体式に一度だけ数えます。
- 任意 `rational_domain_admission`: **1元有理AST＋有限点hard応答search**だけ。元座標の宣言閉区間で全中間分母非零を厳密判定し、実訪問した改善係数の保持と最終受理へ使います。decoderやSLSQP目的を区間条件化しません。safeは零分母不在だけで、IEEE有限性・全域単調性・可行解発見を保証しません。
- この追加は既定無効。`column`, `interval`, `max_calls`, `max_total_operations` の全指定が必要。unknown/unsafe/out_of_scopeをsafeにせず、未証明原候補へfallbackしません。探索全体で証明予算を共有し、最終再検査も消費。1呼出し上限はノード256、次数32、整数4096bit、20000有理演算charge。domain単独、filter、複数元入力、他4手法、比較時再fitとの併用は未対応です。
- 証拠は区間・単位・固定係数式hashと保存し、load/predictで再証明しません。係数を変更した別variantへ証明を継承しません。

### 4.5 PhySO

- RNN生成→定数fit→reward→RNN更新のループを維持。単なるランダム式生成ではありません。入力/出力/固定・自由定数の次元をPhysicalUnitsPriorへ渡します。native priorのnonzero epsilonを絶対保証とは呼びません。[公式機能資料](https://physo.readthedocs.io/en/latest/r_features.html)
- 基盤拡張: source予算のweighted prefix priorをsampling前へ適用。hard応答は各完成・単位適格候補の共通SLSQP fit→native定数へ書戻し→予測/適合確認→reward→RNN更新。公式LBFGSの明示置換で、生成文法の応答条件化ではありません。softは拒否。
- 既知外枠: 公式candidate_wrapperを利用。単一native programと係数tensorを共有し、全体の元yへfit/rewardを計算。外側固定係数、元schemaと同じ仮引数名/順序/canonical単位、variable-leaf呼出しに限定。
- strict-real中間mask、非有限勾配でlocal fit失敗は独自拡張。固定source hashを確認しsequential worker内だけ補正、終了時に復元。複数slot、外側free、nested、composed引数、map/subset、templateのrootn、thread/reentrant利用は対象外。
- 既定lightweightはconfig0由来batch128/epochs5/max_n_evaluations2000。公式batchはconfig0=1000、config1=10000、config2=2000、公式epochsは全て1e9。config1/2は有限予算の明示を要求。presetを無変更で実行したとは表示しません。
- 優先順: preset→lightweight値→明示options→source/演算prior調整→CPU/thread。elite数 `int(batch_size*risk_factor)` が0の設定は事前拒否し、batch/riskを自動調整しません。
- 正のrewardの候補が得られない完了runは候補なしとして保存します。ParFamとPhySOのTorch設定は各呼出しの範囲で使い、終了時に呼出元の設定へ戻します。
- 同一探索内で、固定nativeの演算・prefix・係数の全精度値と実行条件が一致する直前の書出し候補について、変換と数値照合を再利用します。順序、報酬、更新、保存頻度はnativeの処理に従います。カスタム領域は毎回照合します。
- `max_time_step` 未指定はsource max_nodesと同値。明示値はclipせず系列容量とHardLength上限へ反映し、source/slot予算は別に維持。T=1のnative min0と実効AST最短1を区別。horizon変更は探索条件の変更です。
- 汎用不要保持の除去とint32表現圧縮は小比較で値/RNG/勾配/候補/保存を照合した限定実証。別8GiB試験の50epoch/100k生成・約6.37GiB peakの完走例を、全データの必要RAMへ一般化しません。元6GiB試験はOOM未完のままです。

### 4.6 共通の変数制限と任意経路

主5手法は `allowed_variables` に従ってnativeに渡す列を探索前に射影します。元schema順とIDを保持し、共通domain・条件stencil・保存推論は全schemaを使います。次元誘導は実際にnativeへ渡す列とtargetを検査します。0列、input mapや真のsubsetを含む一部のtemplateは適用範囲外です。

mean/linearは基準、known_formはslotなしの係数推定、template_enumerationはcoreの有限AST文法です。通常E2Eの固定アフィン外枠はE2E adapterの内部処理です。要求を別手法や別の式へ置き換えません。任意profileの総当たりや機能数合わせを通常運用の目的としません。

## 5. 出力・保存

hypotheses.evaluate_prediction(record, X)は固定working座標で値と式・入力・target・regionのmaskを返します。Prediction.evaluateは公開座標の変換を含む同じ実行で、strict predictは無効maskを拒否します。raw scalarモデルもPredictionへbindし、別の式実行・domain判定を持ちません。

描画層は保存済みの式・数値・無効mask・条件を表示し、探索や採点を逆呼出ししません。一般質問は完全な保存payloadをdetailsとしてCSV/TXTへ渡し、conditional_intervalだけに端点・confidenceの表示を使います。presentation bundleは現writerのmetadata/とlayout3だけを読みます。数式はグラフと分け、長式の完全TXTと元CSVを残します。単一系列は黒、多系列は手法色と線種を対応させ、等アスペクトの観測対予測、整数ノード目盛、明示offset/対数目盛を使います。ゼロをepsilonへ置換せず、無効点を跨ぐ線を引きません。通常出力は候補別/pair別で、保存pairから一部だけを隠れて描く制限を設けません。共通pathのidentityがなければ応答を重ねません。代表表示で原候補を削除せず、読込メモリ一定も保証しません。

通常の標準出力は実行・適格性、代表式と成立条件、同一Selection行の予測差を扱います。代表式の成立条件は既存の `interpretation` により部分式単位で評価し、Train/Selectionの観測点で確認した範囲・無効性を保存します。凍結した係数・座標は式と対応付け、有限点の証拠と宣言区間の証明を区別します。任意の経路、項の値、係数プロファイルは対象を指定します。 成立条件はoperatorsの共通guardを使い、開/閉境界・非零を具体的な不等式で保存します。公開入力で表すoperandにも凍結入力mapだけを使い、workingの閾値・単位へ全体targetのscale/offsetを混ぜません。HTML/TXT/CSVは同じcondition_textを描画します。

代表間の集計は、同じ行の予測差RMSと符号付き対応MSE差を、群・指定層・指定領域・Train各軸の範囲区分に記録します。双方の予測が有限であるmaskと、差が浮動小数点で表現可能であるmaskを区別します。同一手法・seed・適用schemaで元座標のノード数が少ない適格なPareto候補は、Selection比較で簡潔な対案として表示します。再描画は固定代表を参照し、比較からのFinal・外部監査は保存studyの指標と代表規則にIDが一致することを観測の採点前に確認します。

代表比較のFinal監査は、計画で指定したworking目的変数単位のRMSE上限と全行の有限予測を判定します。事前に固定した `strata_column` があれば同じ基準を各層にも適用し、全体と各層の判定を個別に保存します。初回アクセスの記録はFinal採点前に確保し、同じ準備済み問題で未完了の記録が残る場合も再実行は事後監査に分類します。

Finalの固定予測採点は`selection._score_frozen_pool`へ集約します。finalizeの予測用途では採用した単一IDを渡し、共通scorerが露出記録・Final読込・予測・mask・指標・監査保存を行います。finalizeは保存した監査からresult_summaryとmodel metadataへ投影し、再採点しません。decisionの許容条件とStudyの記述的基準は別に保持します。Finalなしの保存、係数・応答用途にはこのFinal採点を追加しません。既存監査を自動発見する機能も追加せず、result_summaryは参照監査のpathとhashを必須とします。

通常launcherは、明示されたstudy planの単位、観測ID、評価座標、層ラベルをprepare直後に解決し、候補IDへの参照は候補が確定した時点で検査します。studyと採点要約の区画別行数・群数は準備時の固定分割に由来します。記録する群はユーザーが宣言した列であり、件数は測定の統計的独立性を表しません。

`benchmarks/score.py --comparison ... --audit ...` は完了済み監査のpoolと予測配列のhash、元study・比較・採点対象IDを確認し、採点要約と図表を新規出力先に作ります。元のFinalや候補予測を再実行せず、証拠区分は保存された監査のものを読みます。局所露出確認の範囲は準備済みrunと由来が結び付いた候補です。

新規監査は凍結poolに `audit_result_schema` を記録します。`predictions.npz` の `audit_result_sha256` は、NPZ自身のハッシュ項目を除く `audit.json` の内容を照合し、`audit.json` はNPZ全体のハッシュを照合します。共通の `load_audit` が誤差・件数・履歴・証拠区分も検証します。完了結果とのbindingがない監査は受理しません。

外部観測の監査では元の比較が必須です。宣言単位、元の全観測とのsample ID・群IDの重複、外部表のhashと行数を確認し、候補とともに固定してから外部目的変数を数値化します。外部目的変数は作業座標へ変換して準備時と同じ宣言範囲で検査し、範囲外の観測があればIDと理由を示して監査を拒否します。無効予測の行を保持し、内部Finalとは別の監査として表の由来と露出履歴を保存します。表示単位で数値を表現できない場合は該当箇所の表示を欠測として扱い、保存済み作業座標の有効率・判定は維持します。IDの非重複は統計的独立性や学習時の未露出を証明しません。

固定代表の監査は、保存されたTrainの各実行座標の最小値・最大値で、範囲内、少なくとも一軸が範囲外、実行座標無効を記録します。宣言した層、Train範囲、事前の名前付き領域についてRMSEと有効予測率を保存します。名前付き領域はSelectionと同じ座標解決を使い、領域ごとの所属マスクを保存します。空または無効な領域は未評価・判定不能の理由を保持します。各軸の範囲内という記録から、変数の組合せ全体の支持や科学的な適用可能性までは導けません。

任意のstudy planの `prediction_comparison` は対照のengine/seed、既存の名前付き領域、目的変数の差の単位での最小RMSE改善幅を受け取ります。比較で対照の代表IDを固定します。監査は計画・固定ID・適用領域を照合し、同じ領域の全観測に対する対照RMSEから候補RMSEを引きます。空領域や無効予測を含む場合は判定保留とし、有効件数と理由を保存します。改善幅の充足、絶対RMSEの許容値、独立性・露出履歴は別々の証拠です。

固定式の閉区間検査は、既存 `interpretation` に `rational_interval` を指定します。公開座標の1変数を動かし、他の入力は公開単位で固定します。凍結係数と公開座標の有理ASTを厳密有理数として評価し、全中間分母の零点と、任意指定の弱単調性を検査します。中間の穴を相殺で消しません。証明、反例、計算予算による未確定、対象外を保存します。この証拠の対象は指定断面の実数演算で、探索fitness、IEEE有限性、観測支持、物理法則は別です。

study planの `required_rational_interval` は、単一の明示予測式または宣言済みの予測射影について、同じ公開座標・断面の証拠を採用条件にします。`choose` はstudy、候補ID、実行subject、作業座標の式ハッシュ、評価条件と保存結果のハッシュを照合し、`safe` と、弱単調性を指定した場合の `proven` を要求します。`finalize` はFinalを開く前に対応する保存証拠を再照合します。`required_analyses`は指定した解析の完了を要求する条件です。科学的支持・区間の精度・観測支持は、それぞれの意味と保存証拠を別に照合します。

比較のsubjectはrelation参照・state hash・view・settingsを含み、同じ文字列表現でも値・残差・ensemble分位を混ぜません。RMSE/MAE/R²、finite率、適格性、native目的、source複雑度は別指標です。

明示した全式と制限式は、それぞれ固有IDと係数を持ちます。明示fitとprofileの派生結果は共通writerで保存し、元候補・Train・列順・凍結座標・要求へのbindingを保持します。`choose`のaudit_idsはSelectionで固定し、Final/外部監査では同じ順序とIDを照合します。表示は保存証拠だけを読み、監査前の判断を変更しません。

同行監査の左右IDは、比較に保存されたペアの向きを保持して、監査対象となる候補IDからFinal・外部観測の読込前に確定します。通常の手法代表監査も、元の比較があるときは同じ規則を使います。Selectionと監査では同行差の集計を共用し、双方の予測有効、予測差の表現可否、二乗誤差差の表現可否を別に保存します。同じ観測値と左右の予測から二乗誤差差を計算し、丸め済み残差による桁落ちを避けます。単位付きの差は幅の換算、二乗差は幅の二乗の換算を使います。監査は固定候補の記述的比較であり、選択・係数推定の入力にはなりません。描画時に元CSVを再読込して群を補いません。

指定断面のペア表は、studyで解決した `slices` の座標と評価時の保存配列を参照します。宣言された定義域を外れる点や式が無効な点を行として保持します。観測値を持たないため、断面は式の予測が分かれる入力条件を調べるために使います。

| 保存対象 | 対応形式 |
| --- | --- |
| scalar bundle | manifest2、現行判定policy v4 |
| equation | schema1 tree、schema2共有表現・算術tag・template |
| ensemble / implicit | 各schema2の専用loader |
| evaluated prediction | schema3、recordの完全なapplicable_schemaと固定subject |
| prepared problem | schema2、named view・geometry・固定subject |
| prediction interval | schema1、固定predictorと幅unit |
| study | manifest6、hypothesis_pool1 |
| portable result | frozen_equation_result schema1 |

未知version、不正hash、欠損/重複member、矛盾参照を拒否。旧artifactは拒否し、新規実行します。削除や再実行でもFinalの既露出を未使用へ戻しません。hypothesesの共有contextはcanonical JSON bytes完全一致で、bool/int/float/符号付きzeroを混同しません。共有する出典・探索台帳・凍結schemaは一度だけ読み、候補間で共有する変更禁止の値として保持します。候補の式・係数・状態は独立です。source contextを候補ごとに複製しません。

新しいgeneric予測宣言は`Prediction.bind(record, schema, metadata)`でschemaを解決してsubjectへ固定します。既にapplicable_schemaを持つrecordへ異なるschemaを渡すことは拒否します。current Studyのrecordは`Prediction(record, metadata)`で使え、`save_prediction(path, prediction)`は固定済みPrediction一つだけを受けます。新規schema3には独立したトップレベルschemaを保存せず、readerも第二のschemaを拒否します。変更した宣言は新規bindを使います。

finalizeの予測器保存は全kindで既存Predictionとsave_predictionへ統一し、`model_bundle`は`prediction.json`を指します。再利用には`load_prediction`を使います。評価済みscalarだけをraw save_modelへ渡してschemaを組み立て直す経路は使いません。raw save_modelは独立したscalar宣言、load_modelは現行scalar ZIPだけを読みます。

レポート出力はmanifestを検証し、そのレポートに必要な保存配列だけを読込みます。図表は未公開の出力先に順次書き、全体が完成した時点で公開します。全Selection候補の密な表を指定したときのデータ量は候補数と観測行数の積に比例します。portable内のreport JSONは同じ値とschemaを空白を省いて保存します。

共通JSON・候補JSONL・completed progress・回収native artifactは、同directoryの一意な一時file→flush/fsync→atomic replaceで公開します。ホスト実行記録は標準ライブラリだけで同じ保存手順を守り、model ZIPとレポート全体も一時保存から公開します。後始末に失敗しても元の保存例外を保持します。manifestは証拠完了後に作成し、pendingやmanifestなしは完成studyではありません。任意OS・ハード障害のtransaction保証ではありません。filesystemの書込・置換・cleanup失敗はその場で理由を保存します。

通常launcherは解決済みイメージに実行ごとの一時参照を付け、終了時にその参照を外します。別の再ビルドが共通tagを差し替えても、各段階のイメージと保存したIDを揃えます。

各探索workerの終了コードを記録します。専用Dockerのcgroup v2で `memory.events.local` を読める場合は、探索中のOOM kill増分も記録します。時間上限到達の処理とworkerの結果書出しがともにない場合に、workerのSIGKILLとOOM kill増分を確認できた停止を `cgroup_oom_kill` とします。これはコンテナ単位の観測です。回収には既存のhash検証済み候補を使い、原因と回収結果を同時に保持します。

探索コンテナ自体が失敗した場合、ホストは既存のCIDファイルが指すコンテナだけを照会し、Dockerの停止状態を回収してから削除します。停止状態に `OOMKilled=true` があれば `container_oom_kill`、終了コードだけ確認できる場合は `container_exit` です。コンテナ終了コードとworker終了コードは別に記録します。

コンテナの停止と削除を確認でき、`completed_progress.json` が公開済みなら、同一の固定imageで回収を一度試みます。準備済みTrain、元のjob、保存時image、候補のhash・所属・照合記録を検証して `partial` を公開します。完全に保存された探索結果があればそれを使います。通常の探索中断では、部分継続を許可した実行は後続手法・Selectionへ進み、許可しない実行は回収結果を保存したうえで元の終了コードで止まります。容量停止では部分継続の設定にかかわらず後続手法へ進みません。回収対象は既にportableとして完了した式で、探索や係数fitの再開を伴いません。

`export_result`は元checkoutなしで読むdata-only結果ですが、評価点・残差等を含みます。raw観測全体・asset・extensionコード・全解析依存は自動収集しません。readout-onlyは予測器なしを明示しpredictを拒否します。予測区間と採用判断は同じ固定候補・区間hashへ結び付けます。

## 6. 検証・拡張・運用

### 検証の層

評価データは[用途ごとの代表7件](../data/README.md)へ集約します。多変量実測Yacht、構造と規模refraction、少数実測Langmuir、同地点の外部年次NOAA、非線形とノイズ/OODのnonlinear_noisy_ood、複数単位と不要特徴dimensional_sparse、共通係数solverのChwirut2を担当にします。同じ評価用途を持つ旧データの再実行は残件へ含めず、機構の固有境界は既存テスト・小さい対照で確認します。結果削除後もFinal露出の事実はデータ側で保持します。

| 層 | 確かめること | 証明しないこと |
| --- | --- | --- |
| 入力・fast回帰 | 不正値、漏洩、domain反例、固定係数、保存と再読込 | native実行・探索品質 |
| 小native機構試験 | 実入力、制約のnative伝播、独立oracle、保存後predict | 広い実データ有用性 |
| 固定比較実験 | 指定データ/分割/seed/予算の性能・状態 | 他条件の優位性・因果識別 |
| installed/image確認 | import root、source/wheel/image/asset一致 | 別OS/GPUの再現性 |
| 図の受入確認 | 全ラベル、欠測/無効表示、元CSV、数式、保存値忠実性 | 統計的・科学的結論 |

通常fast試験は `python scripts/run_linux.py --build -- python -m pytest tests -q`。source試験はtests/conftest.pyがchild workerへもcheckoutのPYTHONPATHを渡し、旧installedとの混在を防ぎます。installed受入はこの環境を明示除去し、隔離childで検証します。nativeは固定profileと準備済み資産のもとで明示 `-m native`。詳細は [tests/README.md](../tests/README.md)。passed/failed/skipped/未実施を別に報告し、件数を品質の目的にしません。

単位の受入は電流×時間、物質量÷質量、圧力、温度、量種不明の反例を使い、変換前後と保存再読込を照合します。native探索の受入と、対象用途での科学的な性能評価を分けます。

複数runの比較は、明示した準備済みrunの手法とseedの組を分母にします。探索結果の公開情報と、study・比較・監査のハッシュおよび主張する代表IDを照合して、探索未実施、ブロック、候補なし、未評価、未監査を保存します。目的、単位、評価区分、履歴とデータ・分割の指紋はrunごとの証拠です。 [保存結果の横断集計](../benchmarks/README.md#保存した実行を読む)

### 保存証拠と現在の意味保持



ParFamの族auditは、要求上限、元ASTコスト、fit前の採否と実fit状態を記録します。表示は保存値を使い、除外・未実行・有限fitなし・有限結果ありを区別します。solver収束や未保存の停止原因を推測しません。係数次元の説明も保存済みinferenceを読み、表示時の推論・式変形・再fitはしません。

全native/GPUのclean build、全外部接続、未知物理の発見は一括確認済みではありません。用途ごとの独立観測と許容条件は別に固定します。

### 未知単位・差分role・反例点の共通処理

未知単位が含まれる式も、加減算、関数引数、固定べき、target、共有係数の既知条件を保持して整合だけを検査します。有理指数の消去と既存Unitのscale/cycle比較を使い、単位名・物理分野で分岐しません。例えば `L[m]+(t[s]+u[unknown])` やm/cmの座標矛盾はfail、`L+u`の整合可能な未知はunknownのままです。一般の学習べきや表現不能な単位計算から単位を推測しません。ASTや予測を相殺・並べ替えで修復しません。

既知differenceは、coherent無次元scalarとの乗算両順とdifference/scalarで保持します。scalarの証明は既存の単位検査を小さい子式へ適用し、係数値や固定/自由で判定しません。温度差・位置差に共通です。一般式の未推論roleを一律拒否せず、既知value/differenceの衝突を拒否します。

反例の `counterexample_X` は保存されたworking点を保持します。表示viewにworking列・単位・座標名と、凍結inverse/単位換算による `counterexample_inputs` / `counterexample_input_units` を付け、HTMLとCSVへ出します。公開点を復元できない非有限変換には理由を付け、推測で座標を補いません。表示時に予測・採点・同値判定を再実行しません。

scalar bundleは`equation_check_policy: unit-relations-and-roles/v4`と現行unit resolverを必須とします。読込時もAST・量のrole・凍結座標を確認します。旧policyと旧subject signatureの移行は行いません。

scalarモデルの保存と読込では、`data.validate_model_coordinates` がsource入力とtargetの凍結mapを検査します。source/problemの意味、有限非零scale・有限offset、既知roleと公開単位の整合を確認します。prepare由来の数量mapおよび異なる単位座標間のmapは、凍結unit definitionsと `quantity_conversion` のscale/offsetへ照合します。既知differenceへの非零originは拒否します。bare mapでsource/problemが同じ数値単位座標の場合は、明示affine校正として保持し、単位換算に置換しません。これはunit1だけの例外ではなく、同一座標の数値校正です。input_geometry付きではsource変数が公開単位の所有元です。検査は保存境界で行い、予測時に修復・再推定しません。


### adapterを追加・変更する

1. 固定nativeの接続点とユーザーの要求を確認し、`capabilities / discover`と明示registryへ実装する。静的`validate_request`は既存外部adapterには任意で、主5手法は提供する。未提供をnative準備完了として扱わない。
2. 既存runner/worker/checked_candidate/保存評価を再利用し、新しい汎用階層や代替fallbackを増やさない。
3. requestのX/y/row_idsはTrainだけ、列順はvariables、単位は解決済み。二重変換しない。
4. 不正併用の事前拒否、nativeへの実伝播、独立数値照合、保存再読込、異なる問題構造の小試験を追加する。
5. 本書とユーザーマニュアル、該当実行例を同時更新。機構確認と性能評価を分ける。

通常launcherの--runtime-extensionsは同じ明示宣言を全container stageへ渡し、prepareで解決したmodule/version/source/helper指紋をstateへ固定します。後続stageは明示宣言と固定指紋を再照合します。search.runtimes.<engine>.profileは既存profile名を明示し、未指定の逆引きは一意な場合だけ採用します。

外部extensionは同module/version/sourceを `register_runtime_extension` で明示登録します。単独register_engineは別workerへの導入ではありません。helperは `__implementation_files__` で宣言し、保存artifactからcodeを自動導入しません。

新規prepare、Prediction.bindとraw scalar model writerはextension domainへ所有runtimeのmodule/version/source/helper指紋を凍結します。domainの再帰構造と既存geometryを使い、membership・明示検査点のcallback呼出し前に現在の明示登録済み実装と照合します。save_predictionは固定済みschemaとsubjectを検査し、metadataから換算・領域を作り直しません。readerは凍結された実装指紋を要求し、後付けしません。同versionでも異なる実装での予測を拒否します。

### ストレージと保存失敗

目的は、探索条件と科学的な根拠を保持したまま、保存先を明示し、重複保存と容量不足による成果破損を抑えることです。RAM、ホスト実ディスク、Docker/WSLゲスト内の空きは別に扱います。容量確認のためにSelection/Finalの対象値を探索側へ開きません。

| 責務 | 現在の実装と境界 |
| --- | --- |
| 共通保存 | JSON、候補JSONL、completed snapshotと回収native artifactは、同じ親directoryの一意な一時fileへ書き、flush/fsync後に置換する。JSONLは行ごとにstreamへ書く。書込・同期・置換に失敗したら旧正常fileを保持し、後始末の失敗で元の例外を隠さない |
| 探索と保存の状態 | native終了と保存失敗を分離し、`storage_error` を記録する。未公開の候補をexport済みと数えない。任意snapshotのI/O失敗は記録し、最終保存の失敗を成功にしない。snapshotサイズ上限による未保存とI/O失敗・式検証の失敗も区別する |
| 容量観測 | launcherの起動前・stage境界と実行中約5秒間隔でhost出力先、宣言された追加host領域、guest出力先・Linux scratch・rootを別々に確認する。最新値・check数等を既存execution記録へ保存し、無制限の時系列を増やさない |
| 明示的余裕 | `--storage-reserve` は非負bytesまたは整数k/m/gで、各filesystemへ残したい空きを指定する。既知の増分はhostのexecution JSONを原子置換する一時file分だけ。既存fileは観測済み使用量なので二重加算しない。native中間物・候補・評価配列の将来増分は未知と表示する |
| 出力と一時領域 | project内のpathは `/work/...` を維持する。明示した外部専用絶対 `--output-root` は `/run-output` へmountし、外部root使用時の相対 `--run-dir` はそのrootを基準にする。sourceはread-only、宣言rootだけwrite可能。nativeのTMPDIR/TMP/TEMPは所有container内のLinux `/tmp` に置き、Windows bindの意味へ変えない |
| 所有物の後始末 | CIDとguest観測用directoryは宣言出力root内でrun所有にする。所有containerの停止・削除が未確認ならCIDを保持する。容量停止は `storage_capacity` とし、停止確認済みのcompleted snapshotから既存回収処理を試す。容量が戻らなければsnapshotを保持して止める。`allow_partial_engines` でも容量停止後に他モデルを継続しない |
| 出力の大きさ | 通常 `report.json` と `plot_data.json` もcompact JSONで保存する。項目・型・係数の精度・全候補・評価配列・invalid mask・代表とFinal履歴は保持する。studyの圧縮NPZ、portable ZIPを使い、新しい保存schemaを増やさない |

`--storage-check-root PATH` はrepeatableなhost容量観測だけで、mountも削除もしません。Docker/WSL仮想ディスクの保存場所が分かる場合は、そのhost directoryを指定します。guest内の空きから物理hostの空きを推定せず、未指定のbackingはunknownのままです。出力先をD等へ変えてもDocker仮想ディスク自体は移設されません。仮想ディスクの移設はモデルcore外の運用設定です。

容量確認は共有ディスクの同時使用や急な増大を防ぐ保証ではありません。既知量と明示reserveを超える空きがあっても、将来のnative出力を保存できる保証にはしません。観測と実際の書込失敗への耐性を組み合わせ、行・特徴・候補予算・手法・精度を無言で変更しません。drive/share全体、home/projectの祖先、symlink転送先、未接続parentを出力rootとして使わず、runは空の専用directoryにします。

原データ・固定split・条件と単位定義・ASTと全精度係数・全候補pool・評価配列と指標・native照合・Final利用履歴は正本です。表示用PNG/HTML/CSVは再生成可能でも、既存manifestから個別に抜き取りません。offline単独配布の自己完結性、回収partialが参照するsnapshot、唯一の証拠を保持します。固定hashの共有assetを利用し、runごとのweight/環境の複製やglobal cache/image/volume pruneを追加しません。snapshotはoptimizer再開を保証しません。


実行環境の保持は固定profile単位とし、通常runごとのhost venvや日付/candidate別imageを作りません。主5と公式係数解析の通常profileはcore/classic/e2e/equation-evidenceです。任意profileの定義・固定依存・assetは保持し、未使用の導入済みimageとは区別します。DockerfileはUV_NO_CACHEを指定し、Juliaのdownload・SHA確認・展開・archive削除を同じRUNへ置きます。uv cacheとvenvのhardlink共有を容量削減量へ二重計上しません。調査と明示削除は[現行形式での実行と検証](validation.md)を参照します。通常処理へglobal pruneや新しい環境管理層は追加しません。

上記storage受入は当時の共通保存経路の証拠です。主5手法の最新sourceでのnative実行・比較・保存再読込の確認範囲は、個々の実行記録で判断します。summary自体を保存できない場合、workerの標準errorへnative状態を出して失敗しますが、parentが保存済みsummaryなしでnative状態を常に復元できるわけではありません。容量停止理由の記録自体が満杯で書けない場合も、全件を必ず `storage_capacity` と分類できる保証はありません。全候補の配列自体が必要な容量はcompact化後も残ります。将来なお問題になると実測された場合に限り、共有配列の一回保存や遅延読込を検討します。TorchSISSOの組合せ一括処理によるRAM不足は別件で、巨大な中間配列を無条件にdiskへ逃がす対処は導入しません。

### 配布・更新

既存変更へreset/cleanをかけません。source、wheel、実行imageの版名だけで一致を推測せず、manifest/hash/import rootを照合します。source exportは `scripts/export_source.py` のallowlistを使い、実測data・結果・weights・runtime・cache・秘密を混ぜません。source/依存の権利とNOTICEを保持し、checkpoint再配布権限を推定しません。

lean offline bundleはnative/Julia/GPU/checkpointを含みません。Linux x86-64 / Python3.11 / glibc2.28以上向けで、Windows PythonへLinuxwheelを導入しません。`MANIFEST.json / RELEASE_STATUS.json / NOTICES / THIRD_PARTY.json`を確認します。

## 7. 根拠・参考文献

一次資料は原理を説明する根拠です。実際に採用した版・独自patch・機能境界は本リポジトリの固定依存、adapter、テストとrun manifestで確認します。latest/mainの資料を固定版の実行証明にしません。以下は2026-11-16に参照確認しました。

1. Miles Cranmer (2023), *Interpretable Machine Learning for Science with PySR and SymbolicRegression.jl*. [論文](https://arxiv.org/abs/2305.01582) / [固定2.7.2 source](https://github.com/MilesCranmer/PySR/blob/v2.7.2/pysr/sr.py)。式木進化と科学計算向けSRの背景。
2. Philipp Scholl, Katharina Bieker, Hillary Hauger, Gitta Kutyniok, *ParFam: (Neural Guided) Symbolic Regression Based on Continuous Global Optimization*. [論文](https://arxiv.org/abs/2310.05537)。連続パラメトリック族の原理。本基盤の採用版は上記commitであり、論文中の全variantを実装した主張ではありません。
3. Madhav Muthyala, Farshud Sorourifar, Joel A. Paulson (2024), *TorchSISSO*. Digital Chemical Engineering 13, 100198. [論文](https://arxiv.org/abs/2410.01752) / [DOI](https://doi.org/10.1016/j.dche.2024.100198) / [公式source](https://github.com/PaulsonLab/TorchSISSO)。特徴展開・SIS・疎回帰の背景。GPU性能の論文結果を本基盤CPU運用へ転用しません。
4. Pierre-Alexandre Kamienny, Stéphane d'Ascoli, Guillaume Lample, François Charton (2022), *End-to-end symbolic regression with transformers*. [論文](https://arxiv.org/abs/2204.10532) / [固定source README](https://github.com/facebookresearch/symbolicregression/blob/c4144c99d078dd611795338e24fb3da49a32b9d8/README.md)。式と係数の同時提案、後段refinementの原理。
5. Wassim Tenachi, Rodrigo Ibata, Foivos I. Diakogiannis (2023), *Deep symbolic regression for physics guided by units constraints*. ApJ 959, 99. [論文](https://arxiv.org/abs/2303.03192) / [DOI](https://doi.org/10.3847/1538-4357/ad014c) / [公式機能資料](https://physo.readthedocs.io/en/latest/r_features.html)。単位制約付き生成・強化学習とwrapper接続の背景。

実装根拠の入口: [入力検査](../pkgs/symbolic/src/ml_platform_symbolic/input_review.py)、[準備](../pkgs/symbolic/src/ml_platform_symbolic/data.py)、[adapter群](../pkgs/symbolic/src/ml_platform_symbolic/engines/)、[比較](../pkgs/symbolic/src/ml_platform_symbolic/equation_comparison.py)、[描画](../pkgs/symbolic/src/ml_platform_symbolic/figure_output.py)、[固定依存](../containers/requirements/)、[テスト責務](../tests/README.md)。
