# 実行と検証の記録

この文書は、何を実行し、どの条件で何を確認できたかを記録する。採用仕様は[開発者仕様書](developer_spec.md)、読解と操作は[ユーザーマニュアル](user_manual.md)、ケースの評価用途と露出履歴は[ベンチマーク入力](../data/README.md)を参照する。同じパッケージ版でも実行payloadの同一性は各記録のSHA256で照合する。記載の `results/` と `build/` はcheckoutルートからのローカルパスで、source exportには含まれない。

## 文書改訂で確認した操作

2026年11月26日。通常launcherと固定 `core` profileを使い、既存実行と分けて `results/documentation-check-20261126-084537/` に出力した。表に示すpayloadは実行記録の識別値の先頭8桁。各実行の完全な値と所有コンテナのcleanup結果は、同じディレクトリ内の `container_execution.json` にある。

| 操作 | 確認内容 | ローカル出力・実行記録 |
| --- | --- | --- |
| `validate examples/input/input_demo.json` | lengthのcmとresponseのmmをmへ対応付けた。固定分割はTrain 6行・Selection 4行・Final 2行、群は3・2・1。linearの応答は探索後のfilter。入力・静的能力の確認を終え、探索・採点は未実行。 | `execution-validate/container_execution.json`（`527abdf5`） |
| 同じ入力で通常の `--compare` | 2候補が保存され、必須の単位判定が `units:unknown` のため適格代表は0件。比較入口から理由を読める。Final未使用、用途採用未実行。 | `task/container_execution.json`、`task/outputs/report.html`、`task/outputs/tables/method_1_candidates.csv`（`527abdf5`） |
| `examples/basic.py` | mean・linear・dictionaryの3候補群と各固定代表、Selectionの3ペアを保存。手法内の候補と固定比較を独立に参照できる。 | `execution-basic/container_execution.json`、`basic/report.html`（`527abdf5`） |
| `examples/formula.py` | 元有理式と比較式を `original`・`comparison` として同梱。新CSVの `x = 0, 1, 2` で元式は `1, 無効, 3`、比較式は `1, 2, 3`。無効理由と元の行ID・使用入力・式状態を対応させた。 | `execution-formula-recheck/container_execution.json`、`formula-recheck/outputs/`、`formula-recheck/new-input-original/`（`dde81dc9`） |

式のみの初回は子コマンドが出力を生成した後、実行中のソース変更を検出したlauncherが失敗を記録した。表には新しいディレクトリで再実行し、payload一致と終了を確認した結果を載せた。主要なHTML、出力索引にある表・図・条件、持出しmanifestと実ファイルのSHA256を照合した。この確認には、新しい主力手法の比較実験や全回帰試験を含まない。

[Chwirut2の実行例](../benchmarks/nist.md)は全54行と公式2開始点を指定する既存手順を再確認し、両開始点が `agreement` となった。式が既知の係数solverの照合で、独立holdoutはない。実行記録は `results/documentation-index-check/nist-execution/container_execution.json`（`dde81dc9`）、結果は `results/documentation-index-check/nist/calculation/results.json`。

配布試験は `build/documentation-check-20261126-084537-source/` のsource export（payload `f8267354`）を読取専用でマウントし、固定coreの依存環境で14件が通過した。source exportの同梱ファイル、文書生成の抽出範囲、配布用README内の導入順を含む。これは隔離したsource試験で、wheelにインストールされた実装の性能評価は含まない。JUnitは `results/documentation-check-20261126-084537/distribution-snapshot.xml`。同じ試験のcheckout上の先行試行は、起動前のimage不一致と、試験中のpayload変更検出でそれぞれ停止した。

source exportの `build/documentation-check-20261126-084537-verified-source/` で、18文書のローカル参照212件、467の同梱ファイルと実行payloadのSHA256、生成したlean READMEを照合した。説明用SVGは構造を検査し、改訂した2点を通常幅で描画して確認した。

オフライン読解の既存試験は、並行して更新されていたソースの中間出力で2種類の失敗を記録した。`f89f1407` は図の `equationLabels` 呼出しで、`f6b8c171` は式表示のJSON読込で停止した。後続checkoutの `15b62c7e0ab5` を実行前後で同じ指紋と確認し、Node 24.18.0でオフライン読解24項目と共有描画20項目を再確認した。`export-recheck-report_runtime.log` と `checkout-recheck-report_runtime.log` に後者の失敗と再確認を残した。この確認は各指紋で実行した表示試験の範囲に限る。

探索ケース6件は設定・計画・観測列・区画の実物を静的に照合した。固定profileの更新中にCLI確認を試みたが、実装指紋が一致せず実行前に停止した。そのため、各現行設定のCLI通過や性能を確認済みとはしていない。文書改訂中に見つかった指定格子の解析偏微分、Sobol、候補範囲等の新しい解析経路はソースの確認範囲であり、その要求を使う新規実行・保存再読込の受入は未確認である。

## 図と固定式比較

### 横断候補、追加解析、大容量出力

- 比較資料のA〜Dを基準域 `[0.8, 1.2]` と外挿域 `[2, 5]` の各101点で照合した。A–Cの無次元予測RMS距離はそれぞれ0.004611506、0.791592475。A/Dの有限予測差、異なる公開AST、同じ点での一階・二階偏微分を別々に照合した。重みゼロの式のguard違反と正の重みの式の違反、共通支持、Studyと式単独のSobolも回帰試験に含めた。 [A〜Dの距離行列](../results/attached-equations-a-d/output/figures/requests/analysis_001_distance_5c44286b7fef_panels.png) [比較解析の試験](../tests/test_comparative_interpretation.py)
- 共通の固定分割でdictionaryとlinearを新規実行し、横断の9有限点、適格Pareto 4点、支配された適格4点、不適格1点を入力と図で照合した。反復の試験では固定代表のASTの一致、失敗、未実行を予定runの分母へ結び付けた。 [横断図](../results/cross-method-pareto-preview/output-reviewed/figures/comparison/candidates/cross_method_1_tradeoff.png) [反復の試験](../tests/test_stability_patterns.py)
- 先行Yachtの全1,015候補から、全1,094図と1,074科学表の復元行、式状態の順序、証拠ownerのSHAを照合した。自己完結HTMLは85,103,131 bytes、report JSONは91,415,832 bytes。HTTP(S)を遮断したChromeの1280pxと430pxで、ParFamのPareto外候補の選択、保存native台帳の復元、固定比較から元のSelection 56行への参照を確認した。 [全件再読込](../results/graph-capacity-proof/roundtrip.json) [ブラウザー検証](../results/graph-capacity-proof/chrome-offline.json)
- 同じ先行Studyを現行CLIで通常比較と横断比較に発行した。横断の保存候補は1,015件、有限描画点342件、Pareto 14件。既露出Finalの固定7式、同じ70行、21組、133数値配列は両方で一致した。 [横断の選択比較](../results/graph-capacity-proof/current-cli/selection/report.html) [Final照合記録](../results/graph-capacity-proof/current-cli/final-invariance.json)
- 描画はNodeとブラウザーで同じ共有幾何22項目とオフラインHTML 25項目を確認した。指定領域の行列と応答・偏微分の組図は、共通軸、式参照、PNG/SVGと元CSVのSHAを結ぶ試験で確認した。Chromeで1120pxと428pxを使い、隣のパネルを閉じても行列、共通の式、可視パネルの尺度を読めることを確認した。 [公開例のレポート](../results/comparative-figures-workflow-v2/reviewed/report.html) [ブラウザー検証](../results/comparative-figures-workflow-v2/chrome-offline.json) [図出力の試験](../tests/test_figure_output.py)
- 現行ソースの固定core launcherで、比較、要求別解析、描画、保存再読込、実行物の受け渡しを含む243件が通過した。 [launcher記録](../results/comparative-figure-check/core/container_execution.json) [回帰試験記録](../results/comparative-figure-check/core/tests.xml)
- Yachtの固定分割・seed 42で7手法を新規実行し、全workerが完了した。ソースを固定した作業ツリーのnative証拠から、現行版で通常比較と横断比較を発行した。全1,015候補、有限描画点342件、固定代表7式と21組を照合した。Selectionの通常 `outputs` はHTML 85,588,282 bytes、report JSON 90,666,082 bytesと101組のPNG/SVGを発行した。既露出Finalの70行、固定7式、21組、133数値配列は横断指定の有無で一致し、監査付き出力はHTML 87,261,368 bytesと192組のPNG/SVGを発行した。全図のCSV、条件、行順、静的画像を照合し、Chromeの1280px・430pxで元行と数式を確認した。 [新規Yachtレポート](../results/yacht-figure-native/check/selection/report.html) [Final監査付きレポート](../results/yacht-figure-native/check/final-cross/output/report.html) [実行と保存の照合](../results/yacht-figure-native/check/verification.json) [オフライン検証](../results/yacht-figure-native/check/chrome-offline.json)

### 固定比較の数式の対応

2026年11月26日。Yachtのmean、linear、PySR、PhySO、TorchSISSO、ParFam、E2Eの固定代表と共通Selection 56行から、誤差対式サイズ、距離行列、観測対予測7枚、残差7枚、予測差21枚を再描画した。図37枚のPNG/SVG、行CSVとSVGのSHA、条件TXTの式記号と保存IDを確認した。概要2図のCSVは変更前とバイト単位で一致した。ParFamとE2Eの差は両式の番号を $f_6$ と $f_7$ として共有し、距離行列の両軸14目盛と色尺度を組版した。 [図と元データの索引](../results/spec-graphs-yacht/tex-comparison/metadata/figure_index.json)

この先行実行では7手法の全候補を含むHTMLが100 MBの保存上限に達し、保存証拠を使って比較図を発行した。短い式を収める凡例と、長い式を参照する欄は、固定coreでYachtの3式を使った通常 `outputs` でも確認した。全候補の通常HTMLの再確認は前節に記した。 [3式のレポート](../results/spec-graphs-yacht/tex-baselines-final/report.html)

固定coreの関連45件、Nodeの共有描画21項目とオフラインHTML24項目が通過した。 [比較と組版の試験結果](../results/spec-graphs-yacht/tex-label-final.xml)

続く数式欄の改訂では、同じYachtの保存比較から37枚を再出力した。全図のCSVが直前の版とバイト単位で一致し、各SVGの組版行が元の表示式と式ごとに一致した。概要図には7式の計33行を収録し、ParFamの14行とE2Eの9行を差分図でも確認した。3手法の通常HTMLでは、図に付く丸め表示と記号式の全行が自己完結の組版データとして存在することを確認した。 [7手法の図と元データ](../results/spec-graphs-yacht/full-equation-comparison/metadata/figure_index.json) · [3手法の通常HTML](../results/spec-graphs-yacht/full-equation-baselines/report.html)

個別手法のレイアウトを反映した版でも、37図のCSV、元行索引、式と部分式の組版行を直前の版と照合した。14図でタイトル直下に式、23図で図下に式を置き、数式欄と描画枠が重ならないことを確認した。7手法のRMSE概要図は対数目盛を使用し、予測差の共通尺度は線形で保持した。3手法の通常HTMLをChromeの1280px・430pxで開き、ペア切替、完全式2件と対応する診断5図、横並びと縦積みを確認した。固定coreの関連52件とNodeの共有描画21項目・HTML24項目が通過した。 [7手法の図と元データ](../results/spec-graphs-yacht/method-layout/metadata/figure_index.json) · [3手法の通常HTML](../results/spec-graphs-yacht/method-layout-html/report.html) · [ブラウザ確認](../results/spec-graphs-yacht/method-layout-html-run/browser-layout.json) · [試験結果](../results/spec-graphs-yacht/method-layout-tests.xml)

### 先行実行の記録

添付の図1–9を、現物の軸、量、系列と保存根拠に対応させて発行した。図1は凍結したYacht/PySR結果の再出力、図2・4・5・8は4式と合成観測の公開例、図3・7・9は宣言式、図6は既知の観測誤差を持つ合成Trainでの公式CICO走査（`equation-evidence`）を使った。

| 図 | 確認した量と出力 |
| --- | --- |
| 1 | 47保存返却、14描画、Pareto外3件。正のSelection RMSEの対数軸。 [候補レポート](../results/evaluation-figures-reviewed/yacht-selection/report.html) |
| 2・8 | 同一4式と81点で、応答、一階偏微分、候補の最小・最大を別々に確認。灰色帯は実際に使ったTrainの圧力軸範囲 `[1, 2]`。 [共通掃引のレポート](../results/evaluation-figures-reviewed/comparison/report.html) |
| 3 | `bP`を正の無次元入力として明示し、49点の対数横軸で解析的な `n = 1/(1+bP)` を照合。 [局所指数](../results/evaluation-figures-reviewed/formula/saturation-final/report.html) |
| 4・5 | 公開ASTの24個の構造セルと、同一Selectionの16個の距離セルを保存根拠と照合。図5の無次元値は保存RMSと許容幅0.25から得た比。 [固定式比較](../results/evaluation-figures-reviewed/comparison/report.html) |
| 6 | 一つの係数を固定して走査し、他の係数を再最適化した点を共通の `−2Δlog L` で表示。95%条件の受理端点は約3.84146。 [尤度プロファイル](../results/evaluation-figures-reviewed/profile-julia/final/report.html) |
| 7 | P–T格子上に一階の `P−T` と混合偏微分 `−1` を別図として発行。破線は隣接する有限格子点の間で補間したゼロの目安。 [感度図](../results/evaluation-figures-reviewed/formula/sensitivity-output/report.html) |
| 9 | 4入力の独立一様分布、基底4096点の明示設計でJansenの一次・全効果を計算。 [Sobol感度](../results/evaluation-figures-reviewed/sobol/report.html) |

6出力一式で画像と条件TXTの実在、図と元行CSVのハッシュを照合した。複数式では同じ記号・凡例と数式欄が対応することをPNGで確認した。合成観測と宣言式の例は図と計算の照合に使った。固定coreで関連128件が通過し、Nodeで共有描画21項目・オフラインHTML24項目が通過した。 [回帰試験の記録](../results/evaluation-figures-reviewed/verified.xml)

候補群の導入時は、固定 `classic` のPySRをYachtの1試行で確認した。47の保存返却のうち14件が図上の有限座標を持ち、その内訳はPareto 11件とPareto外3件。描画不能の33件は理由付きで台帳に残した。代表ID `pysr/42/12@native`、Selection 56行と監査70行の観測ID、予測・残差・入力を保存配列と照合した。確認当時の出力は `results/method-graphs-current/yacht-readout/report.html`、後続の候補表示は `results/candidate-visibility-check/yacht/metadata/output_index.json`。途中の全体試験は未完走で、失敗した18件の再確認は `results/method-graphs-current/rechecked.xml` に記録されている。

要求別の図では、保存式を使う二式応答と元guardの穴、指定格子と局所指数、EffectorのALE、既知誤差を明示した測定候補を、それぞれの保存回答と照合した。公開例の結果は `results/equation-graphs-current/` の `response/`、`plane/`、`observed-effects/result/`、`measurement/design-output/`。この作業の関連coreバッチは `regression-final.xml`（199通過）、`verified-figures.xml`（119通過）、後続の `current-figures.xml`（121通過）と `current-portability.xml`（6通過）にある。範囲が重なるため件数は合算しない。

固定比較の確認では、同じYachtの固定分割でmean・linear・dictionaryを使った比較と、固定代表のFinal監査を新規実行した。初回はstudy plan省略により履歴表示が `unknown` だったため、公式のplanを指定し、`known_exposed` を保持した監査を完了した。Selection 56行・Final 70行について、12枚の観測診断と6組のペア差の観測ID、数値、mask、CSVとSVGのSHA参照を元の保存配列と照合した。根拠は `results/fixed-equation-comparison/` 内の次の記録。

- `yacht-exposed/calculation/container_execution.json` と `exposed-final-run/container_execution.json` に探索・比較・既露出Final監査、`value-audit.json` に保存値の照合がある。監査前後で固定代表は同じで、再fitはない。
- 保存済み比較と監査から [固定比較のレポート](../results/fixed-equation-comparison/final/package/report.html) を再発行した。Chromeの1120px・428pxでペア・区画切替、TeX軸、元行への遷移、手法側の選択保持を確認し、`chrome-check.json` に記録した。並行編集で通常launcherが不一致を検知した再発行とは分け、既存coreに固定ソースを載せた確認の指紋を `final/source-identity.json` に残した。
- 公開例 `response/result/report.html` で別の観測元のExternalと二つの指定経路の応答・差・微分を確認した。名前付きpackageで行IDとともに計算した3行の予測は保存値と一致した。Nodeを外したTXT/CSV発行も確認した。
- 固定coreの式・解析境界86件、比較・監査・出力・持出し143件、NodeのオフラインHTML24項目・共通描画20項目が通過した。各バッチの実行範囲を区別し、途中でcheckoutとの相違を検出した先行実行は通過数に含めていない。
- 比較図の完全式キーを省いた当時の経路について、静的発行、条件付き距離行列、二式経路の照合を3件再確認した。`final/current-comparison.xml` に結果を保存した。パッケージの比較診断と差の18件は元のCSV SHAと一致し、受け取った式の3行の予測も保存値と一致した。

固定比較に使ったcoreの3手法と、PySR単独の候補確認から、主5手法の性能を評価することはできない。追加案の図や計算は[設計判断](analysis_product_design.md#詳細グラフと共通デザイン)に記している。

## 11月25日の統合後の確認

以下は、当時の実行payload `7afb53deedb03884e7ef31ab60acaffdc955c8df57acda8047ba9f156cd391c5`（2.2.0、130ファイル）の記録である。根拠ディレクトリは `results/cleanup/final/`。後続の表示・保存改修を含む全体試験の結果としては使わない。

| 確認 | 当時の結果と範囲 | 実行記録 |
| --- | --- | --- |
| 標準core全体 | 2,192通過、9 skip、226 deselect。先行試行の14失敗は、公開fixture移行漏れ13件と条件行のquestion ID投影1件を修正し、別実行を完走。 | `review-whole-core-execution/junit.xml` と `container_execution.json` |
| 固定版の機構 | classicのTorch関連107件、公式CICO・圧力・絶対温度3件、実E2E応答2件、SI7と複合単位の保存8件。nativeから可搬式への値・無効性、指定条件の伝播、保存後の再読込を扱う。 | `verification-progress.json` と各記録の実行先 |
| NIST | 公式2開始点で両agreement。原文を別読取した直接NumPy計算で保存予測・残差が一致した。予測の相対L2誤差は約 9.50 × 10⁻¹⁰ と 3.68 × 10⁻¹⁰、RSS相対差は約 6.11 × 10⁻¹²。 | `review-independent-nist.json` |
| 配布・隔離受取 | 5固定profileのinstalled/sourceを照合。wheelの130ファイルの内容一致と、元workspace・観測表・native資産をマウントしない受取を確認。式12、予測区間6、Yacht代表28経路で値・mask・単位・IDと実使用入力を照合した。 | `review-wheel-verification.json`、`receiving/RECEIPT.md`、`source-export-current-verification.json` |

### 当時のYachtの条件と測定値

原観測308行・6入力を船型群で分け、Train 182行、Selection 56行、既露出Final 70行、seed 42で実行した。主5手法とmean/linearはいずれもworker終了コード0で完走した。native返却1,015件のうち可搬式は504件、そのうち適格は332件。各手法の固定代表7件と21ペアを保存した。

| 手法 | 元入力ASTノード数 | Selection RMSE | Final RMSE |
| --- | ---: | ---: | ---: |
| mean | 1 | 15.943 | 14.197 |
| linear | 21 | 9.398 | 8.295 |
| PySR | 32 | 1.887 | 1.572 |
| PhySO | 24 | 1.484 | 1.571 |
| TorchSISSO | 18 | 1.911 | 1.602 |
| ParFam | 167 | 0.820 | 0.701 |
| E2E | 124 | 0.826 | 1.285 |

RMSEの単位は無次元 `1`。meanは微小ridge付き、linearはL2正規化・ridge・逐次項選択を伴う。元ASTの独立計算で全可搬式の保存値・maskと代表の監査値を照合した。代表・式・係数とSelectionの証拠はFinal採点の前後で同じだった。実行は `yacht/calculation/container_execution.json`、独立照合は `independent-yacht-selection.json` と `independent-yacht-final.json`、全精度の集計は `yacht-readout/summary.json` にある。

これは1seedで、既露出の観測を使った開発時監査である。用途閾値を設定していないため、工学用途の採用や物理機構の妥当性を判定していない。費用は共有VMで他の作業と一部重なった実測で、隔離環境での手法間速度比較には使えない。各代表ケースの評価用途は[データの記録](../data/README.md)に置く。以後の表示確認から、現在の全ベンチマーク設定の実行済み範囲は推定しない。

## 図をまたぐ式記号と元式の確認

構成観測上の4式比較、長い分数式、項の削減と固定係数を宣言した式を保存してから発行した。比較の概要と一部の式だけを描く図で記号が同じであり、予測差図の縦軸は保存された左式から右式を引く順序と一致した。長い分数式は分数の形を主行に残し、表示用 `s1` が分子であることをHTMLから確認した。項の削減例では、元式 `f1` の `A2 = 0.8 log(x)` と固定係数 `a = 1.5` が応答図および条件TXTに対応する。元の `x > 0` のguardは派生式の有効性にも反映された。

固定coreの環境に現行ソースをマウントし、関連182件を確認した。最後に削減式の保存状態とPNG/SVG/TXTを含む重点2件を再確認した。共有描画23項目、HTML動作26項目が通過した。Chromeの1280pxと430pxで、式カード、展開式、式記号、外部通信の有無を確認した。 [静的出力の照合](../results/figure-equation-identities/static-validation.json) · [オフラインHTMLの確認](../results/figure-equation-identities/offline-browser-final.json)
