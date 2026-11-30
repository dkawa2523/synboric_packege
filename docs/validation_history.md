# 過去の検証記録

各節は、記載した固定版と入力で実施した検証の記録です。同じ観測に対する複数回の探索・再採点を含みます。各節のファイルは検証を行った作業ツリーの保存先です。ソース配布には実験結果を同梱しません。現在の結果と再実行の入口は配布版の検証記録を参照してください。 [配布版の検証](validation.md) · [観測と露出履歴](../data/README.md)

## 探索・係数fit・独立参照

### 探索手法の接続境界を調べた実行

2026年11月30日。`39388e7` の固定checkout上で、教材の外部NumPy手法を80合成行（48/16/16）に適用した。無改変版は元の二次式との差3.55×10⁻¹⁵以内で予測した。手法名・seedを書き換えた候補の誤帰属、照合表の欠落、未検証候補の代表採用、原Trainの変更による候補配分の変化、あるseedの拒否が別seedへ及ぶ事例を一時コピーで再現した。E2Eでは制約再fitした5件に元のnative照合が帰属した。いずれもこの旧版で観察した受渡し上の問題である。 [採用した境界](analysis_design.md#試行と式状態の統合)

### 探索手法の受渡し改修の確認

同年11月30日の改修後、外部教材で二式の差と宣言域の穴、独立プロセスでの受取を確認した。TorchSISSOとlinearの6入力、ParFam途中回収、E2Eの親・派生係数点、PySIPSの重み付き集合を調べた。別版で同じ8,000 Train行・21記述子・40,572部分集合を処理したTorchSISSOのworker時間は48.02秒と24.18秒で、各一回の並行環境測定だった。広いcore確認の7失敗中5件は修正後に通過。当時の期待値で残る2件が失敗した。入力と数学的前提の再点検は現行の検証記録にある。 [公開拡張例](../examples/extensions/README.md) · [配布版の確認範囲](validation.md)

### 旧経路廃止後の確認

`302f3fe8` で比較と発行を実行し、`9fb33ecf` で式IDを維持したまま予測を3から100へ変えた発行を拒否した。既知外枠の乗法対照では固定代表のFinal 64行が全て有効で、独立RMSEは2.73406。PySRのhardあり・なしでは既露出Final RMSEが0.02526018と1.26626594、別103点の値域違反が0点と59点だった。 [最終版の独立再試験](../results/retirement-20261130/independent-finalized-binding.json) · [固定posterior](../results/retirement-20261130/release-posterior.log) · [固定E2E](../results/retirement-20261130/release-e2e.log) · [独立照合](../results/retirement-20261130/partial-equations/independent-verification.json) · [共通集計と独立照合](../results/retirement-20261130/constraints/collection-verification.json)

### PySRの有限応答

同じ観測・分割・seed 17のPySRで探索中hardと条件なしを比較した。両方とも100反復・5群・native 480秒で、外側のworker上限を900秒に設定した。Final 142行の予測と別103点の条件を独立に照合した。 [hard条件の独立照合](../results/finish-current/constraints-release/search/independent.log) · [対照の独立照合](../results/finish-current/constraints-release/none-recheck/independent.log)

### Refraction

固定Final 1,000行で、Selectionが固定した5代表を元CSVと屈折の参照式に照合した。実行ごとに選ばれた式と係数を読める。 [独立照合](../results/finish-current/refraction/independent.log) · [比較](../results/finish-current/refraction/outputs-final/report.html)

### 非線形OODのParFam

ParFamが200族の予定を完遂した試行では目的評価88,268回、有限な返却75件となった。時間上限で終了した別試行との比較には実際に完了した族数を使う。 [探索の実行記録](../results/finishing-review/native/verified-ood/calculation/container_execution.json) · [続行経路](../results/finishing-review/native/verified-ood/recovery-execution/container_execution.json) · [独立照合](../results/finishing-review/native/verified-ood/independent-verification.json)

### 固定分割の再実行と独立参照

同じ固定代表について、探索→Selection→監査で使った元CSV、単位、行IDと保存予測を照合した。ParFamの非線形外挿では、実行ごとに返却された族と当時の停止理由を併記した。 [4ケースの集計](../results/finish-implementation/collection/summary.json) · [元CSVとの照合](../results/finish-implementation/dimensional_sparse/readings.json) · [元CSVとの照合](../results/finish-implementation/refraction/readings.json) · [元CSVとの照合](../results/finish-implementation/nonlinear_noisy_ood/readings.json) · [元CSVとの照合](../results/finish-implementation/noaa/readings.json) · [今回の探索状態](../results/finish-implementation/nonlinear_noisy_ood/calculation/discovery_results.json) · [直前の探索状態](../results/retirement-benchmark-20261129/nonlinear_noisy_ood/calculation/discovery_results.json)

### 旧経路撤去と再実行

`86f97b12` で準備、探索、Selection、固定代表の監査を実行した。NOAAの原資料から摂氏・華氏の値を再計算し、制約あり・なしの有限点、旧成果物の拒否、PySIPSの重みと対象指定の読込を点検した。 [最終版の照合](../results/retirement-benchmark-20261129/replay/dimensional/verification.json) · [元アーカイブの摂氏・華氏照合](../results/retirement-benchmark-20261129/noaa/independent/verification.json) · [最終版の照合](../results/retirement-benchmark-20261129/noaa-replay/verification.json) · [集計表](../results/retirement-benchmark-20261129/collection/attempts.csv) · [集計照合](../results/retirement-benchmark-20261129/collection-verification.json) · [旧成果物の拒否記録](../results/retirement-benchmark-20261129/old-display-rejection/container_execution.json) · [PySIPS実行記録](../results/retirement-benchmark-20261129/posterior-final-native/tests.xml) · [独立読込ログ](../results/retirement-benchmark-20261129/refraction-retained-reader-review.log)

### 最終改修の固定実行

同じ固定入力で異なる二つの版を検証した。以下のpayloadに対応する代表と監査を参照する。

### 全工程の固定比較と監査

`4973c344` ではclassicのnative接続とE2Eの実モデルに加え、EIV・CICO、Refractionの固定Final、Yacht、NOAA、NIST、疎なParFamの追加族を照合した。指定読込の計測は全件読込と分けて保存した。 [classic実行記録](../results/foundation-final-overhaul-20261129/release/classic-native-tests/container_execution.json) · [E2E実行記録](../results/foundation-final-overhaul-20261129/release/e2e-native-tests/container_execution.json) · [EIVの結果](../results/foundation-final-overhaul-20261129/release/eiv-tests/tests.xml) · [公式CICOの照合](../results/foundation-final-overhaul-20261129/release/cico/verification.json) · [固定Finalの独立照合](../results/foundation-final-overhaul-20261129/release/refraction/verification.json) · [オフライン表示の照合](../results/foundation-final-overhaul-20261129/release/refraction/browser-verification.json) · [発行の計測](../results/foundation-final-overhaul-20261129/release/refraction/publication-measurement.json) · [選択読込](../results/foundation-final-overhaul-20261129/release/refraction/report-selected.json) · [全体読込](../results/foundation-final-overhaul-20261129/release/refraction/report-full.json) · [独立照合](../results/foundation-final-overhaul-20261129/release/dimensional-sparse-family/verification.json) · [NISTの独立照合](../results/foundation-final-overhaul-20261129/release/scientific/nist/independent-verification.json) · [独立照合と116図](../results/foundation-final-overhaul-20261129/release/langmuir/verification.json) · [元アーカイブ・単位差の独立対照](../results/foundation-final-overhaul-20261129/release/noaa/independent/verification.json) · [拡張の結果](../results/foundation-final-overhaul-20261129/release/extensions/verification.json)

### 11月25日の統合後の確認

2026年11月25日。payload `7afb53de` のcore回帰は2,192件通過・9件skip・226件選択外だった。公式モデルと固定profile、wheelの130ファイル、送り元を外した隔離受取は当時の各実行を参照する。 [検証一式](../results/cleanup/final/)

### 当時のYachtの条件と測定値

原観測308行・6入力・22船型群をTrain 182、Selection 56、既露出Final 70に分け、seed 42で主5手法とmean・linearを実行した。native返却1,015件、可搬式504件、適格332件、固定代表7件となった。用途閾値は未指定。当時の表の元AST節点数と誤差は独立採点で照合した。 [Selectionの照合](../results/cleanup/final/independent-yacht-selection.json) · [Finalの照合](../results/cleanup/final/independent-yacht-final.json)

| 手法 | 元入力ASTノード数 | Selection RMSE | Final RMSE |
| --- | ---: | ---: | ---: |
| mean | 1 | 15.943 | 14.197 |
| linear | 21 | 9.398 | 8.295 |
| PySR | 32 | 1.887 | 1.572 |
| PhySO | 24 | 1.484 | 1.571 |
| TorchSISSO | 18 | 1.911 | 1.602 |
| ParFam | 167 | 0.820 | 0.701 |
| E2E | 124 | 0.826 | 1.285 |

## 観測・座標・単位・係数推定

### 仕上げの確認

固定式へ適用した条件と、探索・追加fit・発行を区別して検査した。以下の各実行は異なるpayloadと問いを持つ。

### 固定式へ渡す条件と、係数を採用する根拠

有限応答の符号を有理計算と照合し、TorchSISSOの共有slotでは保存後にも同じ値7.762500005862502を得た。独立した8観測での係数推定と元の閉形式を照合し、傾き2.01033748、95%区間 `[1.98975374, 2.03092122]` を得た。別の観測模型に合わない対照は保留した。 [固定サーフェス](../results/finishing-review/coords/final-fixed-surface.log) · [共有slotの独立した再実行](../results/finish-current/overlay-hard-point/repaired-point.json) · [新入力の独立照合](../results/finish-current/release-units-replay.log) · [現行版の独立照合](../results/finishing-review/statistics/final-2fb9-independent-example/verification.json) · [保留と採用の対照](../results/finishing-review/statistics/final-core-controls/verification.json) · [公式検証](../results/finishing-review/statistics/final-6716-cico/verification.json)

### 座標・推定根拠・探索・指定読解の再検証

`89c7498e` で作業座標、独立観測の係数推定、反復測定に基づくEIV、条件付き区間と受取側の再計算を確認した。別の固定比較では、共有slot、元CSVと単位、指定したZIP項目の読込、ParFamの時間停止と固定仕事量を個別に照合した。 [作業座標の対照](../results/finish-guards/review-inference.py) · [実際に校正したPredictionの受渡し](../results/finish-guards/review-calibration-lineage.py) · [科学的照合](../results/finish-technical-implementation/verified/statistics-independent-overlay/scientific-oracle.json) · [固定版の公開実行結果](../results/finish-technical-implementation/verified/statistics-bootstrap/outcome.json) · [合否と独立参照](../results/finish-technical-implementation/verified/statistics-cico-overlay/work/verification.json) · [固定版の公開入口と独立参照](../results/finish-technical-implementation/verified/fixed-coordinate-evidence.json) · [遅延Finalの受渡し](../results/finish-technical-implementation/verified/release-audit/deferred-linear/receiver/result/report.html) · [最終版の指定読解](../results/finish-technical-implementation/verified/release-refraction-scope.json) · [共有slotの再実行](../results/finish-technical-implementation/verified/release-guard-retry.xml) · [二つの読取と媒体照合](../results/finish-technical-implementation/verified/scope-large/results.json) · [独立計算と単位別実行の照合](../results/finish-technical-implementation/verified/cases/noaa/independent/verification.json) · [四事例の集計](../results/finish-technical-implementation/verified/benchmark-collection/summary.json) · [200件の照合と独立採点](../results/finish-technical-implementation/verified/ood-prefix-replay/fixed-prefix-receipt.json) · [時間で止まった試行](../results/finish-technical-implementation/verified/ood-prefix/timed-prefix-receipt.json)

### 観測・推定・受渡しの固定検証

CSVの十進境界、丸め前の座標、数量幅による判断、参照fitと新規計算の対応を測った。初回と修正後の固定版を以下で区別する。

### 独立点検後の固定版

`6c04c3aa` で摂氏の同じ3点を評価し、閉境界を含む有効性が `[false, false, true]` から `[false, true, true]` へ変わった。当時の外部監査、数量差の受渡し、Deming回帰、Dimensional SparseとNOAAも独立に照合した。 [4件の結果](../results/finish-implementation/final-focus.xml) · [応答の改修前](../results/finish-implementation/path-probe.log) · [応答の最終版](../results/finish-implementation/final-path.log) · [公式CICO](../results/finish-implementation/final-cico/verification.json) · [PySIPS](../results/finish-implementation/final-posterior.xml) · [Demingの独立計算と公開判断](../results/finish-implementation/final-deming.log) · [寸法付きの独立照合](../results/finish-implementation/final/dimensional_sparse/verification.json) · [NOAAの独立照合](../results/finish-implementation/final/noaa/independent/verification.json)

### 初回統合版の確認

`38035cca` では、既知誤差を使う真の傾き0のDeming対照で局所端点と宣言範囲内の信頼集合が異なる例を保存した。測定誤差・区間、CICO、固定版での反復と域外の実測を区別した。 [公式CICO](../results/finish-implementation/cico/verification.json) · [固定版の公開実行と反復](../results/finish-implementation/deming-counterexample.log) · [改修前の反例](../results/finish-publication/equal-recorded-time/controlled-collision-receipt.json) · [改修後の対照](../results/finish-publication/handoff-answer-csv.log) · [域外の実測例](../results/finish-publication/raw-fit-invalid-input.log) · [計測結果と当時のpayload](../results/finish-publication/writer-performance.json)

### 厳密な単位表現に統合した固定版

`0531d1c0` で度、分角、華氏、閉境界を検査した。同じ浮動小数値に丸まる異なる厳密尺度を区別し、元の観測アーカイブからの再計算と値の一致を確認した。 [coreの結果](../results/foundation-final-overhaul-20261129/exact-release/core-unit-tests/tests.xml) · [公開実行の照合](../results/foundation-final-overhaul-20261129/exact-release/public-units/verification.json) · [最新の元アーカイブ照合](../results/foundation-final-overhaul-20261129/exact-release/noaa/independent/verification.json) · [最新の独立照合](../results/foundation-final-overhaul-20261129/exact-release/dimensional/verification.json) · [公式CICOの照合](../results/foundation-final-overhaul-20261129/exact-release/cico/verification.json) · [元アーカイブとの照合](../results/foundation-final-overhaul-20261129/release/yacht/verification.json)

### 直前の固定候補と機構の独立対照

`79518c3d` で温度、極端に異なる尺度のEIV共分散、式 `x-0.1` の十進境界を独立計算に照合した。 [式CLI](../results/foundation-final-overhaul-20261129/science/formula-cli-lexeme-fixed.json) · [EIVの共分散](../results/foundation-final-overhaul-20261129/science/covariance.json) · [境界fixtureの再実行](../results/foundation-final-overhaul-20261129/final/target-trace-recheck/container_execution.json)

### 共通の単位定義・数学解析・受渡し

`d03d0dd2` で絶対温度・長さの値と差を点検した。独立Decimal πで同じ境界となる13 arcmin・780 arcsecと次の表現可能値を比較し、外部観測の再使用と受取側の再実行を調べた。符号付き共分散、NOAA、CICOは個別記録を持つ。 [温度の根拠](../results/foundation-unit-semantics-20261129/verified-final/mathematics/temperature.json) · [長さと閉境界](../results/foundation-unit-semantics-20261129/verified-final/mathematics/length.json) · [角度・観測履歴・受領後の再実行](../results/foundation-unit-semantics-20261129/verified-final/angle-audit.json) · [独立点検の再確認](../results/foundation-unit-semantics-20261129/verified-final/final-delta.json) · [符号付き共分散](../results/foundation-unit-semantics-20261129/verified-final/eiv-sign.json) · [外部監査と独立計算](../results/foundation-unit-semantics-20261129/verified-final/noaa/audit-verification/verification.json) · [CICOの実行](../results/foundation-unit-semantics-20261129/verified-final/cico/verification.json) · [温度区間の独立照合](../results/foundation-unit-semantics-20261129/verified-final/thermal-cico/verification.json)

### 単位定義・可行域・疎な探索族の再検証

`d83120e3` でリットル、長さ、エネルギー、温度の単位と行順を変えて監査し、該当行・採点・判断・物理観測指紋を照合した。疎なParFamの対照と異なる単位のCICO三問も実行した。 [固定版の予測・数量・通常CSV](../results/foundation-frozen-20261128/public-quantity/verification.json) · [4種類の監査対照](../results/foundation-unit-definitions-recheck-20261128/verification.json) · [固定版のEIV対照](../results/foundation-frozen-20261128/eiv-public-verification/verification.json) · [独立な採点](../results/foundation-release-20261128/dimensional-verification.json) · [ParFamの対照](../results/foundation-release-20261128/parfam-effect.json) · [単位を変えた公開監査](../results/foundation-release-20261128/noaa-units/verification.json) · [異なる単位の3問の独立照合](../results/foundation-frozen-20261128/thermal-cico-final/verification.json)

### 単位・係数可行域・同定可能な組合せの改修

`9cdce589` でEIVのhard条件が空集合となる例と可行な例を分け、元の係数条件からの下限に照合した。数量の定義域、異なる因子順、対応付き数量差、摂氏・華氏の同じ観測も検証した。 [公開例](../results/foundation-coordinates-20261128/examples-execution/container_execution.json) · [CICO](../results/foundation-coordinates-20261128/cico/verification.json) · [修正前に採用した対照](../results/foundation-final-review-latest-20261128/science/eiv-hard-domain.json) · [現行EIV重点確認](../results/foundation-coordinates-20261128/eiv-domain-final/container_execution.json) · [比較域の境界](../results/foundation-units-recheck-20261128/region-units.json) · [因子順の対照](../results/foundation-after-final-review-20261128-affine/review-replay.json) · [数量差の公開例](../results/foundation-after-final-review-20261128-affine/verification.json) · [摂氏・華氏の独立照合](../results/foundation-coordinates-20261128/noaa-units/verification.json) · [元観測・生成式からの独立照合](../results/foundation-coordinates-20261128/dimensional-verification.json)

### 89点レビュー時の未解消対照

旧検証で、同じ体積1 dm³と1 Lが閉境界の内外に分かれた。EIVでは係数個別の箱と連成可行集合の違いで、同じ量への回答が変わった。これらは当時の反例で、後続版の単位・可行域の対照と区別して読む。 [凍結式と外部監査の再現](../results/foundation-coordinates-20261128/liter-audit-review.json) · [次の表現可能値の対照](../results/foundation-coordinates-20261128/liter-boundary-review.json)

### 定義域・監査目的・指定読込の境界改修

EIVの90%端点 `[1.72630935, 2.66433627]` を独立残差から照合した。対数や除算の穴、代数変形で変わる定義域、数量差の有限精度、対再標本化、同じ観測を使う監査目的の違いを個別に調べた。 [定義域と独立端点](../results/foundation-meaning-20261128/quantity/eiv-domain-verification.json) · [有限精度の対照](../results/foundation-meaning-20261128/quantity/eiv-affine-float-verification.json) · [対再標本化の独立照合](../results/foundation-meaning-20261128/quantity/paired-current-verification.json) · [目的別監査](../results/foundation-audit-purpose-20261128/public-verified/verification.json) · [最終版の発行と欠落対照](../results/foundation-meaning-20261128/verified-use/refraction-closure.json) · [公式CICOの結果](../results/foundation-meaning-20261128/final-cico/verification.json) · [混在質問のCSV](../results/foundation-meaning-20261128/final-cico/linear-basis/mixed-questions-output/tables/) · [監査目的別の最終対照](../results/foundation-meaning-20261128/verified-use/audit-purposes/verification.json)

### 観測、数量、監査の統合改修

後受領Finalと外部表の公開監査で、固定した直線と飽和式について独立に求めたRMSEは0.0058022984 mと0.0591607978 mだった。絶対基準と相対改善の判定、既露出の再監査、別年取得の段階を追跡した。 [独立な移設確認](../results/foundation-90-20261128/identity-audit/independent/verification.json) · [独立計算と用途条件](../results/foundation-90-20261128/eiv-inference-verification.json) · [既露出の再監査](../results/foundation-90-20261128/benchmarks/noaa-current/score/summary.json) · [取得前の比較と基準](../results/foundation-90-20261128/benchmarks/prospective-noaa/frozen-selection.json) · [別年の独立計算](../results/foundation-90-20261128/benchmarks/prospective-noaa/independent-verification.json) · [Yachtの独立照合](../results/foundation-90-20261128/benchmarks/yacht-current/independent-verification.json) · [非線形の独立照合](../results/foundation-90-20261128/benchmarks/nonlinear-current/independent-verification.json) · [独立照合](../results/foundation-90-20261128/benchmarks/dimensional-current/independent-verification.json) · [Langmuirの独立照合](../results/foundation-90-20261128/benchmarks/langmuir-current/independent-verification.json) · [6監査の集計](../results/foundation-90-20261128/benchmarks/collected/summary.json) · [絶対基準と凍結式](../results/foundation-90-20261128/identity-audit/absolute-guard-benchmark/verification.json) · [NOAAの3表照合](../results/foundation-90-20261128/final-noaa-reissued-verification.json) · [固定CICOの実行と独立照合](../results/foundation-90-20261128/final-cico/verification.json)

### 独立レビュー後の改良の確認

固定ソースで、後受領Finalの開封時点、対になる固定式、共同fit、区間推定、元観測による独立照合を検査した。途中の失敗と再試験は各実行記録で区別する。 [独立計算](../results/foundation-use-20261128/baseline-current/verification.json) · [保存した数値](../results/foundation-use-20261128/nist/calculation/results.json) · [共有配列の照合](../results/foundation-use-20261128/stability-sharing-evidence.json) · [共同fit](../results/foundation-use-20261128/final/group/result/report.html) · [対応付き数量差](../results/foundation-use-20261128/final/paired/result/report.html) · [真式との比較](../results/foundation-use-20261128/final/official/refraction/score/reference_metrics.csv) · [独立照合](../results/foundation-use-20261128/final/official/refraction/independent-verification.json) · [独立照合](../results/foundation-use-20261128/final/official/nonlinear_noisy_ood/independent-verification.json) · [独立照合](../results/foundation-use-20261128/final/official/dimensional-complete/independent-verification.json) · [共通集計](../results/foundation-use-20261128/final/official/combined/summary.json) · [保存した計算](../results/foundation-use-20261128/final/interval/calculation/summary.json) · [classic実行](../results/foundation-use-20261128/final/final-classic-execution/container_execution.json) · [E2E実行](../results/foundation-use-20261128/final/final-e2e-execution/container_execution.json)

### 横断改修の確認

同名数量の物理点が異なる場合は差を保留し、単位を変えて同じ点を指定した場合は換算差と元回答を保存した。異構造の係数対応、共同fit、受取側、外部監査の数値は別々に照合した。 [独立計算](../results/horizontal-rework/interval-latest/independent-verification.json) · [独立計算](../results/horizontal-rework/group-latest/independent-verification.json) · [wheel受取](../results/horizontal-rework/isolated-wheel-final/verification.json) · [独立計算](../results/horizontal-rework/paired-final/independent-verification.json) · [元資料による独立計算](../results/horizontal-rework/nist-final/independent-verification.json) · [独立計算と発行照合](../results/horizontal-rework/noaa-final/independent-verification.json) · [計測値](../results/horizontal-rework/efficiency/summary.json) · [実行条件と各回答](../results/horizontal-rework/cico-verified/acceptance/verification.json)

### 最終レビューの反例と公開経路の再検証

2026年11月28日。共同fitでは元の固定条件から共有傾き2を、12 Train行から群係数2.25、7.5、12 mを独立に求めた。条件付きfit、区間に基づく判断、別seed、二式の数量と受取後の照合も行った。 [数値と出力の照合](../results/final-review-rework/verified/group/independent-verification.json) · [条件付きfitの試験](../results/final-review-rework/fit/public-refits.log) · [別seedの独立照合](../results/final-review-rework/verified/interval-new/independent-verification.json) · [受理と競合の検証](../results/final-review-rework/interval/independent_checks.json) · [独立照合](../results/final-review-rework/verified/noaa-current/independent-verification.json) · [測定結果](../results/final-review-rework/verified/noaa/study-read.json) · [二式の数量差](../results/final-review-rework/verified/paired/result/report.html) · [受取側の照合](../results/final-review-rework/verified/wheel-receive-verification.json)

### 条件と用途判断の保存経路の再検証

`889592d4` と `2b8eb181` の検証。NOAAの364 Train・365 Selectionで固定した代表を別年で評価し、元のguardを含む式、受領側の観測行、数量区間と基準fitの対応を照合した。 [探索記録](../results/condition-repair-20261127/final-confirmation/noaa/calculation/container_execution.json) · [独立照合](../results/condition-repair-20261127/final-confirmation/noaa-independent.json) · [受取後の照合](../results/condition-repair-20261127/final-confirmation/noaa-receiving/verification.json) · [元のguardを保持した計算](../results/condition-repair-20261127/formula/new-input-original/predictions.csv) · [観測行と区間](../results/condition-repair-20261127/interval-example/tables/interval_audit_points.csv) · [数量区間と基準fitの受渡し](../results/condition-repair-20261127/measurement-example/profile-result/report.html) · [集計と再実行範囲](../results/condition-repair-20261127/final-confirmation/verification.json) · [順序依存の修正後](../results/condition-repair-20261127/final-confirmation/audit-formula-verified/tests.xml)

## 発行・受渡し・配布・閲覧

### 現行入口と重複撤去の確認

payload `bd0e0e64` で新規準備とその再利用を行い、同じ計画・要求・設定で実行した。Dimensional SparseとRefractionはTorchSISSO・線形基準を同じ既露出Finalで照合した。旧layout 15を発行索引が拒否することも確認した。 [準備の新規実行](../results/current-workflow-audit/input-demo/container_execution.json) · [準備の再利用](../results/current-workflow-audit/input-demo-reuse/outputs/report.html) · [当時の配布索引](../results/current-workflow-audit/lean-manifest.json) · [比較集計](../results/current-workflow-audit/collection/summary.json) · [認証値と図の照合](../results/current-workflow-audit/nist-independent.json)

### 読込範囲と保存後の再利用

24式・896行のStudyで最後の式だけを指定し、独立期待値23と一致した。Refractionの144式でも必要なZIP項目4個で指定量1を再計算した。この計測には全候補発行の費用は含まれない。 [独立読込](../results/finishing-review/coords/final-6716-study-storage-probe.log) · [Refractionの指定計算](../results/finish-current/refraction/study-scope.log) · [断面と式の比較](../results/finish-current/evaluation-figures/output/report.html) · [数量差の実行記録](../results/finish-current/paired-quantity-execution/container_execution.json)

### 発行・区間・独立監査の確認

保存されたRefractionの比較を当時の形式15へ再発行し、表と図を独立照合した。旧形式の拒否、Nodeを使わない数値出力、EIVの区間と送付元なしの再計算をそれぞれ確認した。 [独立照合](../results/foundation-publication-20261128/refraction-current-independent.json) · [対話表示](../results/foundation-publication-20261128/refraction-current-interactive.json) · [旧形式の確認](../results/foundation-publication-20261128/retired-layout-check.json) · [CSV/TXTの出力索引](../results/foundation-publication-20261128/text-current/metadata/output_index.json) · [測定誤差の公開例](../results/foundation-publication-20261128/measurement-current/profile-output/report.html) · [独立計算](../results/foundation-next-20261128/audit-reuse-verified/verification.json) · [現行の送付元なしの照合](../results/foundation-publication-20261128/isolated-recipient/verification.json)

### 旧互換撤去後の現行実行

2026年11月28日。Yacht原ZIPから308行・22群・分割を再構成し、元表とバイト照合した。NOAAの外部表、公開入力、wheel単独実行、小入力のnative結果はそれぞれ当時の版の根拠である。 [固定入力](../results/cleanup-current-20261128/benchmarks/yacht/raw-input/yacht/metadata.json) · [独立照合](../results/cleanup-current-20261128/benchmarks/yacht/independent-verification.json) · [独立照合](../results/cleanup-current-20261128/benchmarks/noaa-launch/independent-verification.json) · [NISTの独立照合](../results/cleanup-current-20261128/benchmarks/nist/independent-verification.json) · [3例の照合](../results/cleanup-retirement-20261128-portable/independent-sdk-verification.json) · [wheelからの実行](../results/cleanup-retirement-20261128-portable/evaluator-registry-installed/installed-verification.json) · [小入力の独立照合](../results/retirement-current/transport-core/transport-verification.json) · [配布照合](../results/cleanup-current-20261128/source-and-wheel.json)

### 再設計の公開経路の確認

2026年11月28日。seed 42のlinearをridge 0と1で別実行し、一つのStudyへ持ち込んだ。実行別の代表と固定ペア、数量差、共同fit、受取側の監査、追加解析の有無による読込範囲を追跡した。 [値と保存fit](../results/analysis-redesign-20261128/fit-risk-verified/fit-reading.json) · [独立計算](../results/analysis-redesign-20261128/interval-final/independent-interval-verification.json) · [受取側の監査](../results/analysis-redesign-20261128/interval-final-receive/verification.json) · [受取側の照合](../results/analysis-redesign-20261128/answers/public-final-receipt/receive/receiver-verification.json) · [数量差と二式の持出し](../results/root-rework-20261128/eiv-example/paired-quantity-verified/result/report.html) · [共同fitと持出しのHTML](../results/root-rework-20261128/eiv-example/group-fit-current/result/report.html) · [大容量の照合](../results/analysis-redesign-20261128/large-evidence-verification.json) · [独立計算](../results/analysis-redesign-20261128/noaa-final/independent-current.json) · [native探索と保存値](../results/analysis-redesign-20261128/pysr-group-fit/evidence.json) · [全体回帰の対象](../results/analysis-redesign-20261128/final-core/source.json) · [終了値](../results/analysis-redesign-20261128/final-core/exits.json)

### 汎用比較と実行範囲の確認

`d00bb5fa` でNOAA、後受領Final、測定誤差、測定設計を確認した。追加解析を要求した対象と標準比較を区別し、元行に対応した外部予測と独立計算を照合した。 [照合結果](../results/general-analysis-20261127/noaa-verification.json) · [選択実行の照合](../results/general-analysis-20261127/receive/verification.json) · [元行と独立計算の照合](../results/general-analysis-20261127/deferred-verification.json) · [集計](../results/general-analysis-20261127/collect/summary.json) · [測定設計の出力](../results/general-analysis-20261127/measurement/design-output/report.html) · [照合結果](../results/general-analysis-20261127/measurement-verification.json) · [集計と失敗項目の再確認範囲](../results/general-analysis-20261127/verification.json)

### 旧経路撤去後の再実行

2026年11月27日。Yacht、NIST、式だけの解析と受取側、配布wheel、Selection・Finalの表示を確認した。全体回帰と修正後に再試験した範囲は記録を分けた。 [独立照合](../results/cleanup-verified-runtime-20261127/nist-independent.json) · [独立照合](../results/cleanup-verified-runtime-20261127/yacht-final-independent.json) · [元式の新入力結果](../results/cleanup-current-benchmarks-20261127/formula/new-input-original/predictions.csv) · [修正前の全体回帰](../results/cleanup-verified-runtime-20261127/core-suite/tests.xml) · [修正後の関連試験](../results/cleanup-verified-runtime-20261127/extension-fixed-core/tests.xml) · [wheelの実行値](../results/cleanup-verified-runtime-20261127/final-wheel-execution.json) · [全7手法の実行](../results/cleanup-current-20261127/yacht-native/calculation/container_execution.json) · [独立照合](../results/cleanup-current-20261127/yacht-native-replay-root/yacht-native-qa/verification.json) · [原本と複製の照合](../results/cleanup-current-20261127/yacht-native-replay-root/copy-preservation.json) · [図の照合](../results/cleanup-verified-runtime-20261127/noaa-external-figure-check.json)

### 文書改訂で確認した操作

2026年11月26日。リポジトリの利用手順から通常ランチャー、式だけの解析、既存証拠の発行、source exportと配布検査を実行した。当時の作業場所と終了状態は `results/documentation-check-20261126-*` の各実行記録で区別できる。ソース変更を検知して終了した回と、固定ソースで完了した回がある。

### 図と固定式比較

手法内候補と固定済みの式ペア、追加解析に由来する図を分けて、描画行・式記号・元の保存表を照合した。

### 横断候補、追加解析、大容量出力

比較域を変えると二式の応答差が変わる例を独立計算した。横断図では有限9点を適格Pareto 4、支配された適格4、不適格1に区別した。大容量Yacht発行で全件再読込とオフライン閲覧も検査した。 [A〜Dの距離行列](../results/attached-equations-a-d/output/figures/requests/analysis_001_distance_5c44286b7fef_panels.png) · [横断図](../results/cross-method-pareto-preview/output-reviewed/figures/comparison/candidates/cross_method_1_tradeoff.png) · [全件再読込](../results/graph-capacity-proof/roundtrip.json) · [ブラウザー検証](../results/graph-capacity-proof/chrome-offline.json) · [Final照合記録](../results/graph-capacity-proof/current-cli/final-invariance.json) · [実行と保存の照合](../results/yacht-figure-native/check/verification.json) · [オフライン検証](../results/yacht-figure-native/check/chrome-offline.json)

### 固定比較の数式の対応

2026年11月26日。Yachtの共通Selection 56行で短い式の凡例と長い式の参照欄を検査した。7手法の先行発行はHTMLの100 MB上限に達した。比較図だけの再発行、通常の3手法発行、ブラウザー読解は別記録である。 [図と元データの索引](../results/spec-graphs-yacht/tex-comparison/metadata/figure_index.json) · [比較と組版の試験結果](../results/spec-graphs-yacht/tex-label-final.xml) · [7手法の図と元データ](../results/spec-graphs-yacht/full-equation-comparison/metadata/figure_index.json) · [3手法の通常HTML](../results/spec-graphs-yacht/method-layout-html/report.html) · [ブラウザ確認](../results/spec-graphs-yacht/method-layout-html-run/browser-layout.json)

### 先行実行の記録

凍結Yacht/PySRの候補、指定した四式の共通掃引、局所指数、尤度プロファイル、Sobol感度を、それぞれの元条件と行に対応させて確認した。異なる資料・入力から作った図を同一実験の結果として集計しない。 [候補レポート](../results/evaluation-figures-reviewed/yacht-selection/report.html) · [共通掃引のレポート](../results/evaluation-figures-reviewed/comparison/report.html) · [局所指数](../results/evaluation-figures-reviewed/formula/saturation-final/report.html) · [固定式比較](../results/evaluation-figures-reviewed/comparison/report.html) · [尤度プロファイル](../results/evaluation-figures-reviewed/profile-julia/final/report.html) · [感度図](../results/evaluation-figures-reviewed/formula/sensitivity-output/report.html) · [Sobol感度](../results/evaluation-figures-reviewed/sobol/report.html)

### 図をまたぐ式記号と元式の確認

構成観測上の4式、長い分数、項削減と固定係数を持つ例について、比較概要・部分図・CSV・静的画像・HTMLを照合した。予測差の符号は左式から右式を引く向きと一致した。 [静的出力の照合](../results/figure-equation-identities/static-validation.json) · [オフラインHTMLの確認](../results/figure-equation-identities/offline-browser-final.json)

## 試行発行と凍結式の固定配布版

この記録は2026年11月30日の共通実装 `c8e45b1e696c46bb059c3f889a463542c2ad7a75f48a945851ffcc8db2c73599` を対象とする。固定core、classic、配布wheelで実装の指紋を照合した。追試では同じ固定入力と手法設定を使い、出力先を新しくする。下記の `results/` と `build/` は実行を保存した作業ツリーの相対パスで、ソース配布には同梱しない。 [設定と追試手順](../benchmarks/README.md#配布版と同じ二手法で照合する) · [観測の由来と露出](../data/README.md) · [以前の固定版の記録](validation_history.md)

## 固定代表を観測と独立参照で照合した結果

各ケースでTorchSISSOと線形基準を同じTrainで探索・fitし、Selectionで1手法1代表を固定した。Finalには既露出の観測を使用した。採点時の代表・係数は固定している。試行は各手法1 seedで、いずれの計画にも用途閾値は指定されていない。 [実行設定と露出を含む集計](../results/discovery-publication-audit/release/collection/summary.json) · [手法別の試行と費用](../results/discovery-publication-audit/release/collection/attempts.csv)

| ケース・固定条件 | Finalの観測に対するRMSE | 独立参照と保存物の照合 |
| --- | --- | --- |
| Dimensional Sparse、全6入力、Train 120／Selection 40／Final 140、seed 17 | TorchSISSO **0.0207005 m**、線形基準 **0.679830 m** | 元入力と各代表の保存式・係数から140行の予測を別計算し、両方の保存ベクトルに一致した。生成式に対するRMSEは順に **0.00438989 m、0.681752 m**。内挿80行・外挿60行の内訳と、Selection・Finalの予測差図180点を照合した。 [観測の報告](../results/discovery-publication-audit/release/dimensional-score/output/report.html) · [独立計算](../results/discovery-publication-audit/release/dimensional-independent.json) |
| Refraction、全2入力、Train 8,000／Selection 1,000／Final 1,000、seed 42 | TorchSISSO **2.85251**、線形基準 **19.96137**（無次元） | 同じ1,000行の元観測と `sin(theta1)/sin(theta2)` を別計算した。独立式に対するRMSEも左記の表示精度で一致。両代表の予測とその差、38図の元表との対応、発行物300ファイルの指紋を確認した。 [観測の報告](../results/discovery-publication-audit/release/refraction-score/output/report.html) · [独立計算](../results/discovery-publication-audit/release/refraction-independent.json) |

計測された差はこの入力、分割、予算で得た固定代表についての結果である。他の4主手法、他のseed、未露出データでの誤差と用途適合性はこれらの実行からは分からない。

### 供給式の係数推定

NIST Chwirut2では指定式と二つの開始点を使い、公式の全54観測に係数を当てはめた。公表RSS `513.04802941` に対する相対差は両開始点とも約 `6.11e-12`。認証係数による予測との相対L2誤差は `9.50e-10` と `3.68e-10` で、両指標とも事前許容値 `1e-6` 内だった。元資料からの独立計算で、各開始点の観測対予測・残差の全216点を照合した。Finalを設けない全点fitなので、上の4試行の集計とは独立する。今回の手順確認でも新しい出力先へ通常ランチャーで実行し、配布版のHTMLとJSONがバイト単位で一致した。 [入力・手順](../benchmarks/nist.md) · [係数と図](../results/discovery-publication-audit/release/nist/report.html) · [認証値からの再計算](../results/discovery-publication-audit/nist-independent.json) · [手順の実行記録](../results/documentation-check-20261130-nist/command/container_execution.json)

## 試行の共通読取と凍結式の実行確認

| 確認した境界 | 配布版で実行したことと結果 |
| --- | --- |
| 入力と試行 | 通常の `--config` で準備し、別の実行先で `--prepared --compare` を使用した。準備指紋、要求、実効設定が一致し、比較のHTMLを発行した。 [新規準備](../results/discovery-publication-audit/release/input-demo/container_execution.json) · [再利用](../results/discovery-publication-audit/release/input-demo-reuse/container_execution.json) |
| 探索結果の発行と回収 | 空の部分発行、比較対象外も含む全候補の保存、移設した試行、中断時の原記録を照合した。候補ファイルの欠落・変更と、失敗終了を宣言した試行の実行候補は拒否した。移設後のStudyで凍結式と数学的記録を読めた。 [発行・回収の対照](../tests/test_review_boundaries.py) · [Studyの保存・読込の対照](../tests/test_hypothesis_storage.py) |
| 外部手法と持込み式 | 外部NumPy手法の探索式と持込み一次式を比較した。受取側の新規プロセスで二点の予測差 `2.8` と `2.0` を再現し、宣言域の穴に置いた行には無効理由が残った。直接作るPrediction、陰関係、式集合の点予測でも受理を確認した。点予測を拒否された陰関係では元の残差を計算できた。 [利用例と前提](../examples/extensions/README.md) · [受取側の照合](../results/discovery-publication-audit/release/extension/verification.json) · [陰関係の対照](../tests/test_result_handoff.py) |
| 固定依存での回帰 | coreの関連233件が通過し、native 9件は選択外。classicではnative 16件が通過し、E2E依存を要する2件をskipした。固定E2Eと公式model1を使った別実行で、その2件についてBFGS完了後の候補を停止・壁時間の両条件から回収した。PySIPSは固定profileで原成果物と重み付き集合を照合した。GPUを要する任意手法の実探索は検証範囲外。 [coreの回帰](../results/discovery-publication-audit/release/core-regression.xml) · [classicの実行](../results/discovery-publication-audit/release/classic-native.xml) · [E2Eの中断回収](../results/discovery-publication-audit/release/e2e-native.xml) |
| 配布だけからの再利用 | lean配布の554ファイルを照合した。ネットワーク無効の環境に配布だけをマウントし、指紋を指定したwheelを導入した。`pip check` と同梱例の通常発行が完了し、217ファイルを照合した。 [配布索引](../build/discovery-publication-package/lean-release/MANIFEST.json) · [導入後の発行照合](../results/discovery-publication-audit/release/lean-evidence.json) |

## 文書に掲載した入口の確認

固定coreで、最小例、自分のCSVに合わせる入力検査、設定からの探索・比較、持込み対案を追加するSDK例、発行後の再利用、独立した外部packageのインストールと実行を確認した。最小例では8候補から3代表が固定され、同じSelection 20行で3組を比較した。入力検査用の12行例では、返された線形候補2件とも単位が未確定で代表は0件だった。開発者仕様書に掲載した移設・外部手法の既存試験2件も通過した。 [利用手順の実行記録](../results/documentation-check-20261130-user/verification.json) · [開発者向け確認手順](developer_spec.md#6-検証運用)

配布手順の変更後に、現行文書からソースをexportし、固定wheelを使ってネットワーク無効の環境でlean配布を組み立てた。生成したREADMEと参照先、同梱する文書・図、配布索引を照合した。 [配布生成の確認](../results/documentation-check-20261130-release/verification.json)

## 以前の固定配布版で再現した数値上の制限

配布版の固定coreで次の既存対照を個別に実行し、2件の失敗を再現した。上の233件は別に選定した回帰の件数である。 [2件の実行結果と入力](../results/documentation-check-20261130-nist/boundaries.xml)

- 当時は角度換算で同一点が外れたと記載した。記録された失敗行を再確認すると、比較した秒角は上端1020を十進で超えていた。等価な二表記の比較はその手前で通過した。
- 当時の係数fit試験は `(x+a)-x` のFloat64での値0を期待した。実数演算の応答も満たす必要があり、当時指定した係数区間に0は含まれない。両試験の再確認は[現行の検証記録](validation.md)にある。

以前の固定版では、これらの数値境界、別ケースの手法間比較、統計推定・単位の対照、発行範囲の計測も行った。過去の結果には対象の版、入力、測定の範囲を添えた。 [過去の検証記録](validation_history.md)

