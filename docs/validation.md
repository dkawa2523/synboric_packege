# 実行と検証の記録

## 旧経路廃止後の確認

payload `302f3fe8…` で、公開例、CLIのStudy→比較→発行→指定読込→全件照合を実行した。CLIは発行物163件を検証した。旧関数名を監視したテストは、外部観測の元ファイルを外し、現在の共通予測を禁止した状態で保存結果を発行する確認へ移した。最終payload `9fb33ecf779bd2db3194211a6bdc4e2f8a8ec70e9f7617ce66a9b53311fa1b10` では、同じ候補IDで予測を3から100に変え、要約の指紋も換えた別式の発行を拒否した。正常な凍結式ではFinal 3行のRMSE 0を発行した。 [公開例](../results/retirement-20261130/basic/outputs/report.html) · [全件照合](../results/retirement-20261130/cli-verify.log) · [最終版の独立再試験](../results/retirement-20261130/independent-finalized-binding.json)

最終coreで、採用と確定、発行、Final・外部監査、区間の再発行、来歴、ensembleの関連59件が通過した。Study一覧の確認は廃止された内部配列型への依存を外し、公開操作が保存数値のメンバーを読まないことを検査した。全体の収集は2,583件で、実行は関連範囲に絞った。 [最終版の関連テスト](../results/retirement-20261130/release-report-recheck.log) · [全体の収集](../results/retirement-20261130/release-collection.log)

確定式、来歴、探索の実行ID、nativeからの式受取を確認した。固定posteriorでは通常ランチャーから `/opt/symbolic` のパッケージを実際に使い、PySIPSの重み付き粒子予測を確認した。最終版のE2Eでは実checkpointを使う対照2件が通過した。GPU・Flash・RASRは固定ローカルイメージがなく、起動設定の確認まで。実行確認には対象profileの固定依存・必要な学習資産と対応する実行環境を使用する。 [native証拠の再確認](../results/retirement-20261130/pruned-native-formal.log) · [固定posterior](../results/retirement-20261130/release-posterior.log) · [固定E2E](../results/retirement-20261130/release-e2e.log)

NIST Chwirut2は元の54行と公式2開始点で再実行した。認証予測への相対L2誤差は `9.49618e-10` と `3.67557e-10`、認証RSSに対する相対誤差は両方で約 `6.11e-12`。元のデータから独立に再計算し、4図の計216点と、一つの `results.json` へのリンクを照合した。 [NISTレポート](../results/retirement-20261130/nist/calculation/report.html) · [独立照合](../results/retirement-20261130/nist/independent-verification.json)

既知外枠の乗法対照は公開入口から固定予算30秒・32構造で実行した。Selectionで固定した同じ一式を既露出Finalの64行で採点し、全行が有効だった。元入力・生成式・保存ASTから独立に求めたRMSEは2.73406で、採点・集計・図表と一致した。ベンチマークと共通監査の関連34件が通過した。 [独立照合](../results/retirement-20261130/partial-equations/independent-verification.json) · [集計照合](../results/retirement-20261130/partial-equations/collection-verification.json) · [関連テスト](../results/retirement-20261130/benchmark-tests.log)

有限応答のPySRは、条件なしと探索中hardを同じ観測、分割、seed 17、native上限480秒、外側上限900秒で新規に実行した。元観測、固定分割、独立103点の指紋は変更前と一致した。既露出Final 142行は両条件で全行有効だった。最終版で、Selectionで固定した同じ代表を再採点し、出力の図表と共通集計を原表・生成式・凍結ASTの独立計算に照合した。

| 条件 | Final RMSE | 値域違反 / 103点 | 増加応答違反 / 103点 |
| --- | ---: | ---: | ---: |
| 探索中hard | 0.02526018 | 0 | 0 |
| 条件なし | 1.26626594 | 59 | 0 |

[hard条件の報告](../results/retirement-20261130/constraints/search/release-score/output/report.html) · [条件なしの報告](../results/retirement-20261130/constraints/none/release-score/output/report.html) · [共通集計と独立照合](../results/retirement-20261130/constraints/collection-verification.json)

## 仕上げの確認

### 固定式へ渡す条件と、係数を採用する根拠

検証した実行のpayloadは各実行記録に記す。通常サーフェスでは、`T ≥ 273.15 K` を宣言した同じ式の格子と凍結Predictionに `[−10⁻¹⁵,0,+10⁻¹⁵] ℃` を2断面で渡した。両方とも負の2点を域外と判定した。十進表記と異なる単位を混ぜた四点差は解析式と照合した。実際のChromeで自己完結HTMLの回答を開き、1,025行中の対象行を含む1ブロックだけを開くことを確認した。 [固定サーフェス](../results/finishing-review/coords/final-fixed-surface.log) · [解析参照と行読込](../results/finishing-review/coords/final-fixed-tests.log) · [Chrome実行](../results/finishing-review/coords/final-browser-row-scope.log)

桁落ちで正に見えた有限応答をStudyと公式PySRの目的関数で検査し、独立有理計算の負の符号に照合した。左右を別々に丸めると直線に曲率が出る対照は、宣言した中央差分で0を得た。現行版では、実数値の境界違反だけがある場合、実行値の境界違反だけがある場合、閉境界と一致する場合を区別した。共有slotのTorchSISSOで、下限7.7625の点を保存後に再実行し、Studyと受取側で同じ7.762500005862502を得た。 [coreの応答・読込79件](../results/finish-current/release-core-response.log) · [classicの実native 56件](../results/finish-current/release-classic-hard-point.log) · [classicの共通処理35件](../results/finish-current/release-classic-hard-point-pure-recheck.log) · [E2Eの11件](../results/finish-current/release-e2e-response.log) · [共有slotの独立した再実行](../results/finish-current/overlay-hard-point/repaired-point.json)

単位付き公開例を現行coreで実行し、ms・cmの元観測で選んだ式を受取側に発行した。新しい秒・メートル入力の2行は、元の法則から独立に求めた0.8 mと0.57 mに一致した。3行目は元の宣言域外として、行ID、無効理由、空の予測値を保持した。Finalは未使用だった。 [通常レポート](../results/finish-current/release-units/outputs/report.html) · [新入力の独立照合](../results/finish-current/release-units-replay.log)

独立観測の係数推定例は通常のequation-evidence 2fb916f5で実行した。元観測の閉形式参照と一致した傾きは2.01033748、95%区間は `[1.98975374,2.03092122]`。同じfitの残差χ²は4.27134で、自由度7の棄却境界14.06714の内側だった。fitの非減少性と幅も条件を満たし、同じfitを採用・発行した。Finalを開封していない。別対照では同じ狭い区間に対して観測模型と整合しない状態を保留した。また元の係数点の条件と再推定式の条件が異なる事例を、その用途で指定した式状態に従って判断した。 [現行版の独立照合](../results/finishing-review/statistics/final-2fb9-independent-example/verification.json) · [報告と同梱式](../results/finishing-review/statistics/final-2fb9-independent-example/result/report.html) · [保留と採用の対照](../results/finishing-review/statistics/final-core-controls/verification.json)

公式LikelihoodProfiler 1.6.1とJulia 1.11.7の固定profile 6716b794で、8事例と3対照を独立参照、実行版および凍結fitの再実行と照合した。アフィン6事例は採用し、非線形2事例は局所数値結果を保持して採否を保留した。残る3対照は走査限界、予算、回答可能性の混在を確認した。合成観測専用の履歴を使い、既存の利用履歴を変更せず独立性を確認した。これらの例は応答点の絶対値hard条件を使用しない。 [公式検証](../results/finishing-review/statistics/final-6716-cico/verification.json) · [現行profile](../results/finishing-review/statistics/final-2fb9-equation-evidence-execution/container_execution.json)

### 読込範囲と保存後の再利用

6716b794の公開SDKで24式、TrainとSelectionの計896行を持つStudyの最後の式だけを指定し、独立期待値23と一致した。親が開いたのはその式、共有文脈、TrainとSelectionの行IDの4 ZIP項目で、圧縮済みpayloadの読込は382,290バイト中5,734バイトだった。索引とZIPヘッダーは別に読む。選択した破損配列は指紋または実データ長で拒否し、全件照合は無関係な式の破損も検出した。実際の観測が必要なprofileは二番目の候補を指定して正しい観測と予測を使うことを確認した。全件監査・発行に必要な処理の所要時間は、対象指定の読込と区別する。 [独立読込](../results/finishing-review/coords/final-6716-study-storage-probe.log) · [21件の範囲](../results/finishing-review/coords/final-6716-study-storage-test.log)

同じ対象指定を新しく計算したRefractionの144式のStudyでも行った。定数数量は独立期待値1と一致し、親は10,761,989バイトのアーカイブで4項目の圧縮payload計60,896バイトを取得した。索引は92,677バイト、全件照合で開いた項目は293だった。利用例から断面・式の比較を発行し、数量差の左右の元式と基準fitを同梱して再利用した。 [Refractionの指定計算](../results/finish-current/refraction/study-scope.log) · [断面と式の比較](../results/finish-current/evaluation-figures/output/report.html) · [数量差の実行記録](../results/finish-current/paired-quantity-execution/container_execution.json)

### PySRの有限応答

同じ観測・分割・seed 17、native時間480秒、100反復、5群でPySRのhard条件ありと条件なしを実行した。外側のworker上限だけを両方で600秒から900秒に変更した。hard条件ありは最終版2fb916f5で探索から新規発行し、条件なしは直前版6716b794で同じ設定から探索して、現行版で独立103点を再検査した。どちらもSelectionで代表を固定し、既露出Final 142行を全行有効で採点した。独立参照は元CSV、飽和の生成式、凍結ASTの高精度評価を使い、比較と監査の発行を各armで照合した。

| 条件 | Final RMSE | 値域違反 / 103点 | 増加応答違反 / 103点 |
| --- | ---: | ---: | ---: |
| hard | 0.02526018 | 0 | 0 |
| なし | 1.26626594 | 59 | 0 |

[hard条件の独立照合](../results/finish-current/constraints-release/search/independent.log) · [hard条件の採点レポート](../results/finish-current/constraints-release/search/score/output/report.html) · [対照の独立照合](../results/finish-current/constraints-release/none-recheck/independent.log)

### Refraction

固定分割のFinal 1,000行に対し、Selectionで固定した5代表を採点した。元CSVと独立な `sin(theta1)/sin(theta2)` 参照を用いて予測値と行IDを照合し、比較・監査の発行物を検証した。参照RMSEはmean 20.40367、linear 19.96137、PySR 0、ParFam 1.16852、TorchSISSO 2.85251。全式で1,000行が有効だった。探索と固定比較の計算後、凍結した比較から再発行を行った。 [独立照合](../results/finish-current/refraction/independent.log) · [比較](../results/finish-current/refraction/outputs-final/report.html) · [採点](../results/finish-current/refraction/score/output/report.html)

### 非線形OODのParFam

固定nativeパッチで予定200、開始200、返却200、winner比較200を実行し、目的評価88,268回で予定を完遂した。有限な族fitは75件、非有限なfit返却は125件で、無効理由を実行記録に保存した。探索は65d2781bで完了し、作業ツリーの変更を検知したランチャーが比較に進まず終了した。保存済みの探索の指紋を保ち、6716b794の通常入口で比較・発行・採点を続行した。固定代表の独立参照RMSEはFinal全120行で0.0266330、内挿60行で0.0141199、外挿60行で0.0349179。全行が有効だった。元表・分割・独立生成式に照合し、Finalは既露出として記録した。 [探索の実行記録](../results/finishing-review/native/verified-ood/calculation/container_execution.json) · [続行経路](../results/finishing-review/native/verified-ood/recovery-execution/container_execution.json) · [独立照合](../results/finishing-review/native/verified-ood/independent-verification.json) · [採点レポート](../results/finishing-review/native/verified-ood/score/output/report.html)

## 座標・推定根拠・探索・指定読解の再検証

ベンチマークの共通payloadは `89c7498e4b8713f632e991888aa33345d50f0c6586f7736d1384b5c983341e24`。通常ランチャーで元の観測・分割・参照を使った。最終コードは `353a98e97e7ce4ac04df7c514667b0be2dd9493ecfcba8d8f11b3f678570748c` で、追加差分は一次元Studyの省略された `at` の正規化。今回のベンチマーク計画は断面を使わない。 [改修前の反例と受入条件](analysis_product_design.md#最終固定版に残る技術課題) · [現在の変更](analysis_design.md#座標推定根拠探索制約指定読解の実装)

条件付き推論は固定式と観測仮定について読む。構造を選んだ観測と係数推定用の観測が重なる場合、または同じ観測を使って作業座標・用途条件を変えた場合は、係数精度による採用を保留する。独立点検では、同じTrainで `u=x` を `u=2x` に変更した経路と、別台帳への受渡しで元の校正試料を再利用した経路を、公開入口から確認した。 [作業座標の対照](../results/finish-guards/review-inference.py) · [実際に校正したPredictionの受渡し](../results/finish-guards/review-calibration-lineage.py)

係数推定の公開例では、元の構造選択に使わなかった8試料から傾き2.01008338を得た。元CSVを使った独立な最小二乗計算と一致し、固定した観測仮定での95%区間は `[1.98949965, 2.03066712]`。推定用Trainで用途判断を行い、選んだ元構造と新fitをそれぞれ受渡し物に収めた。受取側で両方を読み込んで新規2入力を予測し、独立計算と照合した。この実行は固定Julia環境の一時コンテナで最終版と同じソースを照合した。通常ランチャーで更新した最終profileから、別seedの合成観測でも推定・採用・発行を確認した。 [科学的照合](../results/finish-technical-implementation/verified/statistics-independent-overlay/scientific-oracle.json) · [受取側の新入力](../results/finish-technical-implementation/verified/statistics-independent-overlay/portable-replay.json) · [一時コンテナの実行版](../results/finish-technical-implementation/verified/statistics-independent-overlay/execution.json) · [通常ランチャーの公開例](../results/finish-technical-implementation/verified/release-independent/result/report.html)

反復測定から測定誤差を得たEIVの元反例は、指定水準0.70、幅上限1、20回を維持した。数値分位点は `[1.957180644391085, 2.0607151492960747]` と一致し、統計的に支持された端点は空欄、用途判断は保留となった。最終係数成果物は発行されなかった。 [固定版の公開実行結果](../results/finish-technical-implementation/verified/statistics-bootstrap/outcome.json)

公式LikelihoodProfiler 1.6.1とJulia 1.11.7では、独立参照付きの8事例と、走査限界・計算予算・回答可能性の異なる混在要求の3対照が通過した。区間を科学的に支持できたアフィンの6事例は採用し、非線形sinの2事例は計算できた数値結果を保存して採否を保留した。一時コンテナで最終コードと一致するパッケージおよび固定Julia workerの指紋を照合し、隔離したPythonから実行した。 [合否と独立参照](../results/finish-technical-implementation/verified/statistics-cico-overlay/work/verification.json) · [実行版と依存](../results/finish-technical-implementation/verified/statistics-cico-overlay/execution.json)

元の℃での `[-1e-15, 0, 1e-15]` を使ったStudyでは、作業座標での平方の感度が独立参照の `[-2e-15, 0, 2e-15]` と一致した。0.3 mを下限 `0.300000000000000001 m` の比較域外とし、℃からKへ写す対比較でも右式の独立Predictionと入域判定が一致した。元域で可否が異なり、丸め後に同じ作業点となる二つの応答stencilも区別した。 [固定版の公開入口と独立参照](../results/finish-technical-implementation/verified/fixed-coordinate-evidence.json)

最終コードでは、組成の元座標から計算座標への変換・fit・保存後の予測を公開例で通し、90点で独立計算と照合した。遅延Finalと外部観測の監査・受渡しも公開例から実行した。Refractionの指定読解では同じ保存物を最終版から読み直し、回答と図を含む指定証拠の指紋が一致した。 [組成の保存後予測](../results/finish-technical-implementation/verified/release-geometry/calculation/final/result_summary.json) · [遅延Finalの受渡し](../results/finish-technical-implementation/verified/release-audit/deferred-linear/receiver/result/report.html) · [外部観測の受渡し](../results/finish-technical-implementation/verified/release-audit/external-saturation/receiver/result/report.html) · [最終版の指定読解](../results/finish-technical-implementation/verified/release-refraction-scope.json)

ベンチマーク版で発行と受渡しの116件が通過した。科学計算の広い確認は413件が通過し、一次元断面の省略値と、停留点の区間試験が丸めに敏感な微分条件に依存する二点を見つけた。省略値を正規化し、後者は有限な値の制約で同じsolverを選んで区間の判断を独立に確かめた。最終版の重点72件は、71件がまとめて通過し、外側の時間上限に達した組成の対照も単独実行で通過した。固定Juliaによる応答の2対照と共有slotの対照も通過した。共有slotの再試行では外側の上限を120秒から300秒へ変更し、nativeの35秒と探索設定を固定した。 [発行と受渡し116件](../results/finish-technical-implementation/verified/report.xml) · [広い確認](../results/finish-technical-implementation/verified/core-science.xml) · [最終版の重点確認](../results/finish-technical-implementation/verified/release-checks.xml) · [組成の単独再実行](../results/finish-technical-implementation/verified/release-geometry-test-retry.xml) · [Juliaの応答対照](../results/finish-technical-implementation/verified/release-native.xml) · [共有slotの再実行](../results/finish-technical-implementation/verified/release-guard-retry.xml)

PySR 2.7.2の目的関数は、作業座標の `[-1e-15, 0, 1e-15]` で増加候補を損失0、減少候補をInfと評価した。同じ共有slotを二回呼ぶ既知外枠では、引数と出力のguardと外側の係数制約が全体式を通じて作用し、保存式の新入力にもguardを再適用した。 [共通の応答規則](developer_spec.md#31-座標単位複雑度) · [実行した共有slotの回帰対照](../tests/test_pysr_template.py#L215)

NIST Chwirut2は元の54行と公式の2開始点を使用し、両試行が認証値との一致条件を満たした。認証予測への相対L2誤差は `9.50e-10` と `3.68e-10`、認証RSSに対する相対誤差は両方とも `6.11e-12`。 [固定版の全精度結果](../results/finish-technical-implementation/verified/nist/calculation/results.json) · [全観測の図表](../results/finish-technical-implementation/verified/nist/calculation/results.report/report.html) · [NISTの参照](https://www.itl.nist.gov/div898/strd/nls/data/Chwirut2.shtml)

数量差の結果を公開CLIで一件指定し、二つの元式と各基準fit、回答に対応する元の行、四つの同梱実行式を全件読込と照合した。小規模な通常比較では、二式の回答と図の元20行の指紋が全件読込と一致した。各一回のLinuxプロセス実行で、指定読解0.17秒で2式、全件読込2.76秒で8式が展開された。181件の媒体照合は独立に実行した。 [数量差の受渡し照合](../results/finish-technical-implementation/verified/paired/evidence-verification.json) · [小規模の読解計測](../results/finish-technical-implementation/verified/scope-small/results.json)

Refractionの通常比較では、回答、二式の式状態、図の元1,000行の指紋が一致した。同じ保存物を別々のLinuxプロセスで各一回読み、指定読解で2式・2.43秒・最大RSS 262 MiB、全件読込で116式・212.11秒・最大RSS 509 MiBだった。媒体1,010件の照合は別に行い、最大RSSは263 MiBだった。時間は同環境で他の固定実行が進んでいた時の観測値。 [二つの読取と媒体照合](../results/finish-technical-implementation/verified/scope-large/results.json)

有限応答の合成ベンチマークは、固定PySRのhard条件ありと条件なしを同じ観測で実行した。既露出Final 142行でRMSEは順に0.248474と1.266266、独立の103点で指定した値の範囲への違反は0件と59件だった。増加応答の違反は両方とも0件。独立計算は元の法則と保存ASTから行い、各14図を照合した。 [hard条件の独立照合](../results/finish-technical-implementation/verified/constraints/search/verification.json) · [対照の独立照合](../results/finish-technical-implementation/verified/constraints/none/verification.json)

NOAAの外部302行では、元の取得表から再計算したRMSEがlinear 1.227421 K、PySR 1.205659 K、ParFam 1.210048 Kだった。全式が絶対基準3 Kを満たした。非線形二式のlinearに対する改善量は、それぞれ事前の0.1 Kを下回った。摂氏と華氏の監査で同じ物理観測、判定、各94図を照合した。観測は既露出として扱った。 [独立計算と単位別実行の照合](../results/finish-technical-implementation/verified/cases/noaa/independent/verification.json)

寸法付き合成ベンチマークでは、元の6入力、既露出Final 140行、固定分割を使い、主5手法の代表をSelectionで固定した。原表と参照表から元の行、単位、観測誤差、真値誤差を再計算し、発行した256図と照合した。真値に対するOOD RMSEはPySR 0.015641 m、ParFam 0.952835 m、TorchSISSO 0.005658 m、E2E 2.212101 m、PhySO 0.006168 m。 [独立採点と図の照合](../results/finish-technical-implementation/verified/cases/dimensional_sparse/verification.json) · [既露出Finalの報告](../results/finish-technical-implementation/verified/cases/dimensional_sparse/score/output/report.html)

Refractionは固定代表5式を既露出Final 1,000行で独立採点し、174図を照合した。PySRの代表の参照RMSEはこの1,000行で0だった。非線形ノイズ付きOODの通常設定では、既露出Final 120行と真値表を使い、OODでの真値RMSEはPySR 0.069445、ParFam 0.159980だった。60図と元表・分割・行IDを照合した。両事例とNOAA・寸法付きの結果を通常の集計入口でまとめた。 [Refractionの独立採点](../results/finish-technical-implementation/verified/cases/refraction/verification.json) · [非線形OODの独立採点](../results/finish-technical-implementation/verified/cases/nonlinear_noisy_ood/verification.json) · [四事例の集計](../results/finish-technical-implementation/verified/benchmark-collection/summary.json)

ParFamの固定nativeで事前適格な先頭200fitを完了した実行では、92,029回の目的評価、Selection RMSE 0.0445304、独立真値に対するOOD 60行のRMSE 0.0349179を得た。先行実行と同じ先頭200件のnative返却とSelection判定を照合し、元参照CSVと保存予測からRMSE・MAEを再計算した。並行処理中に600秒の上限で49fitまでとなった試行も同じ先頭49件と一致した。その固定代表はOOD 60行中59行が有効で、全行のRMSEは未確定だった。再試行ではnativeと外側の安全時間を1,800秒、2,400秒に設定し、200件の探索枠・設定・分割・代表選択を同じにした。 [200件の照合と独立採点](../results/finish-technical-implementation/verified/ood-prefix-replay/fixed-prefix-receipt.json) · [再計算と添付の照合](../results/finish-technical-implementation/verified/ood-prefix-replay/replay-check2.log) · [時間で止まった試行](../results/finish-technical-implementation/verified/ood-prefix/timed-prefix-receipt.json)

## 観測・推定・受渡しの固定検証

元のCSVの十進境界、丸め前の座標合成、数量幅による採否、同じfitを参照する同名数量の実行を、改修前に再現した実例と照合する。固定splitの代表実行と独立参照、受領後に使う式の確認は別々に行う。 [仕上げの責務と受入条件](analysis_product_design.md#仕上げの責務と拡張手順) · [変更記録](analysis_design.md#観測推定受渡しをつなぐ仕上げ)

### 独立点検後の固定版

最終payloadは `6c04c3aa558315c6c3506031086cb0b3e81388107997d8d1ff62dfa2afd66809`。同じpayloadをcore・classic・E2E・equation-evidenceの固定profileで確認した。反例をまとめた4件はすべて通過した。Studyと保存後監査の陰関係、同じ0 ℃の断面・応答・固定点、複数式を束ねた予測・保存後の再実行、および一部の数量条件だけが成立した判断を最終成果物にできないことを確認した。 [4件の結果](../results/finish-implementation/final-focus.xml)

公開APIで同じ応答経路を評価し、`[-1, 0, 1] ℃` の有効性は改修前の `[false, false, true]` から `[false, true, true]` へ変わった。0 ℃の予測値102185.2は宣言した `8 T_K + 100000` の計算と一致した。遅延Finalと外部監査の例、および対応群を使う数量差の例も通常入口で実行した。 [応答の改修前](../results/finish-implementation/path-probe.log) · [応答の最終版](../results/finish-implementation/final-path.log) · [監査の公開例](../results/finish-implementation/final-audit-reuse-execution/container_execution.json) · [数量差の公開例](../results/finish-implementation/final-paired-quantity/result/report.html)

観測・複数式・群別fit・対応群・数量・用途の102件と、式のみの解析・応答・比較と発行の201件が通過した。公式CICOの8例と3対照、固定posteriorの11件も同じ最終payloadで再実行した。posteriorはPySIPSの実際の粒子と、保存した平均および再読込後の予測を含む。Demingの独立計算と公開経路でも同じ信頼集合と保留を得た。 [観測・推定](../results/finish-implementation/final-evaluation.xml) · [式解析・比較](../results/finish-implementation/final-formula.xml) · [公式CICO](../results/finish-implementation/final-cico/verification.json) · [PySIPS](../results/finish-implementation/final-posterior.xml) · [Demingの独立計算と公開判断](../results/finish-implementation/final-deming.log)

主5手法の `dimensional_sparse` と実単位の異なる観測を扱うNOAAを、最終payloadでも通常ランチャーから探索・比較・採点し、元の参照値と照合した。Final 140行と外部302行の原表値・単位・行IDが一致し、独立計算で得た下表の全手法の指標も初回統合版と一致した。寸法付きの256図とNOAAの摂氏・華氏の各94図を照合した。 [寸法付きの独立照合](../results/finish-implementation/final/dimensional_sparse/verification.json) · [NOAAの独立照合](../results/finish-implementation/final/noaa/independent/verification.json)

### 初回統合版の確認

- 初回統合版 `38035cca540fac07910acd9592d3ca4d3d22ceec3cc75193125e847e821f3cb6` では、観測と座標172件、測定と区間175件、発行・受渡し・テンプレート197件が通過した。公式CICOを隔離したJulia環境で実行し、8例と走査上限・solver予算・混在要求の対照を確認した。 [観測と座標](../results/finish-implementation/core-observations.xml) · [測定と区間](../results/finish-implementation/core-inference.xml) · [発行・受渡し](../results/finish-implementation/core-output.xml) · [公式CICO](../results/finish-implementation/cico/verification.json)
- 独立な既知誤差を使う真の傾き0のDeming対照で、旧局所端点は `[0.101887, 0.760381]`、改修後の信頼集合は宣言範囲内で `[-0.869109, 5]` だった。幅上限1の判断は採用から保留へ変わった。対照の固定実験20,000反復では、名目95%の局所尤度比が74.09%、固定傾き残差検定が94.95%の真値を含んだ。複数の潜在入力範囲も同じ再現スクリプトで出力した。 [固定版の公開実行と反復](../results/finish-implementation/deming-counterexample.log)
- 同じ基準fitの別定義を、経過秒まで同じ条件で一括発行した。原回答の分析元、公開CSVにある数量の値と定義、受渡しコードの出力がそれぞれ一致した。報告HTMLを除いても選んだ同梱式で二つの数量を実行でき、指紋が違う同梱ファイルは拒否された。 [改修前の反例](../results/finish-publication/equal-recorded-time/controlled-collision-receipt.json) · [改修後の対照](../results/finish-publication/handoff-answer-csv.log)
- 目的値だけに既知誤差を置くEIVの公開経路では、プロファイルと単独fitそれぞれの成果物が、実際のTrain4行を元CSVと同じ文字列、単位、行IDで保持することを確かめた。原表の `x=-0.1` を含む対照では、測定モデルがその行を受け取ったことと、通常の点予測には原宣言域外であることが併記された。 [通常例](../results/finish-publication/raw-fit-owner-public.log) · [域外の実測例](../results/finish-publication/raw-fit-invalid-input.log)
- 表・図の発行処理だけのA/Bでは、Refractionの同一保存ビューを投影し、索引に記録した2,271ファイルの指紋が全件一致した。約509 MBの出力は同量で、発行後の指紋読み直しが約508 MBから約174 MBに減った。Linux一時領域での一対の実行時間は89.04秒と75.17秒だった。 [計測結果と当時のpayload](../results/finish-publication/writer-performance.json)
- オフラインの報告読解28件と共有描画23件が通過した。 [読解](../results/finish-implementation/browser-runtime.log) · [描画](../results/finish-implementation/figure-renderer.log)

### 固定分割の再実行と独立参照

初回統合版の通常ランチャーで、下表の探索、Selection、固定した式の監査、採点と集計を実行した。各ケースでFinalまたは外部観測の原表値・使用単位・行IDを保存配列と通常報告の指定表から取り出し、元CSVと照合した。代表の再選択と再fitは行っていない。 [4ケースの集計](../results/finish-implementation/collection/summary.json)

| 評価用途 | 観測・独立参照との照合 |
| --- | --- |
| `dimensional_sparse` | 主5手法、固定Final 140行、256図を照合した。観測RMSEはPySR 0.02152、ParFam 0.67752、TorchSISSO 0.02070、E2E 1.61452、PhySO 0.02076 m。 [参照と図](../results/finish-implementation/dimensional_sparse/verification.json) · [元CSVとの照合](../results/finish-implementation/dimensional_sparse/readings.json) |
| `refraction` | 固定Final 1,000行、174図、参照式を照合した。観測RMSEはmean 20.40367、linear 19.96137、PySR 0、ParFam 1.16852、TorchSISSO 2.85251。PySRの一致はこの保存式と観測に関する結果。 [参照と図](../results/finish-implementation/refraction/verification.json) · [元CSVとの照合](../results/finish-implementation/refraction/readings.json) |
| `nonlinear_noisy_ood` | 元観測360行、固定Final 120行、60図を照合した。独立生成式への内挿／外挿RMSEはPySR 0.01005／0.06945、ParFam 0.01561／0.11567。 [参照と図](../results/finish-implementation/nonlinear_noisy_ood/verification.json) · [元CSVとの照合](../results/finish-implementation/nonlinear_noisy_ood/readings.json) |
| `NOAA` | 元のアーカイブ302行を独立に再構成し、摂氏・華氏で予測、残差、領域と露出判定が一致した。観測RMSEはlinear 1.22742、PySR 1.20566、ParFam 1.21005 K。全式が絶対基準3 Kを満たし、探索2式の改善は0.1 K未満だった。通常と独立の各94図を照合した。 [独立照合](../results/finish-implementation/noaa/independent/verification.json) · [元CSVとの照合](../results/finish-implementation/noaa/readings.json) |

いずれの監査も既露出の範囲内であり、未知観測での精度を表すには別の取得と評価が必要となる。ノイズのある域外条件は独立参照と観測誤差を分けて読む。

`nonlinear_noisy_ood` のParFamの外挿RMSEは、直前の別実行の0.03492に対して今回は0.11567だった。どちらも固定分割と同じ探索設定を使った。候補出力は以前の160件と今回の257件、探索時間は約271秒と約222秒で、比較対象はそれぞれのSelectionで固定した。出力の違いを記録し、この対照から改修と外挿誤差の因果は決めない。 [今回の探索状態](../results/finish-implementation/nonlinear_noisy_ood/calculation/discovery_results.json) · [直前の探索状態](../results/retirement-benchmark-20261129/nonlinear_noisy_ood/calculation/discovery_results.json)

## 旧経路撤去と再実行

固定版 `86f97b121f2814212c65be35559e359c31565faf82810dea1106d27ff3c02a88` で、対象の準備・探索・Selectionを再実行した。最終版 `2b3c84839d26ed0b56a7a673ae0ddc49b1b7434119ba035cf496f87ece730572` では、同じ凍結比較を使って採点、応答の別検査、通常HTMLと図表の発行、集計をやり直した。代表とfitは再選択・更新を行わず、固定Finalと外部年度の既露出を保持した。 [撤去と保持の記録](analysis_design.md#互換経路と重複した読込の撤去)

| 評価目的 | 実行と照合結果 |
| --- | --- |
| dimensional_sparseの寸法付き同定 | 固定の全6入力・主5手法を探索し、Final 140行、独立生成式、256図を照合した。観測RMSEはPySR 0.0215244、ParFam 0.6775201、TorchSISSO 0.0207005、E2E 1.6145194、PhySO 0.0207630 m。 [探索記録](../results/retirement-benchmark-20261129/dimensional/calculation/container_execution.json) · [最終版の照合](../results/retirement-benchmark-20261129/replay/dimensional/verification.json) |
| nonlinear_noisy_oodの内挿と外挿 | PySRとParFamを探索し、元観測360行とFinal 120行、60図を照合した。独立生成式への内挿/外挿RMSEはPySR 0.0100548/0.0694450、ParFam 0.0141199/0.0349179。ParFamは設定の時間上限に達した時点までの探索結果を採点した。 [探索記録](../results/retirement-benchmark-20261129/nonlinear_noisy_ood/calculation/container_execution.json) · [最終版の照合](../results/retirement-benchmark-20261129/replay/nonlinear_noisy_ood/verification.json) |
| NOAAの外部観測と単位・用途判定 | linear、PySR、ParFamの3代表を、元アーカイブの302行から摂氏と華氏で別々に監査した。物理的に同じ観測、既露出、絶対・地域別RMSEが一致した。観測RMSEは1.227421、1.205659、1.210048 K。全式が絶対基準3 Kを満たし、探索2式の改善は0.1 K未満。最終版では保存監査の公開再発行と新規採点を行い、34配列、5表、各94図を検証した。再発行の図は同一で、新規採点で異なる3 SVGは出典と監査の指紋だけが異なる。 [元アーカイブの摂氏・華氏照合](../results/retirement-benchmark-20261129/noaa/independent/verification.json) · [最終版の照合](../results/retirement-benchmark-20261129/noaa-replay/verification.json) |
| PySRの有限応答制約 | 文書化したPySR設定と固定seedで、制約なしと探索中制約の2条件を実行した。各Final 142行、別指定103点、各14図。独立評価では前者が範囲・微分の複合条件を満たさず、後者は指定点全件で満たした。観測RMSEは順に1.2662659、0.0472376。結果の範囲は指定点と今回の固定分割に限る。 [制約なし](../results/retirement-benchmark-20261129/replay/constraints/none/verification.json) · [探索中制約](../results/retirement-benchmark-20261129/replay/constraints/search/verification.json) |

- `benchmarks/collect.py` で5条件12件を集計した。集計表の式ID、露出、RMSEを各独立照合に結び、RMSE差の最大は `2.665×10⁻¹⁵` だった。 [集計表](../results/retirement-benchmark-20261129/collection/attempts.csv) · [集計照合](../results/retirement-benchmark-20261129/collection-verification.json)
- 最終版coreで関連232件が合格した。欠けた観測配列を持つStudyと監査を再封印しても拒否する対照、幾何と測定誤差の有効性、華氏と独自単位の微分、引用付き単位IDの再読込、受取側の校正と拡張を含む。先行実行の1件は、測定校正を単位換算として与えていたfixtureを明示校正に変更し、単体と最終版の関連回帰で合格した。表示runtimeは28件、図の共有座標は23件をオフラインで確認した。 [coreの結果](../results/retirement-benchmark-20261129/final-evidence-tests/tests.xml) · [校正の再確認](../results/retirement-benchmark-20261129/internal-calibration-final/tests.xml)
- 最終版の通常launcherで遅延Finalと外部観測の公開例を実行した。遅延Finalの受取側予測は2,300 mm・4,700 mm、元観測による参照RMSEは0.0058023 m。外部観測では単位・行順を変えた再監査で取得指紋と比較判定を保持した。別の公開例ではオフライン導入した拡張を別workerで動かし、保存後の80件の凍結予測が独立式と最大 `3.55×10⁻¹⁵` の差で一致した。 [監査と受渡し](../results/retirement-benchmark-20261129/audit-reuse-final-execution/container_execution.json) · [拡張と再読込](../results/retirement-benchmark-20261129/extensions-final/verification.json)
- 旧表示形式13は、通常の完全読込と選択読込の両方が受付時に拒否した。現行形式の保存監査は再発行できる。最終版のposteriorではPySIPS実探索と凍結後の一致を含む10件、更新前の固定版の保存監査・採用・受渡しの別点検では47件が合格した。 [旧成果物の拒否記録](../results/retirement-benchmark-20261129/old-display-rejection/container_execution.json) · [PySIPS実行記録](../results/retirement-benchmark-20261129/posterior-final-native/tests.xml)
- 幾何適用前の観測座標はFloat64である。`0 ℃` と `1e-15 ℃` がKへの換算で同一点になり、公開図表の座標も同じ値になる例を別に確認した。 [精度の対照](../results/retirement-entry-current/public-point-precision.log) · [原表値を併記する設計](analysis_product_design.md#仕上げの責務と拡張手順)
- 保持したRefractionで、元CSVと固定分割から全10,000行を読み、Study Train 8,000行、Selection 1,000行、監査Final 1,000行のID、保存入力座標、目的値と照合した。最終版の公開選択読込と完全読込は、指定2式、比較2表各10,000行と監査指標10行で一致した。保持済みの結果の読込確認なので、探索、再fit、監査の再採点は行っていない。 [独立読込ログ](../results/retirement-benchmark-20261129/refraction-retained-reader-review.log)

## 最終改修の固定実行

代表はSelectionで固定し、監査では再選択・再fitを行わない。固定Finalはいずれも既露出。二つの固定payloadの実行を記録する。 [変更記録](analysis_design.md#最終改修の実装)

### 厳密な単位表現に統合した固定版

payload `0531d1c0a9da82d559b558e2b49a7375ff3c6a1ce03557ef43de2b9b7d80ed6b`。各結果は通常launcherと固定profileで実行し、出力は `exact-release/` に置いた。

- 単位解決、未知単位の照合、解釈、観測座標、保存、角度微分の関連239件が通過した。度・分角・華氏の同一座標を確認し、同じFloat値に丸まる尺度でも厳密に異なる単位を拒否した。厳密に同じ別名は合格する対照を含む。 [coreの結果](../results/foundation-final-overhaul-20261129/exact-release/core-unit-tests/tests.xml)
- classicの単位・元座標・native接続の関連115件、固定重みを使うE2Eの関連31件が通過した。角度と周期の意味がnativeのSI7射影で区別できない場合に、事前に利用者へ知らせる挙動を無次元の対照と照合した。 [classicの結果](../results/foundation-final-overhaul-20261129/exact-release/classic-unit-recheck/tests.xml) · [E2Eの結果](../results/foundation-final-overhaul-20261129/exact-release/e2e-unit-tests/tests.xml)
- 公開CLIに研究室単位 `1 aqv = 2.5 mL` を定義し、通常HTMLを発行した。受取側で `1 doubleAqv = 2 aqv` を追加し、`2 doubleAqv` の凍結予測は独立計算どおり10 mL。追加定義・参照・出典と行IDが新しい結果に残った。 [公開実行の照合](../results/foundation-final-overhaul-20261129/exact-release/public-units/verification.json)
- NOAAの通常計算と外部採点を再実行し、元アーカイブ302行から摂氏・華氏を別々に監査した。両単位は同じ物理的観測集合、指標、既露出の判定を返した。通常採点と独立実行では34配列、5表、94図の対応を確認した。絶対基準3 Kは3式とも合格、linearからの改善0.1 Kは探索2式とも未達。全通常指標と判定が直前の固定実行と一致した。 [最新の元アーカイブ照合](../results/foundation-final-overhaul-20261129/exact-release/noaa/independent/verification.json) · [最新の発行物照合](../results/foundation-final-overhaul-20261129/exact-release/noaa/normal-score-verification.json)
- dimensional_sparseを主5手法で再実行し、固定Finalの140行、独立生成式、256図を照合した。観測RMSEは直前の固定実行と一致し、内挿・外挿の参照RMSEも表示精度で一致した。 [最新の探索実行](../results/foundation-final-overhaul-20261129/exact-release/dimensional/calculation/container_execution.json) · [最新の独立照合](../results/foundation-final-overhaul-20261129/exact-release/dimensional/verification.json)
- 固定equation-evidenceで公式CICOの8例と、スキャン限界、計算予算、回答可否が混在する要求の3対照を再実行した。 [公式CICOの照合](../results/foundation-final-overhaul-20261129/exact-release/cico/verification.json)
- 直前の固定実行で保存した候補を同じ凍結schemaで再検査した。refraction、Langmuir、NOAA、dimensional_sparse、nonlinear_noisy_ood、公開単位例の750候補と、Yachtの504候補で単位判定と診断が両固定版で一致した。Yachtとnonlinear_noisy_oodは固定代表のSelection予測・残差・mask、Final監査と公開表の読込も一致した。読込対照では旧imageの所有掃除後に指紋一致の旧sourceを使用した。 [保存結果の最終照合](../results/foundation-final-overhaul-20261129/unit-final-check/saved-unit-parity-final.json)
- Yachtは直前の固定版で7代表をSelectionに固定し、現行版でFinalを採点した。元アーカイブ308行と形状に基づく22群の分割を照合し、Finalの70行で代表を再選択・再fitせずに比較した。観測RMSEはmean 14.19735、linear 8.29461、PySR 1.57151、ParFam 0.70097、TorchSISSO 1.60179、E2E 1.28547、PhySO 1.57099。全結果と382図を照合した。ParFamは900族のfitを完了し、完了したfitで1,000,158回の目的評価を記録した。 [探索とSelection実行](../results/foundation-final-overhaul-20261129/release/yacht/calculation/container_execution.json) · [現行版の採点](../results/foundation-final-overhaul-20261129/release/yacht/score-exact-execution/container_execution.json) · [元アーカイブとの照合](../results/foundation-final-overhaul-20261129/release/yacht/verification.json)

### 全工程の固定比較と監査

payload `4973c344bf0264e6263b9ad329dcd72ed41bf419b3acf6a82139423546cfe0fd`。固定profileで実行し、結果を `release/` に置いた。

- classicのnative接続・条件・受渡しの関連417件、公式の固定重みを使ったE2Eの関連107件が通過した。ParFamの関数展開を含む4つの単項式ブロックは固定nativeと順序まで一致し、同じ係数で同じ予測を返した。 [classic実行記録](../results/foundation-final-overhaul-20261129/release/classic-native-tests/container_execution.json) · [E2E実行記録](../results/foundation-final-overhaul-20261129/release/e2e-native-tests/container_execution.json)
- coreで設定、数式・条件、係数確定、反例、成果物と公開例の関連166件、EIVの61件が通過した。固定equation-evidenceで公式CICO 8例と、スキャン限界、評価予算、回答可否が混在する要求の3対照が通過した。 [共通経路の結果](../results/foundation-final-overhaul-20261129/release/core-focus/tests.xml) · [EIVの結果](../results/foundation-final-overhaul-20261129/release/eiv-tests/tests.xml) · [公式CICOの照合](../results/foundation-final-overhaul-20261129/release/cico/verification.json)
- dimensional_sparseは全6入力・元AST40節点・固定seed 17で主5手法を再実行した。固定Finalの140行（内挿80行・外挿60行）、観測値、独立な生成式、256図を照合した。生成式への全140行のRMSEはPySR 0.011247 m、ParFam 0.679225 m、TorchSISSO 0.004390 m、E2E 1.616715 m、PhySO 0.004688 m。 [探索実行](../results/foundation-final-overhaul-20261129/release/dimensional/calculation/container_execution.json) · [独立照合](../results/foundation-final-overhaul-20261129/release/dimensional/verification.json)
- refractionはTrain 8,000行・固定seed 42でmean、linear、PySR、ParFam、TorchSISSOの代表を固定し直した。既露出Finalの1,000行は全代表で有効。観測と独立生成式へのRMSEは表示精度で順に20.403668、19.961375、0、1.168521、2.852512。PySRはFloatで生成式と実質一致し、実数同値性の判定は未確定。174図を照合し、オフラインの通常HTMLでSelectionの2図の元行、観測、定数基準の予測、対応CSVを確認した。 [固定Finalの独立照合](../results/foundation-final-overhaul-20261129/release/refraction/verification.json) · [オフライン表示の照合](../results/foundation-final-overhaul-20261129/release/refraction/browser-verification.json)
- refractionのFinal発行は509.0 MB、うち自己完結HTMLは91.6 MB、計2,272ファイル。凍結済みの比較・監査から再発行すると、索引内の全2,271ファイルの指紋が通常発行と一致した。発行のみの実時間は123.69秒、PythonプロセスのCPU時間は81.49秒、ピークRSSは1,394,504 KiB。2対象と完全な比較表10行の選択読込は0.257秒・232,696 KiB、全体読込は44.27秒・910,884 KiB。同じベンチマークの改修前の記録は568.5 MB・2,618ファイルで、実行時の負荷とメモリ上限には差がある。 [発行の計測](../results/foundation-final-overhaul-20261129/release/refraction/publication-measurement.json) · [選択読込](../results/foundation-final-overhaul-20261129/release/refraction/report-selected.json) · [全体読込](../results/foundation-final-overhaul-20261129/release/refraction/report-full.json) · [改修前の計測](../results/foundation-review-current-20261129/report-full.json)
- 同じdimensional_sparseで、ParFamに二次項を一つ加える疎な族を明示した。元AST上限・入力・分割・seedを合わせ、完了した族fitは既定の1件、528目的評価から22件、8,937目的評価になった。生成式へのRMSEは0.679225 mから0.005688 mになった。この事例で追加の探索がもたらした精度と費用の差である。 [追加族の実行](../results/foundation-final-overhaul-20261129/release/dimensional-sparse-family/replay/discover/parfam/17/engine_summary.json) · [独立照合](../results/foundation-final-overhaul-20261129/release/dimensional-sparse-family/verification.json)
- NIST Chwirut2の全54行を公式の2開始点からfitし、両方が認証値との許容差を満たした。保存予測・残差を元観測に対応させ、独立評価式で再計算した全行と4図を照合した。単位・既知外枠・応答の公開例もSelectionで実行した。 [NIST実行](../results/foundation-final-overhaul-20261129/release/scientific/nist-execution/container_execution.json) · [NISTの独立照合](../results/foundation-final-overhaul-20261129/release/scientific/nist/independent-verification.json) · [単位例の通常結果](../results/foundation-final-overhaul-20261129/release/scientific/units/outputs/report.html)
- 既知の測定誤差を持つ温度の例では、公式LikelihoodProfiler 1.6.1を使い、中心32 °F、独立計算の区間端点31.27986325 °Fと32.72013675 °Fを照合した。端点の最大誤差は式で定義した数量で8.42×10⁻⁹ °F、係数で2.29×10⁻¹⁰ °F。変換後にスキャン幅が潰れる問いは理由付きで保留し、通常CSVに保存した3問を照合した。 [独立計算とCSVの確認](../results/foundation-final-overhaul-20261129/release/scientific/thermal-cico/verification.json)
- Langmuirでは元観測17行と固定Finalの3行を照合した。観測RMSEはmean 0.331739、linear 0.142356、PySR 0.063772、ParFam 0.055042 mol/kg。TorchSISSOは探索を完了した。3候補とも圧力を無次元化せず対数に渡しており、要求された単位条件を満たさず適格代表なしとなった。3行の誤差から機構や一般精度は判断できない。 [独立照合と116図](../results/foundation-final-overhaul-20261129/release/langmuir/verification.json) · [手法別の結果](../results/foundation-final-overhaul-20261129/release/langmuir/score/summary.csv)
- nonlinear_noisy_oodは固定Finalの120行（内挿・外挿各60行）、ノイズなしの独立生成式、60図を照合した。生成式に対する内挿／外挿RMSEはPySR 0.01005／0.06945、ParFam 0.01561／0.11567で、今回の両代表は外挿の差が大きかった。 [独立照合](../results/foundation-final-overhaul-20261129/release/nonlinear_noisy_ood/verification.json)
- NOAAはlinear、PySR、ParFamを固定し、通常入口から別年の外部監査を行った。元アーカイブの302行を独立に再構成し、摂氏と華氏で観測の同一性、対象行、値、既露出判定を照合した。RMSEは順に1.227421、1.205659、1.210048 K。3式が絶対基準3 Kを満たし、探索2式のlinearからの改善は指定の0.1 K未満だった。通常出力と摂氏での再実行の値は34配列・5表で一致し、通常と独立出力の各94図を元表に照合した。 [通常実行](../results/foundation-final-overhaul-20261129/release/noaa/score-execution/container_execution.json) · [元アーカイブ・単位差の独立対照](../results/foundation-final-overhaul-20261129/release/noaa/independent/verification.json) · [発行物の照合](../results/foundation-final-overhaul-20261129/release/noaa/normal-score-verification.json)
- 既存拡張を明示してオフラインでインストールし、探索手法と追加解析を別workerから実行した。非連結域の間隙で無効行が残り、凍結式を再読込した80点の予測は独立計算と最大3.55×10⁻¹⁵の差で一致した。範囲は宣言した二次式族と合成データ。 [拡張の結果](../results/foundation-final-overhaul-20261129/release/extensions/verification.json) · [実行記録](../results/foundation-final-overhaul-20261129/release/extensions-execution/container_execution.json)
- 通常レポートのオフライン動作28件と共有描画23件を、現行のテンプレートで確認した。 [読解試験](../tests/verify_report_runtime.cjs) · [描画試験](../tests/verify_figure_renderer.cjs)

### 直前の固定候補と機構の独立対照

直前の固定候補は `79518c3dad45c7ff9311d8144f9846bc165d1515967965fcb9eef33c3464b1d7`。以降の実行コード差分はParFamの単項式列挙の修正であり、下記は当時の実行条件を示す。

- 温度の点・数量・境界、EIVの極端な尺度、式と応答点の十進値は新しい処理の導入時に独立参照で確認した。`x-0.1` に対する `0.1` と `0.100000000000000001` は同じFloat実行値を持ち、実数での正値性は前者が反証、後者が証明となる。説明用の温度差は厳密な273.15 Kを用いた独立計算と照合し、凍結対象の範囲は入力で宣言する対照へ更新した。 [式CLI](../results/foundation-final-overhaul-20261129/science/formula-cli-lexeme-fixed.json) · [EIVの共分散](../results/foundation-final-overhaul-20261129/science/covariance.json) · [境界fixtureの再実行](../results/foundation-final-overhaul-20261129/final/target-trace-recheck/container_execution.json)

## 共通の単位定義・数学解析・受渡し

- 最終固定core `d03d0dd255be412a28dda59fb14b82fc8f1f4d320f4c4551c166fa73a2e13b5e` で、K座標の恒等式の `32 °F → 0 °C` と `y≤0 °C` の証明を公開入口から再現した。mとcmで指定した同じ比較域は両方で証明を返し、端点の次のFloat64は予測で域外になった。公開サンプル `0.35 m` の両予測は同値で差は0だった。 [温度の根拠](../results/foundation-unit-semantics-20261129/verified-final/mathematics/temperature.json) · [長さと閉境界](../results/foundation-unit-semantics-20261129/verified-final/mathematics/length.json)
- 独立Decimal πとの対照では `13 arcmin` と `780 arcsec` が同じ閉境界に入り、次のFloat64は域外になった。公開監査で同じ観測の再使用を検出し、同一Floatに丸まる別の原値と別の名前空間を対照にした。確定できない旧台帳の指紋は履歴範囲を保持した。通常の配布を開き、独自別名と監査の記録を再読込した。高精度のcm入力では、保存したCSVに原文字列が残り、再実行した予測CSVが一致した。 [角度・観測履歴・受領後の再実行](../results/foundation-unit-semantics-20261129/verified-final/angle-audit.json)
- 同じ単位名に異なる定義があるPredictionの受渡しを拒否すること、換算前のFloat64上限を越える `1e310 cm` が `1e308 m` として有効であること、換算結果の非零値がゼロに丸まるケースが無効行になることを確認した。 [独立点検の再確認](../results/foundation-unit-semantics-20261129/verified-final/final-delta.json)
- 公開CLIで研究室の `1 aqv = 2.5 mL` を追加し、式の証明と通常HTMLを発行した。受取側で `1 doubleAqv = 2 aqv` を定義したところ、`2 doubleAqv` の入力は独立計算どおり `10 mL` を返し、実使用した定義・参照・出典が保存された。既知共分散の対照では `diag(-2,3)` に対応する変換後の交差項が −3、分散が4と36で独立計算に一致した。 [CLIと受取結果](../results/foundation-unit-semantics-20261129/verified-final/public-workflow/verification.json) · [符号付き共分散](../results/foundation-unit-semantics-20261129/verified-final/eiv-sign.json)
- NOAAは固定seed 43でlinear・PySR・ParFamの代表を新たに固定し、既露出の外部観測302行を元アーカイブから照合した。摂氏・華氏とも指紋、対象行、値、判定は同じだった。RMSEは順に1.227421 K、1.205659 K、1.210048 K。絶対基準3 Kは3式が満たし、linearからの改善は両探索式とも指定の0.1 K未満だった。両出力のCSVと各94静的図を照合した。 [探索の実行](../results/foundation-unit-semantics-20261129/verified-final/noaa/calculation/container_execution.json) · [外部監査と独立計算](../results/foundation-unit-semantics-20261129/verified-final/noaa/audit-verification/verification.json)
- dimensional_sparseは固定seed 17、全6入力、元AST上限40で主5手法を新規実行した。固定代表を既露出Final 140行で採点し、元観測、独立な生成式、内挿80行・外挿60行のRMSEを照合した。生成式への全域RMSEはPySR 0.011247 m、ParFam 0.679225 m、TorchSISSO 0.004390 m、E2E 1.616715 m、PhySO 0.004688 m。発行した図256点のハッシュを照合した。数値はこの設定とデータに対するもの。 [探索の実行](../results/foundation-unit-semantics-20261129/verified-final/dimensional/calculation/container_execution.json) · [独立計算と発行物](../results/foundation-unit-semantics-20261129/verified-final/dimensional/verification.json)
- refractionは固定seed 42、Train 8,000行で、mean・linear・PySR・ParFam・TorchSISSOの代表を再固定した。既露出Final 1,000行について、元観測と独立な `sin(theta1)/sin(theta2)` から対象行とRMSEを確認した。このデータでの参照式へのRMSEは順に20.403668、19.961375、0、1.168521、2.852512だった。発行した図174点のハッシュを照合した。 [探索の実行](../results/foundation-unit-semantics-20261129/verified-final/refraction/calculation/container_execution.json) · [独立計算と発行物](../results/foundation-unit-semantics-20261129/verified-final/refraction/verification.json)
- 同じpayloadの固定equation-evidenceで公式CICO 1.6.1の8例を再実行した。独立端点との比較に加え、走査不足、予算不足、正常な数量要求が別の保留質問と同居する場合を確認した。温度の追加対照では、関数量と係数の95%区間が6 Train行から得た独立解に最大 `8.42×10⁻⁹ °F` の差で一致した。逆換算で端点が潰れる問いのみを保留し、通常CSVの3行を確認した。 [CICOの実行](../results/foundation-unit-semantics-20261129/verified-final/cico/verification.json) · [実行環境](../results/foundation-unit-semantics-20261129/verified-final/cico-execution/container_execution.json) · [温度区間の独立照合](../results/foundation-unit-semantics-20261129/verified-final/thermal-cico/verification.json)
- 同じpayloadの固定E2Eで、実nativeを含む106件が通過した。有理式の閉区間で厳密な座標を使う受理検査、既知のアフィン外枠、応答条件、予測の確認を含む。14件は固定native内の `functorch.grad` の非推奨通知だった。 [E2Eの実行記録](../results/foundation-unit-semantics-20261129/verified-final/e2e-tests/container_execution.json)
- EIVの61件がすべて通過した。既知／反復推定共分散、単位換算、潜在座標、元hard条件、局所可行域、支持と採否、外部観測のmaskを含む。既存の公開例4系統（監査と持出し、予測区間、測定誤差、数式）も再実行した。外部表の再発行例は元観測を十進値として換算し、同じ物理値を再発行したことを指紋で確認する。 [EIVの実行記録](../results/foundation-unit-semantics-20261129/verified-final/eiv-tests-run/container_execution.json) · [公開例](../results/foundation-unit-semantics-20261129/verified-final/public-examples/verification.json)
- 共通の660件を確認した。初回は658件が通過し、旧入力の暗黙校正と `absolute` roleを使うfixtureが2件失敗した。fixtureを現行の校正タグと `value` roleで宣言し直し、温度の残差と符号付き差に対する数値期待値を保った。影響するファイルの48件を同じ固定版で再実行してすべて通過した。実際の探索・採点・対照と各実行のpayloadをまとめて照合した。 [初回の実行](../results/foundation-unit-semantics-20261129/verified-final/core-suite-run/container_execution.json) · [影響範囲の再実行](../results/foundation-unit-semantics-20261129/verified-final/core-affected-rerun/container_execution.json) · [完了照合](../results/foundation-unit-semantics-20261129/verified-final/acceptance.json)

## 単位定義・可行域・疎な探索族の再検証

- 固定実行版 `d83120e37071d8f88f3b17ba1ca2a79cf4869d954b487b2a6a00dfab3608dbd9` の公開実行で、273.15 Kの点値・係数数量・極限が保存した予測と同じ32 °Fになり、明示校正を入れた式では点値・極限・持出し予測と通常CSVが−100 cmで一致した。これとは別に、表示用の摂氏を経由して範囲外になる反例を修正し、入力 `−459.6699 °F` の凍結予測・点値・左極限が `1/18000 K` を同じFloat64値に写すことを公開入口で確認した。次の表現可能な域外入力は無効のままである。 [固定版の予測・数量・通常CSV](../results/foundation-frozen-20261128/public-quantity/verification.json) · [数量と式・比較の回帰](../results/foundation-resolver-20261128/public-point-source.xml)
- リットル／立方デシメートル、keV／MeV、m／cm、°C／°Fの単位と行順を変更した公開監査で、境界内の行・採点・判定・物理観測指紋を照合し、2回目の既露出を確認した。定義値と近似尺度の保存、同じ近似基底を共有する接頭語の比、物理単位と明示校正を含めた関連220件が固定coreに現ソースを接続した確認で通過した。 [4種類の監査対照](../results/foundation-unit-definitions-recheck-20261128/verification.json)
- 固定版のEIVで、hard条件によって `a>3` になる量 `a+0*log(a-3)` と元の傾きが同じ区間 `[3.2142857143, 3.8964158730]` を返した。可行域の中に穴がある量は保留した。狭い潜在域で基準fitの係数3.8と白色化残差ゼロを照合し、実workerの25秒打切り後も独立計算した90%支持集合 `[2.9751053548, 4]` を再読込・通常HTML/CSVで確認した。打切り時の採用区間は空で、採否は保留だった。一般の非零残差や非凸問題には、可行状態を照合して数値最適化し、基準反証が見つかった場合に採用を保留する扱いを維持する。 [固定版のEIV対照](../results/foundation-frozen-20261128/eiv-public-verification/verification.json)
- 最終固定実行版でdimensional_sparseの主5手法を新規実行した。固定seed 17、全6入力、元AST上限40で代表を固定し、既露出Final 140行を監査した。元観測と独立な生成式から代表の予測、内挿80行・外挿60行と全10組の比較量を照合した。生成式への全体RMSEはPySR 0.01125 m、ParFam 0.00569 m、TorchSISSO 0.00439 m、E2E 1.61671 m、PhySO 0.00469 m。ParFamの基準設定を同じ観測・分割・上限で別実行した値は0.67923 mだった。疎な族の21個の二次支持は各31節点で収まり、nativeの評価回数は528から8,937へ増えた。別の3入力の合成問題でも、交互作用を持つ式を保存・再読込し独立予測と照合した。E2Eの単位未確定は、その必要条件に適格な候補を限定する。 [主5手法の実行](../results/foundation-release-20261128/dimensional-current/container_execution.json) · [独立な採点](../results/foundation-release-20261128/dimensional-verification.json) · [ParFamの対照](../results/foundation-release-20261128/parfam-effect.json)
- NOAAも最終固定実行版で代表を凍結し、元の同地点観測365行を摂氏と華氏で外部監査した。比較域の364行、公開式の独立予測、指紋、用途基準の判定が一致し、華氏の再監査には利用履歴が付いた。全体のRMSEはlinear 0.97942 K、PySR 0.98236 K、ParFam 0.99478 K。比較域でlinearに対する0.1 K改善を満たす探索式はなかった。 [単位を変えた公開監査](../results/foundation-release-20261128/noaa-units/verification.json)
- 固定実行版 `3257d55a8836b24cbc7efab8af1131a6eda5ab741532a51593d9e7116c7913e1` のCICO 1.6.1で、8例と走査・予算・混在質問の3つの対照が通過した。別の同時3問では同じ温度切片の関数量と係数曲線の95%端点が、6 Train行と既知分散から求めた独立解に最大 `8.42×10⁻⁹ °F` の差で一致した。Kelvinへ逆換算して両端を区別できない問いだけを保留し、通常CSVに3問が並んだ。 [CICOの実行](../results/foundation-frozen-20261128/cico-final/verification.json) · [異なる単位の3問の独立照合](../results/foundation-frozen-20261128/thermal-cico-final/verification.json)
- 同じ最終版のcoreで外部監査、数量差、測定誤差、予測区間の公開例4系統を再実行した。受領データの予測と成果物の作成まで、各例が終了0だった。 [公開例の実行](../results/foundation-frozen-20261128/public-examples-final-execution/container_execution.json)
- 最終版のcoreで観測・単位・入力幾何・監査・指定読込・保存の共通ワークフロー292件と、EIV・数量・fit・尤度・数学解析の287件がすべて通過した。前者で出た8件の警告は既定のTrain範囲外通知である。 [共通ワークフロー](../results/foundation-frozen-20261128/workflow-final/container_execution.json) · [推定・数量・数学解析](../results/foundation-frozen-20261128/analysis-final/container_execution.json)

## 単位・係数可行域・同定可能な組合せの改修

- 固定実行版 `9cdce589d5420936a8bf8235b2947f7a56a2397d59af0dc4a9af8cd05093709a` で、共通ワークフロー289件、公開例4系統、固定classicのTorchSISSO共有外枠4件、公式CICOの8例と3つの対照を確認した。推定・数学解析の広域実行は272件が通過し、実行開始時の旧EIV期待値1件が失敗した。独立残差で基準fitの反証を確認し、反証例と支持される対照の両方を含む現行EIV重点8件を同じ実行版で再実行した。重点確認の最初の試行はWindows共有上の発行先renameが1件失敗した。Linux側の一時領域で8件、Windows共有上で失敗した当該ケース1件が再試行で通過した。 [共通ワークフロー](../results/foundation-coordinates-20261128/workflow-test/container_execution.json) · [広域推定・数学解析](../results/foundation-coordinates-20261128/analysis-test/container_execution.json) · [現行EIV重点確認](../results/foundation-coordinates-20261128/eiv-domain-final/container_execution.json) · [Windows共有での再確認](../results/foundation-coordinates-20261128/eiv-bind-retry-execution/container_execution.json) · [公開例](../results/foundation-coordinates-20261128/examples-execution/container_execution.json) · [TorchSISSO](../results/foundation-coordinates-20261128/torchsisso-execution/container_execution.json) · [CICO](../results/foundation-coordinates-20261128/cico/verification.json)
- EIVは元のhard応答で傾きの下限が `9/2.8` になる空集合例で精度判断を保留した。自由切片の対照では `b≤2.25` と `y(2)≥6` から求まる下限 `15/8` が入り、区間 `[1.875, 2.6313927097]` と採用を保存した。測定誤差のある入力にtarget支持域を併用した対照では、独立残差の支持集合を保存し、より良い可行点が見つかった基準fitからの区間採用を保留した。任意の非線形や連成したlatent域の有限標本保証は未対応で、境界付近では基準fitの数値精度が判定を制限する。 [修正前に採用した対照](../results/foundation-final-review-latest-20261128/science/eiv-hard-domain.json) · [現行EIV重点確認](../results/foundation-coordinates-20261128/eiv-domain-final/container_execution.json)
- `0.35 m` と `35 cm` の域端点で同じ比較対象行と判定になり、次の表現可能な域外値は除外された。保存済みの明示校正でも、受取側のm/cm指定と出力のm/cm換算を含めた点値が一致した。候補式中の係数の積が別順に現れる対照は10/10試行を回答し、独立OLSと一致した。公開例の24試行は独立計算との差が最大約 `3.89×10⁻⁸` で、保存CSVと受取先の回答を照合した。 [比較域の境界](../results/foundation-units-recheck-20261128/region-units.json) · [因子順の対照](../results/foundation-after-final-review-20261128-affine/review-replay.json) · [数量差の公開例](../results/foundation-after-final-review-20261128-affine/verification.json)
- NOAAは通常launcherでlinear・PySR・ParFamの代表を固定し、同地点の既露出2024年の公開アーカイブ365行を摂氏・華氏で再監査した。元レコードと凍結時の領域から、両入力が同じ比較対象364行・予測・物理観測の指紋・用途判定になることを独立確認した。全365行のRMSEはlinear 0.97942 K、PySR 0.98236 K、ParFam 0.99478 K。絶対基準3 Kは全式が満たし、比較域でlinearからの改善は −0.00312 Kと −0.01553 Kで、相対基準0.1 Kは両式とも未達だった。この比較は同地点の運用監査を示す。 [代表固定の実行](../results/foundation-coordinates-20261128/noaa-current/container_execution.json) · [摂氏・華氏の独立照合](../results/foundation-coordinates-20261128/noaa-units/verification.json) · [NOAAの観測項目](https://www.ncei.noaa.gov/pub/data/uscrn/products/daily01/README.txt)
- dimensional_sparseはseed 17、全6入力、元AST40節点の共通条件で主5手法を通常launcherから再実行した。固定済みの5式を既露出Final 140行で採点した。独立に生成式と公開式を評価して、元行、観測RMSE、参照RMSE、内挿80行と外挿60行、全10組の予測差と二乗誤差差を照合した。生成式への全域RMSEはPySR 0.01125 m、ParFam 0.67923 m、TorchSISSO 0.00439 m、E2E 1.61671 m、PhySO 0.00469 m。この差は固定設定と当該生成問題での結果である。 [探索の実行](../results/foundation-coordinates-20261128/dimensional-current/container_execution.json) · [Finalの採点](../results/foundation-coordinates-20261128/dimensional-score/summary.json) · [元観測・生成式からの独立照合](../results/foundation-coordinates-20261128/dimensional-verification.json)

### 89点レビュー時の未解消対照

- 凍結式 `y=x`、閉区間 `[0, 0.001] m³` の公開Predictionで、同じ体積 `1 dm³` は境界内、`1 L` は境界外になった。外部単位辞書で分解されたFloatの尺度を定義として凍結したため、リットルだけが `0.0010000000000000002 m³` になった。物理的に次の表現可能値を入れた対照も境界外である。同じ2観測を単位表現と行順だけ変えて外部監査すると、RMSEは両方0でも観測指紋が分かれ、2回目も未使用申告に基づく監査になった。 [凍結式と外部監査の再現](../results/foundation-coordinates-20261128/liter-audit-review.json) · [次の表現可能値の対照](../results/foundation-coordinates-20261128/liter-boundary-review.json) · [単位辞書の読込](../pkgs/symbolic/src/ml_platform_symbolic/units.py#L252) · [NISTの単位定義](https://www.nist.gov/pml/owm/si-units-volume)
- EIVのhard条件で `a>3` が保証される場合、同じ可行域に対する `a` の信頼区間を確立し、`a+0*log(a-3)` は保留した。元数量の定義域を係数個別の箱で確認してからhard条件を射影する順序のためである。同じ温度 `273.15 K` を°Fで出力する点数量と凍結予測も、点数量の換算経路で最下位桁が一致しなかった。 [数量の定義域](../pkgs/symbolic/src/ml_platform_symbolic/equation_evaluation/backends/eiv_profiles.py#L225) · [点数量の換算](../pkgs/symbolic/src/ml_platform_symbolic/question_results.py#L620)

## 定義域・監査目的・指定読込の境界改修

- EIVの独立残差計算で、正しく定義できる傾きの90%端点 `[1.72630935, 2.66433627]` を照合した。同じ観測で数量に対数の定義域や除算の穴を加えると、局所交差を残して信頼集合・採否を保留した。元モデルに作用しない自由係数、基準点の桁落ち、有限端点のオーバーフロー、元式での桁落ちも対照した。Float照合は基準fitと有限端点、およびその係数点で評価した保存潜在行が対象。 [定義域と独立端点](../results/foundation-meaning-20261128/quantity/eiv-domain-verification.json) · [有限精度の対照](../results/foundation-meaning-20261128/quantity/eiv-affine-float-verification.json)
- 数量差は `a*b`、`b*a`、`a*(1+b)-a` を同じ量として扱い、異なる係数分解で定義域が変わる数量と、元式で桁落ちする数量は理由を残した。公開例の24回の対再標本化は独立OLSと最大約 3.89×10⁻⁸ の差で一致し、受取側で基準差と端点を再現した。 [対再標本化の独立照合](../results/foundation-meaning-20261128/quantity/paired-current-verification.json)
- 比較域 `x∈[1,3]`、後受領Final `x=[8,9]` の相対監査は、残差のみの陰関係式を候補に含めてもラベルを開かない。同じ残差ビューを明示指定した対照は開封し、元残差 `[192, 280] m²`、独立計算したRMS `240.0666574 m²`、元行IDと判定を通常のHTML・CSVに残した。単位・行順を変えた `0.35 m` と `35 cm` の照合、通常・後受領Finalと外部監査の往復を実行し、開封後の露出区分と根拠が一致した。別の測定値と別の明示名前空間は独立の負対照として確認した。 [目的別監査](../results/foundation-audit-purpose-20261128/public-verified/verification.json) · [観測の独立対照](../results/foundation-audit-purpose-20261128/observation-extended/verification.json)
- refractionの同じ比較を形式17で発行し、論理表512、図517、完全値CSV525、静的画像94の数値・表示を照合した。根拠ブロックを独立化した結果、総発行は477.0→482.5 MB、HTMLは100.9→98.6 MB。第三の式の根拠だけの欠落を全件読込が検出し、指定二式と比較10行は同じ内容を返した。オフラインChromeで図の行ID、観測・予測値、対応CSVを確認した。 [最終版の発行と欠落対照](../results/foundation-meaning-20261128/verified-use/refraction-closure.json) · [全体の数値照合](../results/foundation-selective-20261128/refraction-verification.json) · [ブラウザー確認](../results/foundation-selective-20261128/refraction-browser.json)
- 最終payload `82d194d14e78ac6993015b8ae72d6fbca92ef292e9f807e0b727a0fb6dd9a1ef` の固定equation-evidenceで公式CICOの8例と3対照が通過した。範囲外の走査と有効な数量を同時に指定し、正常な区間と採用、範囲外の理由を保存し、通常の区間表で両方を照合した。同じpayloadの固定classicで、TorchSISSOの符号付き共有外枠の4例を公開探索、Study、持出し、新入力予測まで再実行した。 [公式CICOの結果](../results/foundation-meaning-20261128/final-cico/verification.json) · [混在質問のCSV](../results/foundation-meaning-20261128/final-cico/linear-basis/mixed-questions-output/tables/) · [TorchSISSOの実行記録](../results/foundation-meaning-20261128/final-torchsisso-execution/container_execution.json)
- NOAAの2024年アーカイブを既露出として再入力し、固定した比較・工学基準で採点と形式17の発行を再実行した。全365行のRMSEは対照linear 0.97942 K、PySR 0.93779 K、ParFam 0.99478 K。比較域364行での対照からの改善は0.04180 Kと−0.01553 Kで、相対基準0.1 Kはどちらも未達。元の表と公開式から独立に算出した。 [今回の採点照合](../results/foundation-meaning-20261128/verified-use/noaa/independent-verification.json)
- 最終coreで共通フロー246件と数量・推論174件が通過した。後受領と外部監査、監査目的別の開封、対再標本化の受渡し、EIV、予測区間の校正と被覆を公開入口から実行した。NOAA、refractionも同じ実行版で処理した。再発行HTMLの指紋はオフラインChromeで確認したものと一致した。 [共通フローの記録](../results/foundation-meaning-20261128/final-core-workflow/container_execution.json) · [数量・推論の記録](../results/foundation-meaning-20261128/final-core-analysis/container_execution.json) · [公開実行の記録](../results/foundation-meaning-20261128/final-public-execution/container_execution.json) · [監査目的別の最終対照](../results/foundation-meaning-20261128/verified-use/audit-purposes/verification.json)

## 観測、数量、監査の統合改修

- 公開CLIの後受領Finalと外部監査を実行した。直線の独立RMSEは0.0058022984 m、飽和式は0.0591607978 m。各式は比較と決定を保存してから採点し、絶対誤差と固定参照からの改善を別々に照合した。全候補の外部監査をそのまま発行し、受取側で二式と保存基準を指定読込した。指名した式の新規点予測は直線[2300,4700] mm、飽和式[1347.3684,1754.8387] mm。移設の別例では送信側の元ディレクトリなしに同じ比較CSVと点値を確認した。 [公開例の結果](../results/foundation-90-20261128/audit-reuse-current/) · [独立な移設確認](../results/foundation-90-20261128/identity-audit/independent/verification.json)
- 観測・開封の重点17件で、地点の実列名変更、同一外部行の並べ替え、地点と独立群の区別を確認した。相対のみで参照を欠く、領域が空、または公開入力に対して適格な比較式が共同で有限実行できない場合は、目的値を開く前に停止した。評価可能な絶対基準がある対照では同じ観測の初回監査を完了し、相対結果は理由付きの未評価となった。
- EIVの独立な閉形式計算を各20,000反復で行った。水準95%で、旧Wilks閾値の真値包含はn=128/1,024/4,096で82.98%/83.25%/83.31%、固定傾きの残差pivotでは94.985%/94.835%/94.92%。別の公開実行では、同じ4行の90%信頼集合の幅約0.938を精度判断に用い、上限0.8は保留、1.0は採用だった。一般非線形の例は信頼水準の支持を未確定とし、局所尤度差の数値交差を保存した。EIV関連44件が通過した。 [独立計算と用途条件](../results/foundation-90-20261128/eiv-inference-verification.json) · [一般式の出力](../results/foundation-90-20261128/measurement-intervals/example.json)
- 通常fit、群fit、数量差、採否と受渡しの50件、固定classicでTorchSISSOの36件を確認した。傾き・切片と識別できない個別係数を分け、再標本、元の可行条件、群別Predictionを照合した。固定倍率の共有slotは異倍率、負の倍率、合計ゼロ、元式のhard応答を確認した。ゼロ和の二項例は独立行列との最大予測差が8.88×10⁻¹⁶だった。
- Chwirut2を公式2開始点、全54行、同じ1,000関数評価予算で実行した。認証予測の相対L2差は約9.50×10⁻¹⁰と3.68×10⁻¹⁰、RSS相対差は両方約6.11×10⁻¹²で、事前の1×10⁻⁶以内。 [NISTの実行](../results/foundation-90-20261128/benchmarks/nist/results.json)
- refractionは同じ固定比較を形式16で発行した。論理表512、図517、静的画像94、元行と全精度数値を維持し、250図表の25万行が基表を共有した。発行全体は520.7→477.0 MB、自己完結HTMLは134.6→100.9 MB。2 CPU・6 GiBの別プロセスで、二式と比較10行の指定読込は0.535秒・248,932 KiB、入力別残差1,000点は0.254秒・199,224 KiB。全件は22.45秒・911,228 KiBだった。OSのファイルキャッシュは制御していない。オフラインChromeで、点を開いて元行とCSVを確認した。 [数値と資産の照合](../results/foundation-90-20261128/refraction-layout16-final-verification.json) · [ブラウザー確認](../results/foundation-90-20261128/refraction-layout16-final-browser.json)
- NOAAの固定設定を通常launcherで再実行し、同地点の既露出302行では、PySR・ParFamのlinearからの改善は0.02792 K・0.01737 Kで、0.1 Kに届かなかった。同じ比較と用途基準を凍結してから新たに取得した公開2024年ファイルでは、全暦日366日のうち補正型と欠損条件を満たす365行、比較域364行を使用した。全365行の公開式から独立計算したRMSEはlinear 0.97942 K、PySR 0.93779 K、ParFam 0.99478 K。全式が絶対3 Kを満たし、比較域の改善は0.04180 K、−0.01553 Kで、探索2式とも相対基準に届かなかった。アーカイブ公開前の未露出や日ごとの統計的独立性、新地点での性能にはこの観測を使わない。 [既露出の再監査](../results/foundation-90-20261128/benchmarks/noaa-current/score/summary.json) · [取得前の比較と基準](../results/foundation-90-20261128/benchmarks/prospective-noaa/frozen-selection.json) · [別年の独立計算](../results/foundation-90-20261128/benchmarks/prospective-noaa/independent-verification.json) · [NOAAの観測項目](https://www.ncei.noaa.gov/pub/data/uscrn/products/daily01/README.txt)
- Yachtの固定70行はmean・linear・dictionaryのRMSEが14.19735、8.29461、1.65335。nonlinear_noisy_oodは既露出120行の真式参照でPySR 0.04962、ParFam 0.08253。内挿と外挿を分け、元式と元観測から再計算した。 [Yachtの独立照合](../results/foundation-90-20261128/benchmarks/yacht-current/independent-verification.json) · [非線形の独立照合](../results/foundation-90-20261128/benchmarks/nonlinear-current/independent-verification.json)
- dimensional_sparseは固定seed 17の全6入力・全5手法を同じ設定で通常launcherから再実行した。既露出140行の真値参照RMSEはPySR 0.01124746、ParFam 0.67922505、TorchSISSO 0.00438989、E2E 1.61671465、PhySO 0.00468789 m。独立なNumPy評価で全代表の行別予測が一致し、全体・内挿・外挿と固定10ペアの予測差・二乗誤差差を照合した。 [公式5手法の実行記録](../results/foundation-90-20261128/benchmarks/dimensional-current/calculation/container_execution.json) · [独立照合](../results/foundation-90-20261128/benchmarks/dimensional-current/independent-verification.json)
- Langmuirは少数実測の固定Final 3行を照合し、mean・linear・PySR・ParFamのRMSEは0.33174、0.14236、0.06377、0.05504 mol/kg。TorchSISSOのnativeは完了し、可搬な候補は0件だった。この3行から係数や機構の一意性は判断できない。5種類の新規探索で得た固定比較から、NOAAの2観測年を含む6監査を現行 `collect.py` で集計した。通常launcherの主実行、採点・集計、refractionの固定比較再発行は共通payload `c488fee547de51531bf8d03b5aeadad42de1550382fde0b471d7793620fc7251`。 [Langmuirの独立照合](../results/foundation-90-20261128/benchmarks/langmuir-current/independent-verification.json) · [6監査の集計](../results/foundation-90-20261128/benchmarks/collected/summary.json)
- 独立レビューの追加修正後は、最終payload `47fe365f57287ea953c210e2c73b1c0b1e8698f2d9ea041f4cd62722158219ee` の固定coreで監査・読解等149件と、切り離したパッケージ等の4件が通過した。部分読込は同梱索引の差替えを拒否し、選んだ根拠と無関係のCSVが壊れていてもその根拠を読める。全件読込は同じ破損を拒否する。全予測が無効なFinalは目的値を開かず、未採点理由と凍結式を発行し、受取側で `1/x` を `x=2` に適用して0.5を得た。形式5の校正・被覆の公開例と、全候補監査の通常発行・受取例も実行した。NOAA 2024の固定監査は保存証拠から再発行し、絶対指標・相対指標・比較域の元行の3 CSVがバイト一致した。 [最終coreの実行記録](../results/foundation-90-20261128/final-core-tests/container_execution.json) · [絶対基準と凍結式](../results/foundation-90-20261128/identity-audit/absolute-guard-benchmark/verification.json) · [校正と被覆の例](../results/foundation-90-20261128/identity-audit/interval-v5-example/outputs/report.html) · [NOAAの3表照合](../results/foundation-90-20261128/final-noaa-reissued-verification.json)
- 固定classic、e2e、equation-evidence、equation-analysisを同じ最終payloadで再構築し、通常launcherの起動と実行版の照合を確認した。equation-evidenceでは隔離されたinstalled packageで公式Julia/CICOの8ケースも実行した。局所／全係数域の判断、端点、用途判断、再読込を確認し、走査不足と予算不足の2対照では未確定の根拠を保持した。 [固定CICOの実行と独立照合](../results/foundation-90-20261128/final-cico/verification.json)

## 発行・区間・独立監査の確認

- 保存されたrefractionの同一比較を `outputs` で発行形式15に再発行した。全512表のCSV、20表の全値TXT、517図、94静的画像、図専用の490,030行、復元した論理根拠を照合した。発行全体は779,718,836から520,666,311 byteになった。元比較のSHAは `6312208113367f506ad9fe0251d373a0839c116fbe3f3ebde8fbc74c0842a8c0`。オフラインHTMLで1,000行の比較図を展開し、点を選んで元行ID、全精度値、対応するCSVと条件TXTを読んだ。 [独立照合](../results/foundation-publication-20261128/refraction-current-independent.json) · [対話表示](../results/foundation-publication-20261128/refraction-current-interactive.json)
- 現行の公開読込・部分根拠読込・package全体読込は以前の発行物を形式の境界で拒否した。元のnonlinear_noisy_ood比較から、NodeをPATHに含めず `--no-html --no-figures` で、元図の点列と条件を含む全595表を発行した。 [旧形式の確認](../results/foundation-publication-20261128/retired-layout-check.json) · [CSV/TXTの出力索引](../results/foundation-publication-20261128/text-current/metadata/output_index.json)
- 既知共分散EIVの回帰44件が通過した。狭い閾値超過を明示走査で捉えた合成例で、近い側の受理済み端点を独立計算 `[0.9031582860, 1.6407757828]` と照合した。同じ量を `2*a` として依頼した端点は値と幅が2倍になった。途中の試行に失敗した場合は跨いで端点を採らず、保存後の改変も拒否した。公開例は係数 `a` と潜在応答 `a+b` の80%局所区間、基準fit、端点ごとの最大未評価幅を出力した。通常発行と持出しの区間CSVは同じSHAだった。 [EIVの44件](../results/eiv-local-refinement-verified.xml) · [測定誤差の公開例](../results/foundation-publication-20261128/measurement-current/profile-output/report.html)
- 合成の直線はFinalを後受領し、飽和式は別の外部表から同じ固定用途条件を監査した。直線のRMSE 0.00580 mは絶対・相対基準を満たした。飽和式のRMSE 0.05916 mは絶対上限0.02 mを超え、改善幅0.24281 mは相対要求0.15 mを満たした。飽和式を同じ観測で再監査し、値を維持したまま観測の役割が既使用に変わることを確認した。受取側だけをマウントした固定Dockerで公開CLIを実行し、予測と実入力のCSVが元の受取実行と同じSHAで、予測は別算術の値にも一致した。 [独立計算](../results/foundation-next-20261128/audit-reuse-verified/verification.json) · [現行の送付元なしの照合](../results/foundation-publication-20261128/isolated-recipient/verification.json)
- NOAAは保存した代表の比較から、既露出の同地点の外部302行を再監査した。全精度式と元観測から独立に求めたRMSEはlinear 1.227421 K、PySR 1.199500 K、ParFam 1.210048 K。絶対基準3 Kは成立し、相対基準0.1 Kは探索2式とも届かなかった。元の固定比較・保存監査から再発行した形式15でも、絶対・相対の表と同じ観測による予測差の点表を照合した。 [独立計算と観測の役割](../results/foundation-next-20261128/noaa-external/independent-verification.json) · [通常の監査発行](../results/foundation-publication-20261128/noaa-current/report.html)
- 発行・組版・受渡しの関連125件を実行した。形式15へ切替後、図のCSVと条件、発行中断、保存後の再読込・再利用、EIVの狭い交差、固定監査を含む23件を再実行し、全件が通過した。 [関連125件](../results/foundation-publication-20261128/final-tests.xml) · [形式切替後の23件](../results/foundation-publication-20261128/current-regressions.xml)

## 独立レビュー後の改良の確認

固定Dockerの検証は、各実行時に読み取り専用としたソースから行った。次の実行には重複がある。

- 観測準備、固定分割、出典、監査の回帰106件と重点38件、外部監査・校正4件が通過した。Finalの域外値を含む通常入力と後受領の両方で、事前の点検と代表固定を通し、明示監査でだけ値を受理・拒否した。splitを読んだ直後に原票を差し替える対照では使用した行と指紋が同じ取得版に一致した。宣言した層と比較重みは元CSV移動後も使えた。
- 数値側の関連74件と、後続のEIV12件・独立対照6件が通過した。巨大残差のあるEIVで解析解 `a=2` を得た。より良い可行点で反証された基準fitに依存する区間を未確定にし、保存回答、再読込、通常CSVの理由を照合した。線形EIVでTrain 8、16、32、64行に対する予測処理の行数は72、144、288、576。高精度な追加測定、係数rankと目的量、P90の境界も独立計算と照合した。一般の活性境界での大域的識別や区間は個別の仮定を要する。
- 受渡し関連23件・基準fit数量2件と、launcherと再開の関連9件が通過した。cm→mと℃→Kの元経路・方向、校正済み区間と追加比較を一緒に持ち出すCLI、拡張の登録中断と再試行を確認した。計算一式を移設した再開は同じ比較SHAを使用した。外部ルートの引数とマウントは模擬transportを用いた。
- 固定classicの実native 22件、固定E2E資産で実native 2件が通過した。PySR、ParFam、TorchSISSO、PhySO、E2Eの実応答経路を確認した。この範囲は各手法の接続と実施の検証である。
- 三つの固定比較でmean・linearに絞った採点経路を再実行した。refractionは真式から計算した1,000行、合成ケースは固定参照120行・140行に対し、元行IDと参照値からRMSEを独立に再計算した。結果は既露出の固定データ上での基準比較である。 [独立計算](../results/foundation-use-20261128/baseline-current/verification.json)
- NOAAの標準設定から通常launcherで探索と比較を実行し、既露出の外部302行を再監査した。原CSVと全精度式による独立RMSEはlinear 1.227421 K、PySR 1.199500 K、ParFam 1.210048 K。三つとも上限3 Kを満たした。指定領域302行で改善は0.0279204 K、0.0173731 Kとなり、0.1 Kに届かなかった。94静的図を発行し、監査CSVの行数と両閾値を照合した。 [監査HTML](../results/foundation-use-20261128/official/noaa/score/output/report.html) · [独立計算](../results/foundation-use-20261128/official/noaa/independent-verification.json)
- NIST Chwirut2の通常入口で、公式54行と2開始点を再実行した。両方agreementで、認証RSSへの相対誤差は約6.11×10⁻¹²だった。 [NISTのレポート](../results/foundation-use-20261128/nist/calculation/results.report/report.html) · [保存した数値](../results/foundation-use-20261128/nist/calculation/results.json)
- 試行の共有はrefractionの固定Train 8,000行とSelection 1,000行で確認した。4seedの子準備は同じTrain・Selection配列を参照し、子側の観測索引は1件だった。最終成果物は4seedと固定観測の対応を保存した。この試行は共有の確認を目的とし、探索は起動していない。 [共有配列の照合](../results/foundation-use-20261128/stability-sharing-evidence.json)
- 共同fitと対応付き数量差を、固定coreの通常入口から持出し、別Studyで再実行した。不等長群の重みを元の依頼に保持し、変更を明示した結果を独立最小二乗に照合した。数量差、EIVの内点と端点、図の字形を含む関連13件と、独立参照の集計・領域を含む9件が通過した。 [共同fit](../results/foundation-use-20261128/final/group/result/report.html) · [対応付き数量差](../results/foundation-use-20261128/final/paired/result/report.html) · [関連13件](../results/foundation-use-20261128/final/affected.xml) · [採点と集計9件](../results/foundation-use-20261128/final/benchmark-checks.xml)
- refractionの公式設定は固定比較後の通常発行でNodeのヒープ上限に達した。字形取得を分割し、比較SHAを維持した `resume` で通常HTMLと94静的図を発行した。探索からの輸出は240候補、比較には派生状態を含む378対象と5代表がある。索引の1,706ファイルを照合し、同じHTMLをネットワーク無効のヘッドレスブラウザーで開いた。固定代表のFinal 1,000行ではPySRが真式参照と数値一致した。保存した数学判定は元係数の完全な可行条件が未確認のため同値未確定である。 [最初の実行](../results/foundation-use-20261128/official/refraction/explore.log) · [通常発行](../results/foundation-use-20261128/official/refraction/calculation/outputs/report.html) · [真式との比較](../results/foundation-use-20261128/final/official/refraction/score/reference_metrics.csv) · [独立照合](../results/foundation-use-20261128/final/official/refraction/independent-verification.json) · [ブラウザー初期表示](../results/foundation-use-20261128/final/official/refraction/offline-browser.json)
- nonlinear_noisy_oodの公式設定を再実行した。固定Finalの既露出120行に対するノイズなし参照RMSEはPySRが0.04962、ParFamが0.08253。外挿60行ではそれぞれ0.06945、0.11567で、同じ観測に対する内挿と外挿を分けた。元入力列から参照式を独立計算して照合した。 [観測監査](../results/foundation-use-20261128/final/official/nonlinear_noisy_ood/score/output/report.html) · [独立照合](../results/foundation-use-20261128/final/official/nonlinear_noisy_ood/independent-verification.json)
- dimensional_sparseは固定E2E profileのソース照合と一時的なホストのビルドファイルロックを解消後、同じ設定で5手法をすべて再実行した。既露出140行のノイズなし参照RMSEはPySR 0.01125、ParFam 0.67923、TorchSISSO 0.00439、E2E 1.61671、PhySO 0.00469 m。各式の値は元入力と独立な参照計算を行IDで照合した。 [実行結果](../results/foundation-use-20261128/final/official/dimensional-complete/calculation/discovery_results.csv) · [参照の採点表](../results/foundation-use-20261128/final/official/dimensional-complete/score/reference_metrics.csv) · [独立照合](../results/foundation-use-20261128/final/official/dimensional-complete/independent-verification.json)
- Yachtは通常の基準比較設定でmean・linear・dictionaryを再実行し、固定70行を監査した。Langmuirは公式設定を再実行し、固定3行に対する4代表の誤差を得た。TorchSISSOのnative実行は完了し、単位検証等を通る実行式がなかった。用途適格性と混同せず、未採点を含めた。NOAAほかとともに6比較の実行・監査を共通集計で読み直した。 [Yacht](../results/foundation-use-20261128/final/official/yacht-baseline/score/output/report.html) · [Langmuir](../results/foundation-use-20261128/final/official/langmuir/score/output/report.html) · [共通集計](../results/foundation-use-20261128/final/official/combined/summary.json)
- 別seedの公開区間例は、固定採用条件を満たし、通常HTML、元計算とCLIによる再利用を発行した。EIVの区間と校正済みの将来予測区間は別の判定として扱う。 [公開区間例](../results/foundation-use-20261128/final/interval/outputs/report.html) · [保存した計算](../results/foundation-use-20261128/final/interval/calculation/summary.json)
- 最終コードの固定coreでは、既知共分散EIV全体と、共同fit、対応付き数量差、独立参照の採点・集計、図の字形の選択範囲で62件が通過した。近い閾値交差を探索する変更後、`a²−1` の曲線あり・なしと局所範囲の対照が同じ解析端点になった。変更後の固定core・classic・E2E profileのソース照合も成功した。 [関連62件](../results/foundation-use-20261128/final/final-core.xml) · [classic実行](../results/foundation-use-20261128/final/final-classic-execution/container_execution.json) · [E2E実行](../results/foundation-use-20261128/final/final-e2e-execution/container_execution.json)

## 横断改修の確認

公開入口の反例を、同じ問いの対照と一緒に固定profileで実行した。現行の操作と保存形式は[利用者マニュアル](user_manual.md)と[開発者仕様書](developer_spec.md)に示す。

- 二つの式の値が一致しても同名数量の指定点が異なると差を保留した。異なる単位で同じ物理点を指定した場合は両方の元値・回答参照と換算差を保存した。対応を宣言しない異構造の同名係数は対再標本化と測定設計の開始前に拒否した。
- 共有傾きと二群の切片の対照はsoft罰則があっても観測rank 2。Train上の可行な代表値を保持し、群別の実行用Predictionを保留した。元ASTのFloat相殺、群別と試行別のtarget支持、元hard条件付き非線形EIVの端点をそれぞれ照合した。 [固定coreの関連18件](../results/analysis-redesign-20261128/fit/verified.xml)
- 一般の反復観測とGaussian EIVで、36行を6サイトと数える90%校正は必要な7位に届かず、9群・`alpha=0.7` の順位は3となった。既知サイトのFinalを記述監査とし、無効行を保存した。監査の集計だけを変えた結果は通常の発行と持出しで拒否した。公開例のseed 613873では40群で校正順位37、半幅0.013339299113889813 m、被覆119/120行・39/40群を元の校正表・監査表と凍結式から独立に再計算した。 [公開例](../results/horizontal-rework/interval-latest/report.html) · [独立計算](../results/horizontal-rework/interval-latest/independent-verification.json)
- 共同fitの例は共有傾き2、群別切片2.25・7.5・12 mを元観測から独立に照合した。受取側で同じ要求を再fitし、群001の新入力200 cmの予測は6250 mm、他群・未知群の2行は理由付きの無効になった。別コンテナではソースをマウントせず、wheelからパッケージと単体式を読み、全行が一致した。 [共同fitの公開例](../results/horizontal-rework/group-latest/result/report.html) · [独立計算](../results/horizontal-rework/group-latest/independent-verification.json) · [wheel受取](../results/horizontal-rework/isolated-wheel-final/verification.json)
- 二式の数量差は18行・6群から24回を対再標本化し、`x=2` の差0.8833333と80%区間[0.8255556, 0.9411111]を、各群の観測から独立に計算した。元の順序を受取側で再実行して全試行と端点が一致した。20試行・70%では第3位と第17位を用い、旧第4位に書き換えた反復測定の区間は再読込で拒否した。 [数量差の公開例](../results/horizontal-rework/paired-final/result/report.html) · [独立計算](../results/horizontal-rework/paired-final/independent-verification.json)
- NIST Chwirut2は公式54行と二つの開始点から再実行した。認証RSSとの差は相対6.11×10⁻¹²以下で、認証曲線との相対L2差は9.50×10⁻¹⁰以下だった。 [NISTレポート](../results/horizontal-rework/nist-final/results.report/report.html) · [元資料による独立計算](../results/horizontal-rework/nist-final/independent-verification.json)
- NOAAの既露出外部302行では、RMSEはlinear 1.227421 K、PySR 1.199500 K、ParFam 1.210048 K。絶対3 Kを3式が満たし、探索式の改善幅は0.02792 K・0.01737 Kで、相対0.1 Kに届かなかった。元観測と全精度式から再計算し、対比較906点、移設後のCSV、式の内容と参照、図94ファイルと集計を照合した。 [外部監査](../results/horizontal-rework/noaa-final/audit/output/report.html) · [独立計算と発行照合](../results/horizontal-rework/noaa-final/independent-verification.json)
- NOAAのlinear再fitでStudyから展開した配列は201件・481,063バイトから6件・84,552バイト、外部監査は201件から0件になった。全配列を先に展開する対照と比べ、再fitのJSONとTrain 364行の予測、外部監査の31配列と指標が一致した。この測定はアーカイブの展開量を対象とし、指紋照合と外部表の読込を含まない。 [計測値](../results/horizontal-rework/efficiency/summary.json)
- 固定TorchSISSO 15件、PhySO 10件、E2E 4件はnative実行と凍結再読込を確認した。PhySOの2 epoch実験は公開接続を検証するもので、探索性能を推定する試行ではない。 [実行条件と試験一覧](../results/horizontal-rework/native-extra/verification.json)
- 固定LikelihoodProfiler/CICOの8例をcheckoutと一致するインストール済みパッケージで実行した。局所区間、宣言可行集合に対する区間、初期値0、係数boundの端点を解析解・独立な境界と照合した。狭い走査範囲と実行予算の負の対照も確認した。 [実行条件と各回答](../results/horizontal-rework/cico-verified/acceptance/verification.json)
- ブラウザー実行では自己完結HTMLの28項目と共有図レンダラーの23項目を確認した。 [スクリプト結果](../results/horizontal-rework/js-verification.log)
- 広域coreは3分割で2,193件を実行し、2,179件成功、10件skipだった。保存した数学回答から発行先依存の重複パスを外し、二つのfixtureを現在の所有参照へ更新した。payload更新を横断した1件と合わせ、4件を最終状態で再実行して成功した。比較・数量・監査91件、単位・監査・持出し12件、持出し・共同fit・校正の公開経路45件が最終確認で通過した。一部の試験は複数範囲に含まれる。 [最終確認91件](../results/horizontal-rework/final-focused.xml) · [最終確認12件](../results/horizontal-rework/unit-final.xml) · [公開経路45件](../results/horizontal-rework/public-final-focused.xml)

この文書は、何を実行し、どの条件で何を確認できたかを記録する。採用仕様は[開発者仕様書](developer_spec.md)、読解と操作は[ユーザーマニュアル](user_manual.md)、ケースの評価用途と露出履歴は[ベンチマーク入力](../data/README.md)を参照する。同じパッケージ版でも実行payloadの同一性は各記録のSHA256で照合する。記載の `results/` と `build/` はcheckoutルートからのローカルパスで、source exportには含まれない。

## 最終レビューの反例と公開経路の再検証

2026年11月28日。元の条件を持つ固定式の再fit、区間の観測受理、保存回答の発行を確認した。対応範囲と引継ぎは[変更記録](analysis_design.md#最終レビューで見つかった条件と保存経路の改修)を参照する。

- 公開共同fit例では、元の `f(100 cm, 0) = 2000 mm` から求めた共有傾き2と、12 Train行の独立計算で得た各群係数2.25・7.5・12 mを照合した。受取用の既知群 `001` では6250 mm、別群2行は理由付き無効となった。公開HTML・TXT・条件CSVは、元宣言と実際に係数fitへ使った条件を同じ3群の式に対応させた。別の公開SDK試験では、運用域外の元条件 `f(0)=0`、単位変更、二重受渡し、矛盾hard、softとfilter、対再標本化、および非線形EIVと解析解によるプロファイル端点を確認した。 [共同fitの通常成果物](../results/final-review-rework/verified/group/result/report.html) · [数値と出力の照合](../results/final-review-rework/verified/group/independent-verification.json) · [条件付きfitの試験](../results/final-review-rework/fit/public-refits.log)
- 区間の固定例から、検査対象と独立に40校正群の37位、半幅0.00907366546985422 m、監査113/120行と33/40群を照合した。共用台帳に同じ観測の利用があった実行では採用保留となり、Finalを開かずに区間と監査を発行した。別seedの観測で実行すると校正による採用条件が成立し、区間は半幅0.010000383133073498 m、別監査112/120行と32/40群だった。対象外の9 m、非数値、必要順位に足りない群数、意図的に変えた順位・半幅・元観測受理条件、欠けた履歴を確認した。同じ出力先への二つの監査は一件だけ公開し、後続の拒否でもSHA256は不変だった。 [既露出の例](../results/final-review-rework/verified/interval-repeat/report.html) · [別seedの独立照合](../results/final-review-rework/verified/interval-new/independent-verification.json) · [受理と競合の検証](../results/final-review-rework/interval/independent_checks.json)
- NOAAの固定3手法を通常launcherで再実行した。既露出2026年の外部302行を公開式から別計算したRMSEはlinear 1.227421 K、PySR 1.199500 K、ParFam 1.210048 Kだった。上限3 Kは3式とも満たした。絶対基準と別に、探索2式の改善は0.1 Kの下限に届かなかった。固定ペアの906点、94静的画像とその図表参照、監査前後の比較SHA、通常再発行の4表と集計を照合した。 [通常監査](../results/final-review-rework/verified/noaa-current/audit/output/report.html) · [独立照合](../results/final-review-rework/verified/noaa-current/independent-verification.json) · [集計](../results/final-review-rework/verified/noaa-current/collected/summary.json)
- NIST Chwirut2は原文54行と公式の二つの開始点で実行した。認証式に対する予測相対L2誤差は9.496×10⁻¹⁰と3.676×10⁻¹⁰、認証RSSへの相対誤差は両方約6.11×10⁻¹²だった。規定の1×10⁻⁶以内で、無制約の共通fitを照合した。 [NISTの係数と図](../results/final-review-rework/verified/nist-current/results.report/report.html) · [独立照合](../results/final-review-rework/verified/nist-current/independent-verification.json)
- NOAAの同一Study 23候補で、両経路の全保存ファイルと出典を照合し、各5回の予熱後中央値を比較した。全展開は201配列・481,063 byte、選択読込は0配列だった。論理読込は3,111,633から2,394,833 byte、経過時間は0.102から0.065秒だった。キャッシュ済みの1例で、ピークRSS差は確認できなかった。NPZ全体のハッシュは維持している。 [測定結果](../results/final-review-rework/verified/noaa/study-read.json)
- 同名の数量を異なる単位で定義すると比較不可になり、左右の元点、基準fit、端点は各側の単位で通常HTML・CSV・TXTに残った。追加の回帰では未回答、保存参照の挿替え拒否、同条件の数量比較を確認した。公開の対再標本化と既知誤差測定例を実行し、比較・プロファイル・測定設計を発行した。 [数量と単位の回帰69件](../results/final-review-rework/answers/answer-units.xml) · [二式の数量差](../results/final-review-rework/verified/paired/result/report.html) · [測定の実行一覧](../results/final-review-rework/verified/measurement/example.json)
- 別環境にwheelを導入し、観測元ディレクトリと送信元台帳をマウントせずに、区間packageと単体3ファイルの両方から120行を計算した。両者の全予測CSVは送信側SDKの出力とバイト一致した。実使用の入力は `sample_id` と `length_cm` だった。 [受取側の照合](../results/final-review-rework/verified/wheel-receive-verification.json)
- 固定 `core` の通常回帰は全156テストファイルを4分割し、旧診断文に依存した観測変換試験は元行・単位・拒否理由を照合する形へ更新して再実行した。Nodeでオフライン読解28件と共有描画23件を確認した。配布用sourceとwheelはランタイム137ファイルの内容・指紋で照合した。 [全体回帰の内訳](../results/final-review-rework/core/summary.json) · [観測の再確認](../results/final-review-rework/core/observation-recheck.xml) · [配布の照合](../results/final-review-rework/verified/source-and-wheel.json)

## 旧互換撤去後の現行実行

2026年11月28日。固定 `core`・`classic` の現行処理で必要なベンチマークを元入力から実行した。廃止対象と保持した責務は[変更記録](analysis_design.md#2026年11月28日の互換経路と生成物の整理)に示す。

- Yachtの元ZIPから観測308行・22群と固定分割を再生成し、表・分割・メタデータを保管物にバイト照合した。通常launcherでmean・linear・dictionaryを実行し、元の観測と公開全精度式から、Selectionの13候補・12適格候補・群内Pareto 11点、固定3ペアと既露出Final 70行を照合した。独立計算のFinal RMSEは14.197353、8.294608、1.653347だった。同じ監査を `outputs --audit` で発行した結果、監査指標・式・ペア点CSVはバイト一致した。 [固定入力](../results/cleanup-current-20261128/benchmarks/yacht/raw-input/yacht/metadata.json) · [監査HTML](../results/cleanup-current-20261128/benchmarks/yacht/final/output/report.html) · [独立照合](../results/cleanup-current-20261128/benchmarks/yacht/independent-verification.json)
- NOAAの固定3手法を通常launcherで実行し、既露出外部302行の独立RMSEをlinear 1.227421 K、PySR 1.199500 K、ParFam 1.210048 Kと照合した。全式が上限3 Kを満たし、探索2式の改善幅は0.1 Kに届かなかった。公開式と元観測から906点のペア差を再計算し、監査前後の比較SHA、再発行の3表、発行された94静的画像の保存ハッシュを照合した。 [外部監査](../results/cleanup-current-20261128/benchmarks/noaa-launch/audit/output/report.html) · [集計](../results/cleanup-current-20261128/benchmarks/noaa-launch/collected/summary.json) · [独立照合](../results/cleanup-current-20261128/benchmarks/noaa-launch/independent-verification.json)
- NIST Chwirut2は原文54行を公式の二つの初期値からfitした。認証式への予測相対L2誤差は9.496×10⁻¹⁰と3.676×10⁻¹⁰、認証RSSへの相対誤差は両方約6.11×10⁻¹²で、規定の1×10⁻⁶以内だった。独立式による保存予測と4図216点も照合した。公開6設定は全て `validate` が終了0だった。 [NISTの図と係数](../results/cleanup-current-20261128/benchmarks/nist/results.report/report.html) · [NISTの独立照合](../results/cleanup-current-20261128/benchmarks/nist/independent-verification.json) · [公開入力の確認](../results/cleanup-current-20261128/benchmarks/input-validation.json)
- 公開SDKの基本・単位・既知外枠の例を実行し、Selectionの20・18・24行で予測値を独立計算に照合した。最終の追加解析workerでは、通常launcherから基本例の `--interpretation` を実行して固定3式の保存回答を発行した。本体と教材拡張をwheelとして別環境に導入し、凍結式を0.5・1.1・1.5で評価して、指定点・単位と予測値2.1・無効・4.9を成果物に保存した。登録した実装の指紋とworkerの実行元が一致し、関連17件、独立再実行7件が通過した。 [3例の照合](../results/cleanup-retirement-20261128-portable/independent-sdk-verification.json) · [追加解析付きの基本例](../results/cleanup-current-20261128/basic-final/report.html) · [wheelからの実行](../results/cleanup-retirement-20261128-portable/evaluator-registry-installed/installed-verification.json) · [関連回帰](../results/cleanup-retirement-20261128-portable/evaluator-registry-tests.xml)
- 固定E2Eの実探索2件で、公開fixtureのhard要求と元の有理guardを照合した。公式の小入力をprepare→discover→summarize→compare→publishで通し、Selectionでの候補の独立評価、単位適格が未確定な式の代表保留、Final未使用を確認した。 [実探索](../results/retirement-current/source-cleanup-native-e2e.xml) · [小入力の独立照合](../results/retirement-current/transport-core/transport-verification.json)
- 最終ソースの公式exportとwheelを作り、実行137ファイルのバイトとSHA256を照合した。撤去した表示設定専用試験、解析拡張例、旧集計コードなどが配布に入らないことを確認した。 [配布照合](../results/cleanup-current-20261128/source-and-wheel.json)
- 固定coreの通常回帰4分割で2,158件通過、10件skip、228件選択外。別途1件は、基本例から廃止した専用サマリーを読む実行中の旧テストで失敗した。共通の比較と発行記録を読むテストへ移した後に再実行して通過した。Nodeのオフライン読解28件と図の共有描画23件も通過した。 [全体回帰の実行範囲](../results/cleanup-current-20261128/full-core/source.json) · [旧参照を移した試験](../results/cleanup-current-20261128/basic-canonical-output.xml)

## 再設計の公開経路の確認

2026年11月28日。現行の実装確認を固定 `core`・`classic` とオフラインのHTMLで行った。統合状態の範囲は[変更記録](analysis_design.md#2026年11月28日の再設計の実装)を参照する。

- 同じ観測・分割で `linear` をseed 42、ridge 0と1で別実行し、両方を一つのStudyへ持ち込んだ。探索実行別の代表・固定ペア・Finalのscored IDsを照合した。対照指定が手法とseedだけでは曖昧な状態を残し、保存した実行IDを指定すると意図した対照に固定できた。 [公開経路の回帰](../tests/test_saved_comparison.py#L26)
- 固定 `classic` のPySR 2.7.2で、明示target域のみの目的とsoft応答を追加した目的のdomain点を照合した。二つの候補のJulia目的値を独立計算し、域内のsoft罰則は有限、域外候補は `Inf`。同じ公開入力の組成EIV例では、元測定を投影した通常探索が開始されず、明示EIVの潜在点・係数は独立の白色化最小二乗と一致した。 [Julia目的の試験](../tests/test_pysr_search_constraints.py#L76) · [組成測定の試験](../tests/test_eiv.py#L763)
- `examples/comparison_risk.py --fit-demo` を実行し、100行が0の群と1行が10の群で、行等重みと群等重みの定数をそれぞれ `10/101` と `5` に照合した。比較側は行等重みのまま。 [値と保存fit](../results/analysis-redesign-20261128/fit-risk-verified/fit-reading.json)
- 観測の識別子を宣言した公開の区間例では、独立の校正40群の37位と半幅0.00907366546985422 mを別計算で照合した。別監査40群のうち33群が同時に被覆された。観測の元台帳がない受取側で、逆順にした実監査120行・40群の独立性は未成立、別の24行・8群は宣言範囲で支持と確認した。同梱した元校正と式はバイト一致した。 [通常HTML](../results/analysis-redesign-20261128/interval-final/report.html) · [独立計算](../results/analysis-redesign-20261128/interval-final/independent-interval-verification.json) · [受取側の監査](../results/analysis-redesign-20261128/interval-final-receive/verification.json)
- 公開CLIで経路と閉区間の個別回答を比較・採用・持出しへ通した。穴のない式は両方が成立し、区間内に穴のある式は同じ有限経路上で実行できても閉区間の問いで反証され、採用を保留した。通常成果物と持出しで用途判断の回答IDを照合した。採用式のFinal 12行は独立計算とRMSE 0で一致し、別台帳で同じFinalを監査すると同梱された実監査の履歴によって事後監査になった。観測なしの `x+z=1` の例は全域値[1,1]、固定点数量1、連成条件を通常CSVへ保存した。 [閉区間と採用](../results/analysis-redesign-20261128/answers/public-final-receipt/usual-final/report.html) · [受取側の照合](../results/analysis-redesign-20261128/answers/public-final-receipt/receive/receiver-verification.json) · [連成条件の成果物](../results/analysis-redesign-20261128/answers/public-verified/affine-output/report.html)
- 入力誤差の公開例が基準fit・区間・測定計画を形式14で発行した。別の数量差例では同じ独立群の24抽出で二式を再fitし、 `x=2` の左と右の差は0.88333330、80%パーセンタイル区間は[0.82555556,0.94111111]だった。別コンテナの同梱式のCLI予測を各基準fit値と照合した。 [測定誤差例](../results/root-rework-20261128/eiv-example/known-covariance-current/example.json) · [数量差と二式の持出し](../results/root-rework-20261128/eiv-example/paired-quantity-verified/result/report.html)
- 共同fitの例では同じ傾きと実験別切片を既存のTrain群で求めた。固定 `core` で行等重みと群等重みの係数を独立のブロック設計行列による最小二乗と照合した。同梱した実験002用の式をネットワークなしの別コンテナへ渡し、 `x=2, 実験002` は約9、別ラベルと空欄は無効と確認した。 [共同fitと持出しのHTML](../results/root-rework-20261128/eiv-example/group-fit-current/result/report.html)
- 大容量の機構例では、535万個の合成Floatを含む103,091,794 byteの根拠を26ブロックへ保存した。CSV、TXT、自己完結HTMLもそれぞれ100 MBを超えて発行できた。保存値の生バイト照合、破損ブロックを含む全体読込の拒否、別の根拠と選択式の読込を確認した。 [大容量の照合](../results/analysis-redesign-20261128/large-evidence-verification.json)
- Nodeの通常読解28件と共有描画23件が通過した。読解では未参照の圧縮済み根拠が初回に展開されず、同じ根拠への並行参照が一度の展開を共有し、破損が当該根拠に表示されることを確認した。Chromeのfile URLでも行等重み例の主回答を確認した。 [オフライン確認](../tests/verify_report_runtime.cjs)
- 通常launcherでNOAAの三手法を実行し、固定比較から既露出の外部302行を監査した。全精度の公開式と元観測による独立RMSEはlinear 1.227421 K、PySR 1.199500 K、ParFam 1.210048 K。全式が3 Kの上限を満たし、両探索式のlinearからの改善幅は要求0.1 Kに届かなかった。同じ監査で `collect` と持出しを実行した。別コンテナでは3式の監査履歴を読み戻し、3式×3行で持出しと単体式が一致し、独立計算との差は7×10⁻¹⁴ K以内だった。 [独立計算](../results/analysis-redesign-20261128/noaa-final/independent-current.json) · [通常監査](../results/analysis-redesign-20261128/noaa-final/external-current/output/report.html) · [集計](../results/analysis-redesign-20261128/noaa-final/collect-current/summary.json) · [持出しの照合](../results/analysis-redesign-20261128/noaa-final/receive-verified/verification.json)
- NIST Chwirut2の54行、公式の二つの初期値、指定の式を固定 `core` の共通fitに渡した。認証予測に対する相対L2誤差は両方9.5×10⁻¹⁰以下、認証RSSに対する相対誤差は両方6.2×10⁻¹²未満で、事前基準の1×10⁻⁶を満たした。これは指定式の係数推定の数値確認である。
- 固定classicのPySRでも群等重みを実際に探索・定数最適化へ渡した。100行対1行の合成例で、独立解5の観測に対する保存代表のSelection RMSEは約1.2×10⁻⁹。Juliaの目的関数を直接呼ぶ試験でも、5の目的値が行等重み解10/101より小さいことを確認した。 [native探索と保存値](../results/analysis-redesign-20261128/pysr-group-fit/evidence.json)
- 観測の持出し履歴を点検する前に固定 `core` で全体回帰を4分割し、2,180件通過、10件skip、228件を試験の選択条件で除外した。その後、式・回答・図表180件、最終ソースの観測・比較・配布83件と、持出し・採用・監査52件が関連回帰で通過した。 [全体回帰の対象](../results/analysis-redesign-20261128/final-core/source.json) · [終了値](../results/analysis-redesign-20261128/final-core/exits.json) · [式と出力](../results/analysis-redesign-20261128/final-report-projection.xml) · [観測と比較](../results/analysis-redesign-20261128/final-observation.xml) · [持出しと監査](../results/analysis-redesign-20261128/final-handoff.xml)
- 公式のsource exportと、そこから組み立てたwheelでランタイム138ファイルとSHA256を照合した。内部配布の14試験が通過した。固定 `core` と `classic` を `--build` で更新し、同じ実行payloadが起動前の照合を通った。 [配布の実行記録](../results/analysis-redesign-20261128/distribution-source-wheel.txt) · [core](../results/analysis-redesign-20261128/core-release-runtime/container_execution.json) · [classic](../results/analysis-redesign-20261128/classic-release-runtime/container_execution.json)

## 汎用比較と実行範囲の確認

2026年11月27日。統合済みpayload `d00bb5fa` の固定core/classicで、通常のNOAA、明示した解釈を含むFinal後受領、測定誤差付きの公開例、再読込を実行した。

- NOAAの固定Train、Selection、seed、探索予算からlinear・PySR・ParFamの代表を再生成した。標準の `--compare` では追加解釈workerを起動せず、比較と発行をそれぞれ記録した。既露出の外部302行で全式が絶対RMSE上限3 Kを満たし、linearからの改善0.027920 Kと0.017373 Kは要求0.1 Kを下回った。保存判定と、前回の独立計算との一致を確認した。 [照合結果](../results/general-analysis-20261127/noaa-verification.json)
- そのNOAAを現行の持出し形式13で発行し、完全な受渡し検査を実行した。別のネットワークなしの環境では、式ごとにmanifestと実行対象1ファイルを置いて `predict --subject` を実行した。3式×3行の値が独立計算と一致し、実使用列と対象ファイルの検証範囲が残った。同じNOAAの比較・監査から発行した301ファイルの成果物を使った別計測では、予測器を構築する選択読込の中央値が0.407秒から0.007秒に減った。同じコンテナで各7回の予熱済み計測を行い、全レポートは約7.96 MBのまま保持した。 [選択実行の照合](../results/general-analysis-20261127/receive/verification.json)
- Final後受領の合成例は、12 Train・6 Selection・6 Final行を固定した。Finalの入力だけを準備して `--compare --interpretation` を完了し、その後に受領した逆順CSVを `--final-labels` で監査した。全6行のID、元target単位mm、凍結係数を使った独立RMSE 1.3000×10⁻⁹ m、ラベル指紋を照合した。別準備で順序とファイル名を変えた同じラベルは回帰試験で初回扱いから降格した。NOAAの外部監査と同じ `collect` に渡し、区画とラベル出典が集計に残ることを確認した。 [通常監査HTML](../results/general-analysis-20261127/deferred-audit/output/report.html) [元行と独立計算の照合](../results/general-analysis-20261127/deferred-verification.json) [集計](../results/general-analysis-20261127/collect/summary.json)
- 公開の測定誤差例では、測定候補の6行に対してTrain基準fitを2件だけ保存した。各候補の予測、情報行列、対立式の再fitによる目的値増分を同一入力の先行実行と照合した。 [測定設計の出力](../results/general-analysis-20261127/measurement/design-output/report.html) [照合結果](../results/general-analysis-20261127/measurement-verification.json)
- 数式と条件の回帰では、mとkmの元単位を保った式比較、厳密なアフィン共同領域、有限hard等式、オーバーフローと実数同値が併存する例を確認した。温度の公開座標を再入力すると元の作業点へ厳密に戻らない場合に、近似座標と理由が残ることも確認した。固定E2Eの公式model1では、正規化が恒等となる16 Train行、`add/mul`、元AST上限1の探索で一葉の式を受理し、保存式との数値一致を確認した。固定classicのPySRでは元変数制限をアフィンchartで伝え、24 Train行の同じ照合点を4候補が共有した。これらは機構確認で、手法の科学的性能の比較とは区別する。 [式と条件の試験](../tests/test_formula_conditions.py) [E2Eの試験](../tests/test_e2e.py) [native入力の試験](../tests/test_native_input_columns.py)
- 固定coreの全体回帰4分割では、2146件成功、10件skip、16件は旧fixtureや新しい試験入力の前提で失敗した。保存比較の構造、adapterの事前拒否、温度role、launcherの発行工程を反映して関連ファイルを再実行した。重複を除く確認は2162件成功、10件skip。Nodeのオフライン読解27件と共有描画23件が成功した。 [集計と失敗項目の再確認範囲](../results/general-analysis-20261127/verification.json)

## 条件と用途判断の保存経路の再検証

2026年11月27日。固定プロファイルのpayload `889592d4` で改修後の保存経路を新規実行した。持込み式のhard宣言の保存を修正した `2b8eb181` で、NOAAの標準探索・監査・受渡しとPySRの目的関数を再実行した。改修前に再現した問題と設計判断は[改修案](analysis_product_design.md#条件と保存回答を共通化する改修案)に記録した。

- NOAAの標準設定、探索予算、固定分割、seed 43を使い、Train 364行とSelection 365行でlinear・PySR・ParFamの代表を固定した。2026年の既露出外部観測302行を固定代表で監査し、全302行が指定領域に入った。元観測と保存した式・係数による独立計算で、RMSEは1.227421 K、1.199500 K、1.210048 Kだった。3式が絶対上限3 Kを満たし、linearに対するPySRとParFamの改善幅0.027920 K、0.017373 Kは、どちらも最小改善0.1 Kに届かなかった。監査値、対象・対照ID、領域の観測ID、公開単位と計算単位、二つの判定を通常のHTML・CSV・TXTと受渡し成果物で照合した。個別表示をlinearに絞った受渡しでも3式分の監査根拠が維持された。 [探索記録](../results/condition-repair-20261127/final-confirmation/noaa/calculation/container_execution.json) [監査記録](../results/condition-repair-20261127/final-confirmation/noaa-audit-execution/container_execution.json) [通常の監査HTML](../results/condition-repair-20261127/final-confirmation/noaa-audit/output/report.html) [独立照合](../results/condition-repair-20261127/final-confirmation/noaa-independent.json)
- NOAAの受渡し成果物と新入力だけをネットワークなしの固定 `core` に渡した。3式それぞれで `predict --subject` を実行し、3行の値を独立計算と照合した。IDと実使用入力2列が残り、付加した未使用列は保存されなかった。 [受渡しHTML](../results/condition-repair-20261127/final-confirmation/noaa-package/report.html) [受取後の照合](../results/condition-repair-20261127/final-confirmation/noaa-receiving/verification.json)
- 公開の `examples/formula.py` を実行し、持ち出した元式と比較式を同じ3行で計算した。元式の結果は `1, 無効, 3`、比較式は `1, 2, 3` だった。陰関係の残差は、観測targetと単位、値が有効な行、無効行とその理由を、投影式の有無の両方についてCLIと受渡し試験で確認した。 [式のみの実行記録](../results/condition-repair-20261127/formula-execution/container_execution.json) [元のguardを保持した計算](../results/condition-repair-20261127/formula/new-input-original/predictions.csv) [関連試験11件](../results/condition-repair-20261127/boundaries-verified/tests.xml)
- 固定 `classic` のJulia目的関数を実行した5件で、応答のhard/softによる目的値の差、hardなtarget域と両立しない希望範囲に対する有限soft罰則、元条件の明示許容幅を確認した。 [native実行記録](../results/condition-repair-20261127/final-confirmation/native/container_execution.json) [JUnit](../results/condition-repair-20261127/final-confirmation/native/tests.xml)
- 公開の `examples/prediction_intervals.py` を再実行した。合成観測の40群で校正し、別の40群・120行の監査CSVから被覆を再計算した。行被覆は113/120、群同時被覆は33/40で、保存した集計と一致した。受渡し後のSDKとCLIの値、列順を変えたCSV、監査の観測利用記録も確認した。Nodeのオフライン読解27件、共有描画23件が通過した。 [実行記録](../results/condition-repair-20261127/interval-example-execution/container_execution.json) [監査HTML](../results/condition-repair-20261127/interval-example/report.html) [観測行と区間](../results/condition-repair-20261127/interval-example/tables/interval_audit_points.csv)
- 合成反復測定の `examples/measurement_errors.py` を固定 `equation-evidence` で実行した。既知共分散を仮定した潜在二次式の例で、区間回答の基準fitの同梱係数 `a` が基準点値1.991883と一致した。受理済み端点1.955712と2.029088の尤度差、信頼水準80%、基準fitのhashを照合した。 [実行記録](../results/condition-repair-20261127/measurement-verified-execution/container_execution.json) [数量区間と基準fitの受渡し](../results/condition-repair-20261127/measurement-example/profile-result/report.html)
- 固定 `core` の全体回帰を4分割して実行した。確定コードの初回集計は2147件成功、9件skip、1件失敗だった。監査テストが再評価を禁じるための差し替えを遅延import先に残す順序依存を、監査と式解析の2件で再現した。fixtureが各参照を元に戻すよう直し、同順の二つのテストファイルを再実行して13件が成功した。重複を除く確認は2148件成功、9件skip。別途、旧テンプレートworker入力を手作りしていた試験を公開準備経路へつなぎ、拒否すべき6ケースの理由を再確認した。 [集計と再実行範囲](../results/condition-repair-20261127/final-confirmation/verification.json) [順序依存の修正後](../results/condition-repair-20261127/final-confirmation/audit-formula-verified/tests.xml) [テンプレートの拒否試験](../results/condition-repair-20261127/template-fixture-verified/tests.xml)
- 持込み式の試験では、`a*x` と元のhard制約 `x=1` で `y=0` から `a=0` が従うことを確認した。単位付きの二重受渡しでは、元の公開条件 `2000 ms` と `200 cm` が作業座標 `2 s` と `2 m` に対応し、元の `a=1 m/s` の条件が保持された。受取側の同じ点のhard条件とStudy追加の事後条件は元の結論を変えず、元のsoft・filterでは係数族内で値が変動した。 [条件と式状態の回帰](../tests/test_formula_conditions.py) [係数族の独立オラクル](../tests/test_quantity_definitions.py)

NOAAの数値は既露出データでの固定式の用途基準を示す。新版で初めて使った独立観測での性能はこの実行から評価していない。観測台帳は共有ストア内の実使用と予約を追跡し、別ストアや既知でない利用の履歴は確認できない。

## 旧経路撤去後の再実行

2026年11月27日。NIST Chwirut2を公式2開始点から全54行にfitした。開始点1・2の認証予測への相対L2誤差は $9.4962\times10^{-10}$ と $3.6756\times10^{-10}$、認証RSSへの相対誤差はどちらも約 $6.11\times10^{-12}$。両方とも規定の $10^{-6}$ を満たした。payload `2fcf3b34` で原文と別計算の係数式から保存予測、残差、有効行、4図の216点を照合した。拡張回答の復元後の `2b3e7296` でも新規実行し、保存JSONと図を含むHTMLがバイト一致した。評価は供給式の全観測fitである。 [実行記録](../results/cleanup-verified-runtime-20261127/nist-extension-fix-execution/container_execution.json) [独立照合](../results/cleanup-verified-runtime-20261127/nist-independent.json)

- payload `2fcf3b34` でYachtの固定分割（Train 182行、Selection 56行、既露出Final 70行）とseed 42を使い、mean・linear・dictionaryを新規に比較した。元CSVと保存式の独立計算により、Selectionの13有限候補、12適格候補、手法内Pareto 11点、各区画の固定3式と3組を照合した。既露出FinalのRMSEは順に14.19735、8.29461、1.65335。監査前後でStudyと比較のSHA256が一致し、Selectionの58図と監査付き91図の根拠を元行・保存式・CSV/SVGのSHA256へ照合した。 [独立照合](../results/cleanup-verified-runtime-20261127/yacht-final-independent.json)
- 同じpayloadでYacht、refraction、Langmuir、NOAA、nonlinear_noisy_ood、dimensional_sparseの公開設定に `validate` を実行し、全6ケースの入力を確認した。 [実行記録](../results/cleanup-verified-runtime-20261127/case-validation-execution/container_execution.json) [静的確認結果](../results/cleanup-verified-runtime-20261127/case-validation.json)
- 先行payload `af0f0d74` で `examples/formula.py` を新規実行した。公開 `schema` から式を構成して名前付きで持ち出した。新しい同じ3行で、元式は $x=1$ のguardにより `1, 無効, 3`、比較式は `1, 2, 3` になった。式の係数を明示して束縛した別の例は `1, 5` と一致した。 [実行記録](../results/cleanup-current-benchmarks-20261127/formula-execution/container_execution.json) [式と解析](../results/cleanup-current-benchmarks-20261127/formula/outputs/report.html) [元式の新入力結果](../results/cleanup-current-benchmarks-20261127/formula/new-input-original/predictions.csv)
- 先行payloadのYacht実行で `evaluate`、`compare --evaluation`、`outputs --supplement` を順に実行し、同じ固定3式と3組を維持したまま、公開入力 `froude` のAST照合をPNG/SVGと元表へ発行した。 [追加解析付きレポート](../results/cleanup-current-benchmarks-20261127/supplement-outputs/report.html)
- 全体回帰（payload `2fcf3b34`）は2128件成功、9件skip、226件選択外、1件失敗。失敗は拡張解析の保存回答が出力表から欠ける事象であり、開始時の `e248de1` でも再現した。既存の回答表への接続を復元し、有限経路の3点中2点の欠測とSelection残差の経験分位点を再発行後のCSV/TXTで確認した。修正後の拡張・図表・保存再利用に関する122件が通過した。 [修正前の全体回帰](../results/cleanup-verified-runtime-20261127/core-suite/tests.xml) [修正後の関連試験](../results/cleanup-verified-runtime-20261127/extension-fixed-core/tests.xml) [修正後の再発行HTML](../results/cleanup-verified-runtime-20261127/extension-regression/after/test_question_extensions_prese0/replay/report.html)
- 最終payload `2b3e7296` で通常の全体回帰を再実行し、2129件が通過した。9件skip、226件選択外。 [実行記録](../results/cleanup-verified-runtime-20261127/final-core-suite/container_execution.json) [JUnit](../results/cleanup-verified-runtime-20261127/final-core-suite/tests.xml)
- 最終payload `2b3e7296` からwheelを作り、135ファイルを現行ソースとバイト照合した。固定coreへwheelを別途入れ、同梱された式から新CSVの3行を計算して元guardと無効理由を確認し、再発行された拡張解析の値と対象式の参照を再読込した。 [wheel照合](../results/cleanup-verified-runtime-20261127/final-wheel-payload.json) [wheelの実行値](../results/cleanup-verified-runtime-20261127/final-wheel-execution.json)
- payload `2fcf3b34` のYacht基準比較の監査レポートをChromeの1280pxと430pxでHTTP(S)を遮断して開き、Pareto外の候補、保存式、診断図、固定ペアと区画の切替、元観測行を確認した。代表的な4組のPNG/SVGは1280pxで読み込んだ。430pxでは観測行の詳細を展開すると9列の見出しが文字単位で折り返される。Nodeのオフライン読解25項目と共有描画22項目が通過した。 [ブラウザー確認](../results/cleanup-verified-runtime-20261127/offline-browser-check.json)
- Yachtの標準設定は、固定したソース `1c83e180` で基準2手法とPySR・PhySO・TorchSISSO・ParFam・E2Eの全7workerを新規実行した。元の表・固定分割・入力条件・探索予算を使った。保存したStudyと条件解析を `2b3e7296` で再読込し、横断Pareto付き比較と既露出Final監査を発行した。保存候補1,015件、有限描画342点、横断Pareto 14点、固定代表7式と21組を確認した。Selectionは101組、監査付きは192組のPNG/SVGを発行した。両区画の元行・全図のCSVと静的画像、独立式計算、保存後の再読込を照合した。Chromeの1280pxと430pxで候補、式、区画と観測行を確認した。前回の同条件実行と比較するとE2Eの一部候補の係数が変動し、固定7式のFinal監査の133数値配列は一致した。 [全7手法の実行](../results/cleanup-current-20261127/yacht-native/calculation/container_execution.json) [Selection](../results/cleanup-current-20261127/yacht-native-replay-root/yacht-native-qa/selection/report.html) [Final監査](../results/cleanup-current-20261127/yacht-native-replay-root/yacht-native-qa/final/output/report.html) [独立照合](../results/cleanup-current-20261127/yacht-native-replay-root/yacht-native-qa/verification.json) [原本と複製の照合](../results/cleanup-current-20261127/yacht-native-replay-root/copy-preservation.json) [Selectionのブラウザー確認](../results/cleanup-current-20261127/yacht-native-replay-root/yacht-native-qa/chrome-offline.json) [Finalのブラウザー確認](../results/cleanup-current-20261127/yacht-native-replay-root/yacht-native-qa/chrome-final-offline.json)
- NOAAの標準設定を `2b3e7296` で再実行し、2022年Train 364行、2023年Selection 365行でlinear・PySR・ParFamの代表を固定した。既露出の2026年外部302行に適用し、全行が指定領域に入った。3式とも絶対RMSEの上限3 Kを満たした。指定領域でのlinearからの改善はPySR 0.02792 K、ParFam 0.01737 Kで、両式とも改善幅の条件0.1 Kに達しなかった。元観測と保存式から23候補のSelection値、外部の3式と3組、季節・領域別の集計を独立に再計算した。外部比較9図は各302行を元ID・単位・差の符号まで照合した。原payloadの321日と1月1日〜10月31日の固定窓304日を照合し、観測の由来に反映した。 [独立計算](../results/cleanup-verified-runtime-20261127/noaa-external-independent.json) [図の照合](../results/cleanup-verified-runtime-20261127/noaa-external-figure-check.json)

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
