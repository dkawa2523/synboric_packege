# 探索拡張と基盤の検証

この記録は、予定試行の確定、固定比較と監査、凍結式の実行、調和回帰の接続を対象にする。ここから参照する `results/` は作業ツリーの実行証拠で、ソース配布とは別に保管する。 [過去の検証と配布版の記録](validation_history.md)

## 多数候補の結果発行

### 形式22の対象式からの図選択と指定読取（2026-12-01）

今回の対象は、保存した式から図の目的・区画・比較相手を選び、その図の全行と条件を取り出す工程。比較・代表・監査を固定して形式21と22に渡した。従来の101候補・261候補に加え、明示式512個とdictionaryの1試行・5候補で新しいStudyを作成した。観測は1,200行で、Train 400、Selection 640、既露出のFinal 160。固定coreに導入した最終コード指紋は `b29b5403f116`。 [517候補の入力と固定手順](../results/candidate-publication/scale517/prepare.py) · [固定coreによる公開CLI発行](../results/candidate-publication/scale517/final-lookup-runtime/container_execution.json)

| 候補数 | 図数 | 非代表一図の読取量、形式21 → 22 | うち形式22の索引ページ | 形式22で読んだ図表台帳 |
| ---: | ---: | ---: | ---: | ---: |
| 101 | 223 | 792,762 → 91,951 B | 33,033 B | 0 B |
| 261 | 543 | 1,673,584 → 98,627 B | 38,488 B | 0 B |
| 517 | 1,055 | 3,086,369 → 106,181 B | 45,376 B | 0 B |

表の対象は `line019@manual` のSelection残差図。指定読取が返した640行について、元CSVの行ID・十進字面と、独立式 `1 + 1.71*x` の予測・観測との差を照合した。517候補の場合、発行記録241 B、報告の入口1,293 B、索引ページ45,376 B、式・条件・点を含む保存ブロック59,271 B。ファイル全長ではなく実際に読み出したバイト数を計数した。 [101候補](../results/candidate-publication/verified-lookup-single.json) · [261候補](../results/candidate-publication/scale261/verified-lookup-single.json) · [517候補の旧版](../results/candidate-publication/scale517/v21-single.json) · [517候補の新版](../results/candidate-publication/scale517/final-lookup-single.json)

`--figures-for` の一覧と、`--figure` の全行読取、`--verify-all` の全体照合は別の操作。指定読取は必要な索引ページ・科学値の範囲を検証し、無関係な索引ページの破損は全体照合が検出する。確認した規模は517候補・1,200観測まで。自己完結HTML、全図抽出の総行数、全件検証の仕事量は発行内容に応じて増える。

517候補で公開CLIから式を指定すると、代表 `line048@manual` の14図と非代表 `line019@manual` の2図について、種類・区画・比較相手・順序が旧版の各図TXTから独立に求めた一覧と一致した。末尾の `line511@manual` でも、選んだ残差図の640行が元CSVと `1 + 6.63*x` に一致した。公開CLIの一図抽出で式と条件をまとめたTXTと全行CSVを得た。オフラインのChromeでも同じ非代表式の640点を確認した。 [代表の図一覧](../results/candidate-publication/scale517/final-lookup-figures.json) · [非代表の図一覧](../results/candidate-publication/scale517/final-lookup-nonrepresentative.json) · [一図の式と条件](../results/candidate-publication/scale517/final-lookup-one/residual_25_selection.txt) · [元行・描画の記録](../results/candidate-publication/scale517/final-lookup-browser.json)

3規模とも論理内容全体と自己完結HTMLのSHA-256が形式21と一致した。517候補の全1,055図を抽出した結果は延べ668,011行で、CSV/TXT計2,110ファイルが旧版とバイト単位で一致した。全件検証は123ファイルと診断図1,050件の元表・列・行範囲を照合した。小規模な式単独の発行と30観測・二式の実行packageの発行も行った。二式の比較図を受け渡すと、Selectionの10行、比較した両式、同梱した実行名 `a`・`b` とCSVの指紋が対応した。 [全図の抽出](../results/candidate-publication/scale517/final-lookup-all.json) · [全件検証](../results/candidate-publication/scale517/final-lookup-verified.json) · [新旧の照合と二式の受渡し](../results/candidate-publication/final-lookup-acceptance.json) · [式単独の発行](../results/candidate-publication/final-lookup-smoke-formula.json) · [二式の発行](../results/candidate-publication/final-lookup-smoke-pair.json)

全報告の復元では、科学値を格納した6ファイルの合計読取量が40,799,513 Bから21,577,797 Bになり、各ファイルを一度ずつ読んだ。索引を論理順にたどって同じファイルを反復する実装は撤去した。同じコンテナで各3回の中央値は、一図が0.158 → 0.046秒、全報告の復元が1.735 → 1.592秒。517候補で発行ファイル数は122 → 124、合計容量は183,182,999 → 182,026,728 B。ファイル2個の増分は共通の発行記録とページ索引である。 [旧版の格納ファイル読取](../results/candidate-publication/scale517/v21-full-packs.json) · [新版の格納ファイル読取](../results/candidate-publication/scale517/final-lookup-full-packs.json) · [各回の時間](../results/candidate-publication/final-read-trials.json)

固定coreで発行・表示・解析保存に関する116件、受取・実行に関する36件、ワークベンチの37件、計189件が通過した。分割・共有した科学値の全復元、無関係なページの破損、二件目で失敗した抽出の非公開、同じ手法・seedの別試行の条件を混ぜないことを含む。 [発行・表示](../results/candidate-publication/final-lookup-presentation.xml) · [受取・実行](../results/candidate-publication/final-lookup-receiving.xml) · [公開ワークベンチ](../results/candidate-publication/final-lookup-workflow.xml)

今回の確認範囲に必須の残件はない。517候補・1,200観測を超える用途を扱う際には、同じ元観測の照合に加え、対象式が関与する図の数、一図の行数、全件抽出量、発行時の最大メモリを分けて測る。

### 形式21の指定読取と一括抽出（2026-11-30）

同じ1,200観測（Train 400、Selection 640、Final 160）で、101候補の既存比較に加えて、明示式256個とdictionaryの1試行・5候補から新しいStudy・比較・監査を作成した。各規模内では同じ保存比較と監査を形式20・21に渡した。固定coreの現行コード指紋は `0a70f879011a`。発行対象には全候補を含め、Selection代表は固定した。 [261候補の入力生成](../results/candidate-publication/scale261/prepare.py) · [現行版の公開CLI実行](../results/candidate-publication/scale261/final-runtime/container_execution.json)

| 規模 | 図数 | 非代表の一図を読むバイト数（前 → 後） | 発行ファイル数（前 → 後） | 発行容量（前 → 後） |
| --- | ---: | ---: | ---: | ---: |
| 101候補 | 223 | 6,459,923 → 792,762 | 362 → 118 | 52,942,577 → 49,434,614 B |
| 261候補 | 543 | 15,838,146 → 1,673,584 | 690 → 119 | 109,605,516 → 100,947,515 B |

読取量は受取側が実際に読んだ長さを合計した。対象は `residual_25_selection`、式は `line019@manual`。元CSVの十進字面と行ID、独立な `1 + 1.71*x` と観測値から求めた予測・残差を640行すべてで照合した。双方の規模で保存内容全体の論理JSON指紋と自己完結HTMLのファイル指紋が新旧で一致した。 [101候補の指定読取](../results/candidate-publication/range-release-single.json) · [261候補の旧版](../results/candidate-publication/scale261/baseline-single.json) · [新版](../results/candidate-publication/scale261/release-single.json) · [旧版の全内容](../results/candidate-publication/scale261/baseline-content.json) · [新版の全内容](../results/candidate-publication/scale261/release-content.json)

261候補の全543図を公開CLIでCSV/TXTへ抽出した。延べ340,331行、読取33,562,938 B、元ファイルのオープン5回（台帳・根拠索引が各1回、格納ファイルが3回）。形式20の同じ抽出は8,616,849,775 Bを読み、台帳545回・根拠索引544回を開いた。新旧それぞれで各TXTのCSV指紋を照合し、抽出した1,086ファイルが全件バイト単位で一致した。全件検証は台帳内の118ファイルと538の診断図の元表・範囲を照合した。オフラインChromeでも同じ非代表式の640点を描いた。 [旧版の一括抽出](../results/candidate-publication/scale261/baseline-all.json) · [新版の一括抽出](../results/candidate-publication/scale261/release-all.json) · [発行と抽出の内容照合](../results/candidate-publication/range-equivalence.json) · [全件検証](../results/candidate-publication/scale261/release-verified.json) · [単独で渡せる図の式と条件](../results/candidate-publication/scale261/release-all/residual_25_selection.txt) · [オフラインの元行と保存値](../results/candidate-publication/scale261/browser-indexed.json)

一括抽出のメモリ保持も、図を書き終えるごとに展開した所有項目を数えて確認した。101候補・261候補とも一図で同時に展開した最大数は19項目で、各図の処理後は0件に戻った。別プロセスの最大RSSは約210 MiBで、どちらも初期化時の最高値の範囲内だった。 [223図の測定](../results/candidate-publication/range-release-memory.json) · [543図の測定](../results/candidate-publication/scale261/release-memory.json)

小規模な発行は、両版のコードを同じコンテナ内ファイルシステムに置き、出力は同じ共有先の新規フォルダーにして3回ずつ交互に測った。中央値は式単独が0.635 → 0.587秒、30観測の二式の実行packageが3.089 → 2.876秒。コードをホストからマウントした版とイメージに導入済みの版を直接比較した予備値は採点から除いた。 [条件を揃えた各回の測定](../results/candidate-publication/range-trials.json)

同じ格納ファイル内の別範囲が破損した場合、健全な対象の指定読取は成功し、該当範囲の指定読取と全件照合は失敗する。複数図の二件目で破損を検出した場合は未完成の出力先を残さない。二式のpackageから公開CLIで二図を同時に指定し、比較図の10行には両式と実行名 `a`・`b`、片方の残差図には対応する式と `a` が記録された。受渡しでは、移設後の予測区間、表示式と実行対象の結合、要求列を改変したメンバーの拒否を確認した。改変試験では保存形式の内部配置への依存を除き、論理値を改変して再発行して指紋を更新した後の検査を維持した。 [範囲と破損の検査](../results/candidate-publication/indexed-boundaries.xml) · [一括抽出中の破損](../results/candidate-publication/range-batch-failure.xml) · [移設と実行対象](../results/candidate-publication/range-detached.xml) · [同梱した二式の比較図](../results/candidate-publication/range-pair-extracted/comparison_pair_1.txt)

発行、報告の復元、図、受渡し、ワークベンチの関連5ファイルのテスト165件が通過した。7件の警告は新入力が学習範囲外である旨の既存の表示。 [関連テストの実行記録](../results/candidate-publication/range-tests.xml)

指定読取も全体の台帳と根拠索引を一度読む。261候補では一図の読取量のうち1,614,979 Bがこの二つで、候補数に依存する。自己完結HTMLは全候補を含む。確認した上限は261候補・1,200観測であり、これを超える処理件数やストレージ別の速度は未測定。次にこれを超える用途を評価するときは、同じ行数の非代表図を選び、索引と対象範囲の読取量を別々に記録する。

### 形式20までの観測共有と発行の検証

同一の合成観測1,200行（Train 400、Selection 640、Final 160）から、96個の明示式とdictionaryの1試行・5候補を準備し、Study・比較・監査を一度固定した。発行する科学値・表示指定・画像寸法を揃えた。旧版の実行コード指紋は `5c1392c18cf1`。固定core、ネットワークなし、4 CPU・メモリ上限10 GiBで新規の宛先へ発行した。 [入力生成](../results/candidate-publication/prepare.py) · [基準版の測定](../results/candidate-publication/before-stats.json) · [現行版のランチャー記録](../results/candidate-publication/delivery-runtime/container_execution.json)

| 同じ101候補の発行 | 改良前 | 改良後 |
| --- | ---: | ---: |
| 全ファイルの合計 | 78,967,744 B | 52,942,577 B |
| ファイル数 | 1,098 | 362 |
| 自己完結HTML | 20,314,052 B | 13,175,340 B |
| 図定義／SVG／PNG | 223／25／25 | 223／25／25 |

前後を交互に3回発行した。時間の中央値は25.02秒から14.68秒、最大RSSの中央値は538,972 KiBから431,556 KiB。小規模な式単独は0.72秒から0.56秒、30観測の二式を実行用に同梱する場合は4.68秒から2.80秒。反復測定の指紋は `0823f110ff8c`。その後、全ファイル検証に図索引の行範囲・列・元表指紋の照合を加えた。最終版の指紋 `dda04525caf9` でも同じ入力を14.57秒、430,704 KiBで発行した。 [反復の中央値と各回のファイル名](../results/candidate-publication/publication-trials.json) · [最終版の発行](../results/candidate-publication/delivery-stats.json) · [出力先の一時使用量の標本測定](../results/candidate-publication/delivery-stage.json)

223図の延べ135,531行を旧版の全行と照合した。元からある数値・順序・mask・無効理由・図の比較条件、全対象・比較ペア・代表・保存された解析根拠が一致した。追加した元入力字面、共有表の参照と所属節は別に確認した。非代表の一式については元CSVと独立式 `1 + 1.71*x` から640個の予測と残差を照合した。 [全図と静的画像寸法の照合](../results/candidate-publication/delivery-equivalence.json) · [全ファイル検証と独立参照](../results/candidate-publication/delivery-reference.json)

根拠の指定読取では640行の選択に観測2ブロックと指定候補1ブロックを使った。索引・式等も含め、開いたファイルの合計は約6.46 MB。オフラインChromeでは同じ候補の値と元の十進字面を取得した。画面の速度はこの端末の測定であり、全候補を同梱するHTML容量と、開いた候補の描画時間は別に記録する。全件SDKは要求通り全件を実体化するため、大規模な単独図の利用には指定読取を使う。 [指定読取](../results/candidate-publication/delivery-selected.json) · [オフラインで描いた非代表の640点](../results/candidate-publication/browser-delivery.json)

端数区画・無効行・公開座標でのオーバーフロー、書込中の容量不足、破損した根拠ブロック、異なる入力での再開、排他と既存成果の保護、最終移動の前後での中断を検査した。最終移動だけの再試行は再描画0件。別プロセスで再開した二式のpackageを移設し、双方の新入力予測を独立値と照合した。公開CLIで同packageの全13図を抽出し、13組のCSV/TXTの行数と指紋、差の図の両式を確認した。 [中断・再開](../results/candidate-publication/verified-boundaries.xml) · [移設した二式](../results/candidate-publication/delivery-receiver.json) · [二式の差を取り出したTXT](../results/candidate-publication/pair-figure-evidence/comparison_pair_1.txt)

全件照合は361ファイルと218の診断図定義を検査した。同じ候補CSVの開始行だけを変えた索引も拒否した。結果発行・保存・図表の既存テスト115件と、受渡し・監査を中心とした43件が通過し、最終変更に直結する指定読取と図索引の試験を再実行した。 [発行と保存](../results/candidate-publication/final-readout.xml) · [受渡しと監査](../results/candidate-publication/final-handoff.xml) · [図の範囲の検査](../results/candidate-publication/delivery-bindings.xml) · [指定読取](../results/candidate-publication/delivery-selective.xml)

本測定の対象は結果発行である。探索の科学的優位、より多い候補での最大処理件数、ネットワーク共有や電源断を含む全ストレージ構成での耐障害性は測定していない。出力先のピーク容量は0.2秒間隔の標本で、他のファイルシステム上の描画用一時ファイルを含まない。

## 予定試行・標準監査・独立参照の再実行

固定coreとclassicで元の表・split・設定から新規に準備し、通常ランチャーで探索・Selection比較、公開 `audit`・`outputs`、独立参照と集計を順に実行した。Dimensional SparseとRefractionはTorchSISSOと線形基準、NOAAは元設定の3手法、Yachtは定数・線形の2基準とした。選んだ手法の設定・候補の保持方針・seed・観測行は各ケースの設定に従った。監査前後で代表・係数状態を固定し、全ケースの履歴は `known_exposed`。実行したprofileとソース指紋は各 `container_execution.json` にある。 [4ケース・9試行の集計](../results/workflow-retirement-final/collection/summary.json) · [実行の指定](../results/workflow-retirement-final/cases.json)

| ケース・監査行数 | 固定代表 | 元観測の監査RMSE | 独立参照のRMSE |
| --- | --- | ---: | ---: |
| Dimensional Sparse・Final 140行 | TorchSISSO / 線形 | 0.0207005 / 0.679830 m | 0.00438989 / 0.681752 m |
| Refraction・Final 1,000行 | TorchSISSO / 線形 | 2.85251 / 19.96137 | 2.85251 / 19.96137 |
| NOAA・外部302日 | 線形 / PySR / ParFam | 1.22742 / 1.20566 / 1.21005 K | — |
| Yacht・Final 70行 | 定数 / 線形 | 14.19735 / 8.29461 | — |

元データ、固定分割、保存係数から独立に計算した予測と誤差は保存監査と一致した。Dimensional Sparseはノイズなし参照、Refractionは公開された正弦比の値と照合し、Refractionの式同値判定は両代表とも未確定だった。NOAAでは外部表を元アーカイブから再構成し、絶対基準3 Kは全代表が達成した。指定領域での線形基準からの改善幅はPySR 0.02176 K、ParFam 0.01737 Kで、事前条件0.1 Kを下回った。3ケースのSelectionと監査の図66件が参照する38個のCSVは、元の式・予測・行IDと一致した。Yachtは元のUCI ZIPから308観測と22船型群・固定分割を再構成した。 [3ケースの独立照合と図元CSV](../results/workflow-retirement-final/verification.json) · [Yachtの原表と予測の照合](../results/workflow-retirement-final/yacht/verification.json)

NIST Chwirut2では公式の2開始点から54観測全てをfitした。原文の認証RSSとの相対差は両開始点で約 `6.11e-12`。認証係数による予測との相対L2誤差は `9.50e-10` と `3.68e-10` で、両方が事前許容値 `1e-6` 内だった。 [NISTの独立照合](../results/workflow-retirement-current/nist/verification.json)

### 既知外枠と有限応答制約

既知外枠の `multiplicative` は公開入力生成からFinal付きHTMLまで実行した。32構造を対象とし、選んだ式はTrainの定数内側関数の最小二乗解と一致した。Final 64行の内挿・外挿RMSEは0.17661・3.86251だった。未知関数の構造を回復したという根拠は得ていない。

応答制約ではPySRの条件なし・hard探索で、同じ元表と設定を用いた。固定した代表のFinal内挿RMSEは0.02284・0.01657、外挿RMSEは1.67647・0.14834。探索に使わなかった103点の値域違反は59・0、増加条件の違反は両方0だった。実行壁時間は52.69・518.71秒、hardが作用した根拠は探索目的を通過した有限返却19件で、mutationや目的関数総呼出しは未計測。確認した条件は有限点に限る。両ケースで生成式・元行・凍結式から再計算し、元観測監査の値と一致した。 [公開11呼出しと独立照合](../results/workflow-retirement-current/mechanisms/independent-check.json)

### 再開・受取・実装の回帰確認

JSON・YAMLで閉領域の下端を `1.00000000000000001` と指定すると、タスクと明示Studyの両方で `x=1` の行が除外された。異なる端点のStudyを同じ準備・同じ試行の場所に置くと、再開を拒否した。反復の構造探索と固定構造のfitでは、元の十進条件、Selectionの行・誤差、移設後に読み込む実験結果を独立計算と照合した。 [タスクと差替えStudyの対照](../tests/test_review_boundaries.py) · [反復の対照](../tests/test_stability.py)

- 固定coreの広い回帰では197件が通過した。旧採点先を参照していたfixtureを共通発行へ移し、同fixture、集計、試行の再開、反復、残差の受取を含む確定版19件を再確認した。反復・再開・入力の精度に関する102件も確認し、検証コピーと確定版の差は残差を実行する案内文だった。 [広範囲の初回結果](../results/workflow-retirement-current/tests/core.xml) · [確定版の回帰](../results/workflow-retirement-final/tests/core-recheck.xml) · [反復と再開](../results/workflow-retirement-final/tests/stability-and-resume.xml) · [構成の照合](../results/workflow-retirement-final/tests/identity.json)
- E2Eは固定モデルで候補発行の途中点とhard係数fitを2件、PhySOは固定nativeと保存した予測の照合を3件確認した。自己完結HTMLの操作29件、共通の図形描画23件のオフライン対照も通過した。 [E2Eの記録](../results/workflow-retirement-final/tests/e2e-native.xml) · [PhySOの記録](../results/workflow-retirement-final/tests/physo-native.xml) · [HTMLの対照](../tests/verify_report_runtime.cjs) · [図の対照](../tests/verify_figure_renderer.cjs)

## 試行の共通読取と凍結式の実行確認

| 確かめたこと | 対照 |
| --- | --- |
| タスクの予定と発行内容 | 同じ準備・手法名・seedの別試行はタスクの位置からは拒否され、Studyに明示した二つの試行は区別して読める。予定jobと実行先のjobを照合し、指紋を書き換えて整合したように見える別job、予定の欠落、発行物の破損を拒否する。 [試行・回収・比較の対照](../tests/test_review_boundaries.py) · [ベンチマーク読取](../tests/test_benchmark_collection.py) |
| 生成・探索目的・係数fitに作用した制約 | 直接計数、有限返却による観測、途中で観測できない件数を区別する。矛盾した0回、未対応の段階、必要な作用が未確認の候補を対照にする。目的値の域の例では、有限点での適合と数値実行を保存しながら代表から外す。異なる元の十進点はFloat64で一致する場合もnativeの評価・実施根拠を区別する。 [活動と元入力の対照](../tests/test_search_responses.py) · [候補の適格性](../tests/test_candidate_pool.py) |
| 実際の手法と再利用 | 固定のPySR、ParFam、TorchSISSO、E2E、PhySOの関連確認を用いる。E2Eでは公式model1での提案後の係数fitと、途中の完了作業を回収してStudyへ渡す挙動を調べる。比較した凍結式を新しい処理から読み、参照値・行IDと無効理由も照合する。 [E2Eの対照](../tests/test_e2e_response.py) · [停止時の回収](../tests/test_native_completed_progress.py) |

固定coreの探索・事前確認・発行と比較・係数fit・結果の確認327件、固定classic42件、固定E2E73件が通過した。さらに要約とjobの値の型まで照合する読取に切り替えた後、関連5件、通常launcher、調和回帰と線形基準の4発行物の再読込を確認した。試験ごとの実装指紋は実行証拠に記載した。通常launcherの入力教材では、同じ準備を新しいタスクで再利用し、準備指紋は同じで試行IDとjob指紋は異なった。両方で予定jobと発行先jobのバイト列は一致した。現行source exportは481ファイルで、外部手法の実装、利用例、回帰対照を同梱する。 [検証と実行の索引](../results/discovery-extension-integration/verification.json)

## 調和回帰を選べる範囲

同じ不等間隔の入力時刻と設定で周期的な観測・単調な観測を作り、各ケースでTrain 60行とSelection 30行を固定した。Astropyの一調和モデルは0.20〜1.40 Hzを0.02 Hz刻みで調べた。Selectionの代表を固定してから、別のFinal 30行で監査した。合成の生成式と入力は公開しており、観測の露出は `known_exposed` とした。 [公開の入力と再実行手順](../examples/extensions/README.md)

| 構成・固定代表 | Selection RMSE（m） | Final RMSE（m） |
| --- | ---: | ---: |
| 周期観測・調和回帰（0.74 Hz、19節点） | 0.0365135 | 0.0515489 |
| 周期観測・線形基準（定数代表、1節点） | 0.464405 | 0.459196 |
| 単調観測・調和回帰（0.26 Hz） | 0.665768 | 0.827842 |
| 単調観測・線形基準（7節点） | 約2.29e-15 | 約1.88e-15 |

周期観測の生成値0.733 Hzは格子間であり、得られた0.74 Hzは指定格子上のTrainの選択を示す。各ケースで61点のrank検査・periodogram評価と、選択点の係数fit1回を確認した。共通の観測行・元AST節点数・制約・測った費用を比較した。用途閾値は設定していないため、この表の誤差差は二つの既知の合成構造への結果である。格子外の最適周波数、多周期、実測観測での優位は未評価である。

2ケースの発行物を移設し、受取側から各二式を同じ公開時刻入力で実行した。出力の単位と行対応を保持し、域外行は理由とともに残った。通常launcher、使用した依存、独立計算、監査と受取値への参照は実行記録にまとめた。 [調和回帰の実行証拠](../results/lomb-scargle-extension-check/verification.json)

## 式宣言・独立参照・受け渡しの見直し

対象は、持込み式の宣言域を凍結Predictionへ引き継ぐ処理と、固定した観測監査に対する独立参照の採点である。着手時、十進下端の丸めで域外行が通り、参照式と観測で数量の役割が異なるのにRMSEを発行し、参照値CSVの宣言域を分母に反映していなかった。入力・target・実行座標の元宣言を保存し、参照式と監査に共通の数量照合を適用し、参照値CSVの範囲は保存した監査入力の原文で判定するようにした。拒否されたnative出力の受け渡し試験も通常の発行処理へ接続した。

新しい合成温度表で `study → compare --by-method → audit → score.py → collect.py` を実行した。固定式は `y=x`、Finalは10・11・12 K、独立参照は10・21・22 Kである。全3行のRMSEは√(200/3) K、閉区間[10,10]の1行は0 Kで、区間中に行がないラベルのRMSEは未定義となった。絶対温度と温度差の比較は式参照・値参照の両方で採点前に拒否された。式教材では上端2.00000000000000001を元の入力字面で受理し、その直上を拒否した。 [公開入力・呼出し・独立対照](../results/formula-reference-scope/verify.py)

固定classicでPySRが宣言した初期係数を実際に生成すること、ParFamの実使用行数、PhySOの報酬前の応答fit、TorchSISSOの再読込予測と次元付き探索を確認した。固定E2Eでは明示した2条件で係数fitと候補の保存を確認した。これら7件は接続の機構試験である。 [classicの3件](../results/formula-reference-scope/classic-mechanisms.xml) · [TorchSISSOの2件](../results/formula-reference-scope/torchsisso-native.xml) · [E2Eの2件](../results/formula-reference-scope/e2e-mechanisms.xml)

元座標・観測と応答の換算61件、独立参照と十進境界8件、条件表示14件を確認した。HTMLのオフライン読取29件と図形描画23件も通過した。最終の固定coreをビルドし、通常ランチャーで式教材、監査・移設教材、独立参照の採点・集計を完走した。変換 `u=x+1` の元入力を[0,3]、変換後の軸を[1,2]とした対照では、元入力1を受理し2を拒否した。CSVと図の要約に両方の範囲が残る。 [実行結果と検算](../results/formula-reference-scope/checked/verification.json) · [呼出し全件](../results/formula-reference-scope/checked/commands.json) · [最終profileと実装指紋](../results/formula-reference-scope/checked-launch/container_execution.json) [座標と観測](../results/formula-reference-scope/coordinates.xml) · [参照と境界](../results/formula-reference-scope/final-boundaries.xml) · [図と条件](../results/formula-reference-scope/figure-projection.xml)


広域回帰429件中428件が通過し、手入力式に探索fitのラベルを差し込む旧試験1件が失敗した。手入力式が `x=0.4` で指定範囲[0.35,0.45]に入る対照と外れる対照を公開Studyへ渡し、search/filterの両設定で確認した。探索した原式と応答fit後の式の適格性は、実際のE2E試行と候補保存処理の対照で確認する。修正後の基盤境界・探索候補の適格性の2ファイルは全47件が通過した。 [広域回帰](../results/formula-reference-scope/core-regression.xml) · [修正後の47件](../results/formula-reference-scope/foundation-final.xml)

最終実行は公開済みの合成入力と固定1分割での検算である。手法間の性能順位、未知の観測に対する精度、実データでの多seed安定性は今回の評価対象外とした。通常ランチャーの途中の一回はホスト共有ディレクトリへの発行時にrenameが拒否された。同じ固定実装・新しい出力先で全工程が完走した。 [停止時の記録](../results/formula-reference-scope/acceptance/commands.json) · [再実行の記録](../results/formula-reference-scope/checked-launch/container_execution.json)
