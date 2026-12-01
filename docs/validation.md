# 探索拡張と基盤の検証

この記録は、予定試行の確定、固定比較と監査、凍結式の実行、調和回帰の接続を対象にする。ここから参照する `results/` は作業ツリーの実行証拠で、ソース配布とは別に保管する。 [過去の検証と配布版の記録](validation_history.md)

## 公開入口から再利用までの再点検

2026-12-01。公開CLI、SDK、ホストlauncherの入力と出力をたどり、分割・採点と反復fit・受取側の単位解決を修正した。最終版のcore・classicの共通実装指紋は `b6e21d38a63f`。下表のYacht、固定窓、群等重みの手法比較、nestedの対照、Refractionはこの版で実行した。他の利用例は同日の修正途中にも実行し、その保存値を下記の独立計算で照合した。 [照合コード](../results/platform-review/check_results.py) · [照合値](../results/platform-review/checked.json)

| 調査した利用経路と責務 | 公開入口から実行して確かめたこと |
| --- | --- |
| Problem・CSV・元座標 → 分割 → 探索、既知外枠、手法登録 | 基本例のmean・linear・dictionaryと未知部分を列挙する既知外枠を実行。Refractionでは既存計画からTorchSISSOとlinearを選び、各手法の予算と元の8,000学習行を使った。Selectionで95%点により固定した両式を、既露出Final 1,000行の公開正弦比と照合した。絶対誤差95%点は0.83300と6.91522、実数全域の同値性は判定不能。 [手法別候補](../results/platform-review/basic/outputs/report.html) · [外枠](../results/platform-review/known/outputs/report.html) · [参照採点](../results/platform-review/refraction-complete/reference/reference_metrics.csv) |
| 固定構造・探索手順の比較 → CVの全取り置き行 → 成績・図表 | Yachtの3外側foldについて、元表から内側の一次・二次モデルの係数と群等重みMAEを求め直した。182行で選択手順7.57728、事前指定した一次式9.97948。固定時系列窓は6日学習・1日gap・4日評価、32行の95%点6.835 cm。十進秒・整数ナノ秒の等価な割当、1 ps差とUTCオフセットを持つ日時の順序・同時刻、試行失敗からのCLI再開も確認。 [Yacht図表](../results/platform-review/final-yacht/report/report.html) · [固定窓](../results/platform-review/final-windows/report/report.html) · [CV試験](../results/platform-review/cv-final.xml) |
| 再標本化と探索seed → 親Selectionでの構造・応答の比較 | ホストから群単位の3再標本を通常の探索へ渡し、3試行とも完了。JSON／YAMLで指定した `7.00000000000000001` の下限が、CLIから子Studyと保存結果まで保持され、7の行が除外されることも照合。 [反復の結果](../results/platform-review/repeats/outputs/report.html) · [反復・領域・拡張の試験](../results/platform-review/routes.xml) |
| 持込み式・数学解析、係数fit・数量、EIV・測定計画 | 元の有理式と比較式を持ち出し、同じ穴の入力での有効性の差を照合。誤差付き反復測定では候補2式の計画が同じ指定測定に対応することを確認。共同fitの受取式は指定実験で6250を返し、別実験・未知実験の行には理由を保存した。 [式の読解](../results/platform-review/formula/outputs/report.html) · [測定計画](../results/platform-review/measurement/plan-output/report.html) · [受取後の全行](../results/platform-review/groupfit/receive-001/predictions.csv) |
| 選択・監査・校正 → 可搬な式・区間 → 新しいCSV | 後受領Finalと外部監査の両方で、受取側の2行を明示参照値と照合。独立した区間監査の120行を実単位に換算して上下端と突き合わせ、40群中33群の全行が被覆された。追加単位の換算率 `1.00000000000000001` は実際の計算記録に有理数で残った。 [区間監査](../results/platform-review/intervals/outputs/report.html) · [受取単位](../results/platform-review/unit-receiver/prediction_info.json) |
| モデル・領域・解析の追加、任意の依存、発行・配布 | coreに外部教材をオフライン導入し、モデル、非連結域、指定点評価を登録した。そのworkerと受取プロセスで二式の応答差2.8・2.0を確認。明示式、暗黙関係の残差、アンサンブル、SPDML transportの呼出、ソースとwheelの配布境界も関連試験で確認した。YachtのHTML・表など68ファイルを公開readerで全件照合した。 [外部登録の結果](../results/platform-review/extension/verification.json) · [受渡し・配布試験](../results/platform-review/handoff-verified.xml) · [十進単位のCLI試験](../results/platform-review/unit-result.xml) |

利用者の観点では、目的からコマンドと入力成果物を選べるか、失敗した実験でも集計先に到達できるかを確認した。実装者の観点では、同じモデルを追加したときと、新しい領域・回答を登録したときに変更する場所、試行保存先の決定元、拡張をロードしない通常経路を調べた。科学的な確認では予定行・群の分母、閉形式の係数、分位点、元式のguard、単位を使った。オフラインHTMLの30件、描画の23件も実行した。 [HTML](../results/platform-review/offline.txt) · [描画](../results/platform-review/figures.txt)

独立性には二つの反例を使った。出現頻度が異なる2群では、mean単独、代表のないlinearを先に指定、逆順指定の3実行で、36行のmeanの予測が各子のTrain平均に一致し、群等重みRMSEはどれも2.7690490347924546だった。nestedの周期探索では、内側学習2点から3係数の周期モデルを識別できず、両周波数設定とも選択不能。事前指定した周波数0.7 Hzを外側学習4点でfitした対照は16取り置き行を予測でき、既知の正弦波に対するRMSEは5.80×10⁻¹⁶ mだった。集計は対照値、選択不能の理由、改善幅未定を同時に保存した。 [3実行の照合](../results/platform-review/final-methods/checked.json) · [手法別の図表](../results/platform-review/final-methods/linear-first/report/report.html) · [周期探索の入力と独立照合](../results/platform-review/inner_reference.py) · [nestedの集計](../results/platform-review/nested-reference/report/tables/validation_summaries.csv)

固定profileの再ビルドと並行して別のコマンドでYachtを発行したところ、コマンドが検証済みイメージを起動前に見失う事象を再現した。通常のコマンドでも試行と同じ一時イメージ参照を保持するようにし、同時に再ビルドとYachtの発行をやり直した。終了時の所有参照の解放と、共有profileを維持することはlauncherの試験で確認した。 [実行制御の試験](../results/platform-review/launcher.xml)

関連するPython試験は、CV・採点30件、反復・拡張等107件、入力・受渡し・配布等126件、launcher等76件の合計339件が合格した。単位宣言を読み込むCLIの1件と、内側選択不能時のHTML・CSVの2件は修正後に個別にも再実行した。 [選択不能時の出力検証](../results/platform-review/no-winner.xml)

この再点検で実探索した標準nativeはTorchSISSO。他の主手法の実行条件と確認範囲は以下の履歴に記す。SPDMLはローカルのTask代替で受渡しを確認した。外部サービスへの送信、全主手法の新たな性能順位、未使用観測への精度保証は今回の実行からは判断できない。

## 点予測評価の旧経路撤去

2026-12-01、実装指紋 `4f96f58d0d93` のcore・classicで、凍結した重みを使う二式比較、Studyの報告指標と用途監査、採点専用参照からの出力を検証した。各ベンチマークの元表・分割・手法別予算・seedを使用した。以下は今回の実行で固定した代表の成績で、各ケースのFinalまたは外部表には以前の露出がある。 [計画とコマンド](../results/evaluation-release/benchmarks.log)

| 対象と比較条件 | 今回確かめた結果 |
| --- | --- |
| Refraction、TorchSISSO／線形、95%点で代表を固定 | Final 1,000行で独立した正弦比に対する絶対誤差95%点は0.83300／6.91522。両式の全域同値は判定不能。数値と同値判定の理由を同じ行で読める。 [参照との比較](../results/evaluation-release/refraction/reference/reference_metrics.csv) |
| Dimensional Sparse、TorchSISSO／線形、既定のRMSEで代表を固定 | 6入力を使用。Final 140行で観測RMSEは0.02070／0.67983 m、無雑音参照へのRMSEは0.00439／0.68175 m。固定参照を結ぶ設定は元表・分割・参照値の指紋を持つ。 [参照設定](../data/dimensional_sparse/scorer-reference.json) · [領域別の結果](../results/evaluation-release/dimensional_sparse/reference/reference_metrics.csv) |
| Nonlinear Noisy OOD、PySR／ParFam、95%点で代表を固定 | Final 120行の観測RMSEは0.07398／0.07441で、両代表が事前の上限0.15を満たした。分布外60行の無雑音参照に対する絶対誤差95%点は0.13503／0.13202。 [参照の内訳](../results/evaluation-release/nonlinear_noisy_ood/reference/reference_metrics.csv) |
| NOAA、線形／PySR／ParFam、95%点で代表を固定 | 外部302行のRMSEは1.22742／1.20566／1.21005 K。全代表が上限3 Kを満たした。指定域内の線形対照からの改善幅はPySR 0.02176 K、ParFam 0.01737 Kで、いずれも事前の0.1 Kに届かなかった。 [監査を含む報告](../results/evaluation-release/noaa/report/report.html) |

4ケースの9試行を再探索し、36区画を一つのCSVに集計した。独立照合では、元表の行IDと保存予測、生成式または公開式を使い、各成績表の指標列、候補図の採点値、両式の誤差平方差、報告指標に含めていない用途指標の実測値を確認した。二つの合成ケースの採点用設定は配布台帳のSHA-256まで復元し、復元後に参照採点と集計を再実行した。配布台帳全50ファイルのハッシュも一致した。 [独立計算](../results/evaluation-release/independent.py) · [照合値](../results/evaluation-release/independent.json) · [試行一覧](../results/evaluation-release/collection/attempts.csv) · [区画別成績](../results/evaluation-release/collection/audit_subsets.csv)

明示した3式の例では、101行の行等重みでf・gの絶対誤差95%点は1・0、群等重みで1・5。SelectionとFinalの3組すべてで、重みから直接求めた誤差平方差と表が一致した。Yachtの親Train 182行では、船型ごとの平均絶対誤差から求めた群等重みMAEが選択手順7.57728、線形対照9.97948だった。固定幅時系列CVは取り置き32行で95%点6.835 cm。各窓の閉形式の傾き、図の4点、別プロセスで読み直した最初の窓の8予測を照合した。 [観測からの計算](../results/evaluation-release/procedures.py) · [照合結果](../results/evaluation-release/procedures.json)

外部登録するLomb–Scargle手法と線形基準は、周期観測とトレンド観測のそれぞれで通常の計算・発行・受取を再実行した。二つの新入力に対する各手法の予測を、受取側のプロセスで照合した。 [周期観測](../results/evaluation-release/periodic/receiver/oscillation/verification.json) · [トレンド観測](../results/evaluation-release/periodic/receiver/trend/verification.json)

回帰確認は評価・保存・図表・入力境界・集計・受渡しを対象とした。固定profileの結果と、オフラインHTMLの30件・描画の23件を記録した。探索手法全体の性能順位はこの検証の対象外。 [主要試験](../results/evaluation-release/current.xml) · [混合集計](../results/evaluation-release/collection-tests.xml) · [入力と単位](../results/evaluation-release/inputs.xml) · [評価入力の再現](../results/evaluation-release/data.xml) · [手法設定](../results/evaluation-release/policy.xml) · [式と区間の受渡し](../results/evaluation-release/handoff.xml) · [HTML](../results/evaluation-release/offline.txt) · [描画](../results/evaluation-release/renderer.txt)

## 加重絶対誤差95%点と固定幅時系列CV

2026-12-01、実装指紋 `070323bde9ee` のcore・classicで実行した。既定の固定holdoutと、分割・選択・用途監査を明示した計画の双方を公開入口から使った。次の数値の照合では、元観測と保存予測から順序統計量または閉形式の係数を求めた。 [独立計算](../results/evaluation-window-release/independent.py) · [照合結果](../results/evaluation-window-release/independent.json)

| 問い | 結果・適用範囲 |
| --- | --- |
| 群の出現数が異なると裾の誤差で判断が変わるか | 人工例では各区画101行、頻出群100行と少数群1行。同じ固定式f・gの絶対誤差95%点は行等重みで1・0、群等重みで1・5。上限1を超えたのは群等重みのg。明示した3式を固定してFinalで照合した。 [群等重みの報告](../results/evaluation-window-release/groups/equal_groups/output/report.html) |
| 直近の観測で再fitする手順を評価できるか | 親Train 24日48行で、6日学習・1日gap・4日評価を4回実行。係数が時間の二乗に従って変化する人工観測で、各foldの95%点は2.725、4.525、6.325、8.125 cm。全取り置き32行の95%点は6.835 cm。初期7日と末尾1日の計16行は未評価。各窓の閉形式の傾き、全予測、fold図の4点、全取り置き集計を照合した。別プロセスで凍結式を読み、最初のfoldの8行の予測も一致した。 [計画](../results/evaluation-window-release/varying/rolling/plan.json) · [図表](../results/evaluation-window-release/varying/rolling/report/report.html) · [指定した図の全行](../results/evaluation-window-release/varying/figure/validation_runs_1.csv) |
| 探索済み候補を95%点で比較し、別の指標で用途を監査できるか | NOAAでlinear・PySR・ParFamを再探索。同じ3試行21候補を95%点で再比較し、元観測と保存予測から適格な各候補の値、各手法の代表と誤差対複雑度図を照合した。この実行ではRMSE選択と同じ代表だった。既露出の外部302行に対するRMSEは順に1.22742、1.20566、1.21005 K。表とCSVの18区画が独立したRMSE用途基準を保持した。 [報告](../results/evaluation-window-release/noaa-report/report.html) · [監査集計](../results/evaluation-window-release/collection/audit_subsets.csv) |
| 通常の外部adapterを新しい分割・指標で使えるか | 不等間隔の既知正弦波で、外側は36時刻学習・gap 1・10時刻評価、内側は2分割。両外側foldが周期モデルを選択。外側20観測の絶対誤差95%点は選択手順で2.0×10⁻¹⁵ m、事前指定した線形で0.77401 m。外部手法が返した凍結式を公開CLIで持ち出し、最初の10取り置き行を別プロセスで再現した。 [実行と入力](../results/evaluation-window-release/check-extension.py) · [手順比較](../results/evaluation-window-release/external-model/readout/report.html) · [受取後の予測](../results/evaluation-window-release/model-predictions/predictions.csv) |

Nonlinear Noisy OODの標準条件でもPySR・ParFamを再実行した。既露出Final全120行の観測RMSEは順に0.06893・0.09025。元表360行の無雑音参照を定義式から再現し、分布外60行の無雑音RMSE 0.06945・0.11567を保存予測から照合した。式単独解析の定義域の穴と、監査済み予測区間の保存・受渡しも対応する公開入口で確認した。 [無雑音参照との独立照合](../results/evaluation-window-release/ood/ood-independent.json) · [式・区間の確認](../results/evaluation-window-release/handoff.xml)

安定性実験でも、3回の群再標本化で同じ親Selectionを使用した。保存した主指標は絶対誤差95%点で、各式の元観測からの値と報告CSVが一致した。公開単位の目盛が逆向きの場合は符号付きの平均残差と非負の誤差幅をそれぞれ検証した。 [実行した計画](../results/evaluation-window-release/stability-p95.json) · [安定性実験の報告](../results/evaluation-window-release/stability/outputs/report.html) · [単位と表示](../results/evaluation-window-release/stability-check.xml)

既存のYacht群分割例も再実行し、二次式を含む選択手順と一次式対照の群等重みMAEは7.5772843、9.9794801だった。同じ182行で船型数と同じ13分割を準備した場合も、元表の各船型が一度だけ丸ごと取り置かれた。時系列の人工作例は窓・単位・保存経路を確かめるためのもので、観測例の95%点から将来の95%被覆は保証できない。 [Yachtの実行](../results/evaluation-window-release/yacht.log) · [一図の抽出・全54ファイルの照合](../results/evaluation-window-release/varying/rolling.log)

関連する評価・分割・安定性・保存・出力の183件と、式・区間の受渡し2件を実行した。図表についてはオフライン表示30件と共通の描画処理23件も確認した。 [関連試験](../results/evaluation-window-release/current-tests.xml) · [HTML](../results/evaluation-window-release/report-runtime.txt) · [描画](../results/evaluation-window-release/renderer.txt)

## 評価指標と交差検証

2026-12-01に実装指紋 `b698e77d83f2` の固定coreとclassicを使用した。対象は分割、選択・監査の分離、手順の外側採点、保存と再利用。ベンチマークの観測・標準分割・用途閾値は既存のものを使った。 [利用手順](user_manual.md#評価指標と交差検証を選ぶ) · [実行計画](../results/evaluation-verified/nested/validation.json)

| 確かめた問い | 比較条件と結果 |
| --- | --- |
| 未知の船型で構造を選ぶ手順を評価できるか | Yacht親Train 182行。外側3分割・内側2分割を船型群で固定し、各構造の自由係数を子Trainでfitした。3回とも二次式を選択。全取り置き予測の群等重みMAEは選択手順 **7.5772843**、事前指定の一次式 **9.9794801**、対照との差 **2.4021958**。元CSVから閉形式係数と群別誤差を独立計算した差は2.4021958129。 [元表からの計算](../results/evaluation-verified/check-values.py) · [数値照合](../results/evaluation-verified/verified-values.json) · [条件・成績・図](../results/evaluation-verified/nested-readout/report.html) |
| 同一割当を実行環境の異なる探索手法が使えるか | Yachtの別計画で外側2分割、各子の内部Selectionで代表を固定。coreのmean・linear、classicのTorchSISSOを各2回実行した。全182行のMAEは順に11.61930、7.28176、0.94278。完了後の再開で探索追加0件、反復別成績と凍結式の指紋は一致。 [指定した設定](../results/evaluation-verified/study-plan.json) · [初回](../results/evaluation-verified/mixed/validation/collection-6k3nv4ws/result/result.json) · [再開後](../results/evaluation-verified/mixed/validation/collection-c22wt0v6/result/result.json) |
| 新しい手法を通常のadapterだけで評価できるか | 外部パッケージの調和回帰と線形を、不規則時刻の既知正弦信号で比較した。元入力ms・作業座標s、外側2分割・内側2分割、60取り置き行。両外側foldが調和回帰を選び、MAEは丸め誤差の範囲、線形は0.44066 m。 [入力と実行](../results/evaluation-verified/check-extension.py) · [保存した式と成績](../results/evaluation-verified/external-model/cv/collection-1xw0dcgl/result/result.json) |
| 選択と用途監査の尺度を独立に扱えるか | NOAAの標準計画でlinear・PySR・ParFamを実行。2026年の既露出302行のRMSEは順に1.22742、1.20566、1.21005 K。3手法とも3 K以内、対線形改善は0.02176、0.01737 Kで要求0.1 Kに届かなかった。元の2022年364行から線形係数を独立に計算して1.2274207111 Kを再現。同じ3試行21候補をMAEで再比較するとPySR・ParFamの代表が変わり、RMSE監査値は1.22106、1.20142 Kとなった。追加探索0件。 [線形対照の独立計算](../results/evaluation-verified/noaa-independent.json) · 別の手計算例では同じ候補からRMSEで定数3、MAEで定数0を選び、MAE上限2.5に合格したのは定数0。 [最初の比較](../results/evaluation-verified/noaa/comparison/comparison.json) · [再比較と監査](../results/evaluation-verified/recompare-report/report.html) · [指標で結論が変わる対照](../tests/test_saved_comparison.py) |
| ノイズ付き観測での適合と元の関係式への外挿誤差を分けられるか | Nonlinear Noisy OODのPySR・ParFamを標準条件で再探索した。既露出Final 120行の観測RMSEは順に0.06893・0.09025で、どちらも0.15以内。無雑音の独立参照に対するRMSEは分布内60行で0.01005・0.01561、分布外60行で0.06945・0.11567。元表360行の参照を生成式から再計算し、監査の予測列を元行で対応させて各区画のRMSEを独立に照合した。 [元表からの検算](../results/evaluation-verified/check-ood.py) · [条件別の値](../results/evaluation-verified/ood-independent.json) · [図表](../results/evaluation-verified/ood-report/report.html) · [用途監査の集計](../results/evaluation-verified/collection/audit_subsets.csv) |
| 読み手が同じ式と値を取り出せるか | Yachtの自己完結HTML・CSV/TXT・7図のPNG/SVGを発行し、公開CLIで68ファイルを照合した。指定したfold成績図も単独で再読込した。外側foldの凍結式1本を持ち出して元表に再適用し、取り置き70行の予測は保存値と全行一致。 [全件検証と指定読取](../results/evaluation-verified/nested-console.txt) · [受取側の予測](../results/evaluation-verified/predictions/predictions.csv) |

境界試験では、外側目的値だけを変えても内側成績と選択が一致すること、forward分割の同時刻とgap、時系列取り置き誤差の独立計算を確認した。cm入力・m作業座標の例では27行中1行の平方根が無効となり、元ID・無効理由・26有効行と8全行有効群が残り、9群全体のMAEは未確定だった。中断したfoldだけが再fitされ、完了後の予測表を改変すると再開は拒否された。 [交差検証の反例と期待値](../tests/test_validation.py) · [評価・出力・選択の確認](../results/evaluation-verified/evaluation.xml) · [受渡し・単位などの確認](../results/evaluation-verified/related.xml)

MAEが表現可能でRMSEが表現範囲外になる誤差対も公開Studyと比較で確認した。観測 [h, 0]、予測 [−h, 0]、h = 1.6 × 10³⁰⁸ では MAE = h、R² ≈ −7 となり、主指標MAEで代表に選ばれた。個々の残差のうち表現範囲外の値は浮動小数のオーバーフローになる。 [元の反例](../tests/test_data_selection.py) · [公開入口での値と旧設定の拒否](../results/evaluation-verified/metric-boundary.txt)

主評価の173件、関連する振る舞いの57件、診断・発行の25件、collectorの6件が各実行で通った。これらの試験には重複がある。NOAAの再比較とNonlinear Noisy OODの報告を公開CLIで全件照合し、集計の各区画には有効行数、評価行数、実際の指標、観測値、用途閾値が対応した。 [診断・発行](../results/evaluation-verified/diagnostics.xml) · [集計](../results/evaluation-verified/collector.xml) · [NOAAの全件照合](../results/evaluation-verified/noaa-evidence-log.txt) · [OODの全件照合](../results/evaluation-verified/ood-evidence-log.txt)

これらは選んだ条件での手順とソフトウェアの検証である。Yachtの数値は親Trainの船型群から推定したもので、他の船型分布に対する保証や構造同定の証明には独立の根拠が要る。今回は主5手法の精度・時間を総当たりしていない。分割間のばらつきから独立標本の信頼区間も推定していない。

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
