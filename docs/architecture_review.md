# 関数同定基盤の構成

対象: 0.97.0。実行した検証と限界は[現行形式の受入記録](validation.md)に記載します。

## ゴール

観測・変数・単位・既知式・未知関数・制約を一度宣言し、その意味を複数のnative探索、共通評価、代表間比較、保存後の推論まで保つ。予測精度だけでなく、式の成立域、応答、係数と不確かさを、保存された根拠から判断できることを完成条件にします。

PySR / ParFam / TorchSISSO / E2E / PhySOを中心に、目的に適した手法を選びます。全手法総当たりと、あらゆる問題で真式を発見することは完成条件にしません。未対応・無収束・無効値・予算不足は区別します。

## 処理と責務

```mermaid
flowchart LR
    A[公開入力] --> B[prepare: 要求・単位・座標・分割を凍結]
    B --> C[Trainによるnative探索]
    B --> D[Study: 実行schemaと問いを固定]
    C --> D
    H[手入力式] --> D
    D --> E[明示fit・解析・Selection比較]
    E --> F[固定IDの監査と保存]
    F --> I[保存予測器の再利用]
    D --> G[保存証拠の描画]
    E --> G
    F --> G
```

| 所有元 | 決める内容 |
| --- | --- |
| config / problem / data | 公開入力、requirements、元観測、固定分割、Trainだけの準備 |
| units / operators / constraints | 単位の数値換算、演算規則、一度のAST走査による単位とvalue/differenceの判定 |
| coordinates / domains | 元入力と実行座標、凍結換算、定義域と有効mask |
| engines / runner / worker | 能力の静的確認、手法固有の探索、共通候補への変換、job/summaryの一つの発行境界、実行状態 |
| execution_views / equation_evaluation | 候補と評価条件の交差、完全なapplicable_schemaとsubject、数量の問い、数値解析 |
| estimation | 明示的な係数fit、Train・親・要求・座標とのbinding |
| equation_comparison / selection | Selection代表、用途ごとの採否、固定IDだけのFinal・外部監査 |
| hypotheses / model | 凍結schemaでの値とmask、厳格なpredict、現行予測器の保存と再利用 |
| hypothesis_storage | 共通出典・台帳・schemaの変更禁止共有、候補ごとに独立した式・係数・状態 |
| report_data / reporting | 保存された配列・数式・条件の描画。探索・採点・再fitは行わない |

`Prediction.bind`は新しい宣言を解決して固定します。Studyで固定済みのrecordは`Prediction(record, metadata)`として使います。`save_prediction`に第二のschemaを渡す入口はありません。保存後にdomain・単位・式・係数を付け替えるとsubjectの整合性検査で拒否します。

## 数量・予測・共有情報の境界

数量の単位座標とvalue/differenceは同じ後順走査で判定します。目的がroleを要求し、式が確定できない場合はunknownを保持し、単位必須の候補にしません。未知関数の仮引数と出力も同じcoordinate_roleを宣言し、共通slot_schemaから各nativeへ投影します。SI次元探索が数量roleの探索まで保証するとは扱いません。

hypotheses.evaluate_predictionは、固定済みrecordとworking入力から値とmaskを返す唯一の式・入力・target・region評価です。Prediction.evaluateは公開入力と出力単位を扱い、Prediction.predictは同じ結果の無効行を拒否します。scalar ZIPも同じPredictionへbindして実行します。解析側で厳格predictを呼んで無効行を消したり、独自のdomain判定を作ったりしません。

source contextは読込とStudy構築の時点で共有し、変更禁止です。deepcopyしても共有出典は複製せず、式・係数は独立します。保存形式は既存hypothesis_pool1のcontexts/recordsを使い、別cacheやmanifest階層は作りません。

一般質問のCSV/TXTは完全な保存payloadを保持し、条件付き区間だけを区間として表示します。required_analysesは解析の実行完了を要求する条件です。科学的な採否には既存の数量定義・confidence・noise・scope・fit binding、観測支持等を別に照合します。

## 現行形式に一本化する

旧Problem、旧Study、旧Prediction、旧native出力、旧単位resolver、旧監査の読込・補完・移行・再保存処理を持ちません。形式変更後は新しくprepare・探索・解析します。旧結果を守るための試験や説明も維持しません。Problem2は完全な要求宣言、Study6は現行の凍結証拠を必須とします。

元観測、出典・ライセンス、固定splitとFinalの露出事実はデータの根拠です。結果の削除や新規実行で、使ったFinalが未使用になることはありません。実行入力はdataとbenchmarksに集約し、resultsやbuildから借りません。

通常AST schema1と共有式AST schema2は、木と共有定義という現在の構造差です。native依存の固定版向け修正も、その手法を実行するために必要なものは保持します。

## 簡素化しても守る意味

- 同名未知関数と共有係数は全体の元yに対して同時に扱う。別fitや疑似教師への無検証の変換を行わない。
- 元入力座標のAST複雑度、native token数、実行座標の式サイズを分ける。
- 単位不明と無次元、valueとdifference、角度とcycleを分ける。凍結定義なしの古い単位解釈は復元しない。
- hardとsoft、有限点の合格と全域の証明、solver収束と可行性を分ける。無効行を削除しない。
- Trainで探索とfit、Selectionで代表固定、Finalで固定予測を採点する。描画時に選び直さない。
- 係数区間は観測仮定・confidence・scopeと一体で扱い、局所解を全域保証へ読み替えない。

## ベンチマークと処理の所有者

ベンチマークのprepare_inputsは観測表・固定split・problem.json・study-plan.jsonを生成します。探索とSelection比較は通常launcher、Final監査は共通scorerへ渡します。手法別の独自選択・採点・履歴判定は持ちません。固有の科学的検査は共通の保存予測器・監査を入力にする明示解析として区別します。

未開始・失敗の試行にも、同じ共通publisherが要求jobと完全なsummaryを保存します。読込時に欠落を救済せず、比較には失敗状態をそのまま渡します。

Finalの履歴はfinal_historyと保存済みの露出証拠に集約します。別のdevelopment/historicalモードで二重に判定しません。実行コードの同一性はruntime_identityが所有し、prepareもlauncherも同じpayload指紋を使います。

## 拡張と運用

通常launcherは明示したruntime extensionをprepare前に導入し、後続stageで同じmodule/version/source/helper指紋を照合します。実行profileはsearch.runtimesで明示でき、逆引きが複数なら拒否します。hostは拡張の数値moduleをimportしません。

新手法は既存adapterへ接続し、nativeへの実伝播と、元AST・数値・無効maskの独立照合を追加します。単位・分割・比較・保存を別実装しません。新しいworkflowや診断階層を作る前に、既存の所有元で表せるか確認します。

launcherの引数処理、runtime解決、container実行、一試行、実行記録は同じmoduleの関数へ分離します。共通runnerは停止・回収可否・保存整合を所有し、native固有の回収ファイルはadapterだけが扱います。SDKの子processとDockerは所有する対象が異なるため別に管理します。

検証は固定Docker profileを共用します。日付別imageやrun別venvは作りません。sourceのhashを照合してから実行し、`--rm`と既存launcherの停止・所有cleanupを使います。global pruneは通常処理に含めません。

公開入口や形式を変えたときは、その旧実装・専用試験・診断script・説明も同時に撤去します。正本文書は現在の動作だけを説明し、実行記録は結果へ保存します。過去の結果を新sourceの入力や互換仕様へしません。
