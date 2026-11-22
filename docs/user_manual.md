# 関数同定基盤 ユーザーマニュアル

対象: `ml-platform-symbolic 0.97.0` の現行source。実際の実行版はrunのmanifestで確認します。

本基盤は、観測・変数・単位・既知式・制約を共通入力し、複数のnative手法が探した式を同じ条件で評価・比較して、保存後も同じ意味で利用する道具です。式、予測差、応答、係数の成立条件と限界を考察します。**予測が良い式を、真の機構や因果関係と自動認定するものではありません。** ブラウザー入力フォームはなく、JSON/YAMLまたはPython APIを使います。

- 初回利用: 1 → 2 → 3 → 5 → 6
- 自分のデータ: 3 → 4 → 5
- 結果の考察: 6 → 7
- 実装・各手法の制約・出典: [開発者仕様書](developer_spec.md)

[責務と改修状況](architecture_review.md)に現在の構成をまとめています。評価から保存まで同じ適用schemaを使います。旧成果物の読込互換はありません。現行Study6と数量判定policy v4を使います。形式変更後は新たにprepare・探索・評価し直します。[現行形式での実行と検証](validation.md)を確認してください。

## 1. 何をする基盤か

![利用の流れ。入力と条件を固定し、Trainで探索、Selectionで比較。用途採用とFinalは明示的な後段。](figures/workflow.svg)

| 段階 | すること | しないこと |
| --- | --- | --- |
| 入力確認 | 列、ID、単位、domain、split、手法の静的対応、資産hashの確認 | 探索成功やGPU可用性の保証 |
| Train | 前処理の学習、構造探索、係数fit | Selection/Finalを探索教師へ戻すこと |
| Selection | 同じ条件で候補を採点し、表示代表を固定 | 科学的な正解の認定 |
| 比較・出力 | 保存された式、指標、応答、残差の表示 | 描画時の再fit・再選択 |
| 用途採用・Final | 必要な場合だけ判断を固定して最終監査 | Finalを見て選び直すこと |

通常は固定holdout・1seedで開始します。mean/linearは基準比較です。5手法すべてや多seedを毎回実行する必要はありません。基盤評価は[用途ごとの代表7件](../data/README.md)に絞ります。重複する用途のデータは追加評価しません。

## 2. 導入と最小実行

リポジトリ直下で実行します。WindowsホストではPythonのlauncherから**Linux Docker**を使用します。ホストPythonは起動用で、数値計算はコンテナー内です。Dockerが利用できることが前提です。

Windowsで先頭の`python`がMicrosoft Storeのaliasになっている場合は、インストール済みPythonの`py -3.13`等を使います。`--`より後ろの`python`はコンテナー内のコマンドなので、そのままにします。

```powershell
python scripts/run_linux.py --profile core --build -- python examples/basic.py --output results/basic
```

これは小さな合成例の動作確認です。5手法の精度試験ではありません。毎回新しい出力名を使い、完了状態・数式・PNG・CSVを確認します。

| profile | 通常の用途 | 準備 |
| --- | --- | --- |
| `core` | 入力確認、基準モデル、共通評価と表示 | `--profile core --build` |
| `classic` | PySR、ParFam、TorchSISSO、PhySO | `--profile classic --build` |
| `e2e` | E2E Transformer | imageと固定モデル資産 |

classicの準備例:

```powershell
python scripts/run_linux.py --profile classic --build -- python -m ml_platform_symbolic --version
```

E2Eを使うときだけ、利用条件を確認して資産を明示取得します。

```powershell
python scripts/run_linux.py --profile e2e --build --setup-network --output-root pretrained -- python scripts/setup_e2e_assets.py
```

設定に `"model_assets":{"e2e":{"manifest_file":"pretrained/e2e/manifest.json"}}` を指定します。通常探索がモデルを自動ダウンロードすることはありません。

launcherはプロジェクトを読取専用、指定出力先を書込可能にし、通常探索のネットワークを無効にします。現行のCPU上限は4、メモリ既定は10gです。必要なら `--memory 8g` のように明示します。これは必要メモリや完走の保証ではなく上限です。初回buildにはネットワークとディスク容量が必要です。全profile/GPUのclean buildを一括確認済みとはしません。

sourceを更新した後は、使うprofileを`--build`で更新します。通常launcherは実行前にimage内common packageの版とPython/Julia/HTMLのhashをcheckoutへ照合し、不一致なら計算せずbuildを案内します。coreとclassic/e2e等の異なるcommon版も混ぜません。途中で実装を変更した場合は新しいrunとして実行してください。検査結果は既存のcontainer_execution.jsonのsource/runtimesに保存します。

## 3. データと設定

### 3.1 最初は同梱の入力例を確認する

```powershell
python scripts/run_linux.py --profile core -- python -m ml_platform_symbolic validate examples/input/input_demo.json
python scripts/run_linux.py --profile core -- python -m ml_platform_symbolic engines pysr
```

[input_demo.json](../examples/input/input_demo.json) はCSV・splitと組で使うlinear/filter例です。単位変換と入力確認の例であり、制約付き探索の主例ではありません。`engines NAME` で受理するoption名と能力を確認できます。

`inputs_valid` は共通入力と実装済み静的検査の通過です。ライブラリ起動、checkpointの実行、探索完了を意味しません。`blocked` は表示された理由を修正して再確認します。validateはFinalの整合性も検査しますが、予測・採点はしません。

通常launcherとPythonの`run_discovery`は同じ保存reviewの阻害理由を使います。静的に実行できない要求は`blocked`、nativeは`not_started`として残り、`allow_partial_engines`が後続処理へ進むかを決めます。workerも利用可能な静的検証をnative探索前に行います。外部adapterの検証が`not_available`なら、その部分は未検査です。resolved optionsは要求設定、native metadataは実際の実行記録として読み分けます。

### 3.2 自分のCSVで変更する箇所

| 項目 | 指定する内容 | 注意 |
| --- | --- | --- |
| `data.local_path` | CSVの場所 | 相対pathは実行directory基準 |
| `data.feature_columns` | 入力列名の配列 | 順序も固定。target、ID、groupを除く |
| `data.target_column` | 目的変数1列 | 現行の通常予測はscalar出力 |
| `data.units` | CSV数値の単位 | `null`は未知、`"1"`は無次元。別の宣言 |
| `data.coordinate_roles` | `value` / `difference` | 絶対値と差分を区別。式の意味を確定できなければunknownを保持 |
| `data.domain` | 列ごとの `[下限,上限]` | 新規入力はCSVの単位。観測範囲と別 |
| `split.file` | `sample_id,partition` のCSV | 全IDを過不足なく一度ずつ |
| `split.group_column` | 実験・設計・個体等の群 | 同じ群を複数partitionへ分けない |
| `search.engines` | 使用する手法 | 選択しない手法のoptionsは置かない |
| `search.engine_options` | 手法名ごとの個別予算 | 共通条件と混ぜない |
| `requirements` | 演算、複雑度、単位、既知式、応答条件 | 手法ごとの対応を確認 |

CSVに一意な `sample_id` を付けます。先頭ゼロを含むIDは文字列として保持されます。数値はround_tripで読み、FloatをCSVへ保存した後も同じ数値へ戻します。数値の空欄、非有限値、重複列、ヘッダ幅を超える余分なフィールドは自動修復や行削除をせず拒否します。JSONの重複キー、NaN/Infinityも拒否します。UTF-8 BOM付きJSONは使用できます。

固定splitは `train` / `selection` / `final` を使い、いずれも空にしません。固定splitがなければ次を指定できます。

```json
{"split":{"method":"group","group_column":"batch","seed":42,
          "valid_size":0.2,"selection_size":0.25}}
```

`valid_size` は全群のうちFinalへ割く割合、`selection_size` は**Finalを除く残りの群**に対する割合です。群数の切上げと群サイズにより行数割合は一致しません。validateで件数を確認し、prepareで凍結します。

### 3.3 範囲を区別する

- **Trainの観測範囲**: 何を学習したか。予測の許可範囲ではありません。
- **`data.domain`**: 予測を有効とする宣言範囲。外側の点は無効として保持します。
- **応答条件点**: 値や傾きを検査・制約する明示的な有限点。
- **独立監査点**: 探索へ渡していない確認点。探索条件点の再確認と区別します。

外挿性能を調べる点は、Train範囲の外でも宣言domain内に置きます。domain外での拒否は精度試験ではありません。入力mapや単位変換を使う場合も、元の領域と全差分点を保持します。

affine chartで次元を減らす根拠は、許容幅atol=0の厳密な等式だけです。さらに、宣言したforward/inverseで、単位換算後・chart直前の数値へ完全に戻る必要があります。戻らない点は無言で面へ投影せず拒否するため、可逆な座標を選ぶか入力次元を保持してください。atolが正なら帯域内の観測差を保持し、厳密な面へ投影しません。領域membershipは単位換算等の丸めを含む数値判定であり、それだけを次元削減や厳密実数集合の証明にしません。列順・単位・roleとforward/inverseの整合を保存時にも検査します。

## 4. 手法・条件・予算を選ぶ

### 4.1 5手法の役割

以下は試す順序を決める目安で、性能順位ではありません。原理・公式資料と実装上の限定は[仕様書の手法比較](developer_spec.md#4-5手法の原理と接続)を参照してください。

| 手法 | 試す理由 | 主な弱点・確認点 | 個別設定の例 |
| --- | --- | --- | --- |
| PySR | 式木の広い組合せや未知関数を探索 | 計算量・乱数・演算文法に依存 | `niterations`, `populations` |
| ParFam | 多項式・有理式・指定関数族の係数探索 | 指定族の外は探せず、非凸fitや初期値に依存 | `degree`, `maxiter`, `repetitions` |
| TorchSISSO | 少数の記述子で説明する疎な式 | 特徴展開のメモリ、screeningの取り逃し | `n_expansion`, `n_term`, `k` |
| E2E | 事前学習モデルの提案を比較に加える | 学習分布・モデル資産に依存。CPU、1〜10入力 | `beam_size`, `n_trees_to_refine` |
| PhySO | 単位情報を式生成へ使う | 自由定数の単位catalog、生成長・RAMに依存 | `profile`, `epochs`, `max_n_evaluations` |

結果の探索範囲欄では、要求した元AST上限と、保存された関数族の採否・fit状態を確認します。予算で除外された族、未実行、有限fitなし、有限結果ありを区別し、有限fitをsolver収束とは読みません。未実行・未記録の情報は推測しません。

共通形式でも探索空間は同一になりません。比較には同じデータ・分割・評価条件を使い、各手法に適した予算と実際の使用行数を記録します。一律の短いtimeoutだけで精度限界を判断しません。

### 4.2 通常設定の変更例

evaluationはmodeだけを指定します。表示代表は手法/seedごとの適格・有限Selection RMSE最小で固定し、同率はID順です。係数の再推定は明示fit、採用条件はstudy plan/chooseへ指定します。evaluation内の選択・fit用設定は受理しません。

次は既存の完全設定に入れる**部分例**です。

```json
{"search":{"engines":["pysr","parfam"],"seeds":[42],
  "max_wall_seconds":300,"candidate_pool_policy":"all",
  "allow_partial_engines":true,
  "engine_options":{"pysr":{"niterations":100,"populations":8},
                    "parfam":{"degree":2,"maxiter":100,"repetitions":2}}}}
```

`max_wall_seconds` は各engine/seedの上限です。数値は書式例で、推奨品質を保証しません。`all` はexport上限で候補を隠れて削らない指定です。意図的な候補数制限には `pareto_diverse` と上限を明示します。`allow_partial_engines` は未完了を残して比較する指定で、別手法による救済ではありません。

PhySOの既定 `lightweight` は小予算の設定です。通常用の `config1` / `config2` では有限の `epochs` または `max_n_evaluations` を明示します。例えば `{"profile":"config2","epochs":50,"max_n_evaluations":100000}`。これは予算例で、精度・RAMの推奨値ではありません。`max_time_step` の変更は探索条件自体の変更です。

E2Eの `max_train_rows` 既定1024は資源guardです。`null` は全Train利用の明示指定であり、200点のbagサイズと総行数上限は別です。モデルへの重み再学習は行いません。

### 4.3 単位・既知式・応答条件

| 要求 | 意味 |
| --- | --- |
| `allowed_operators`, `max_nodes` | 使用演算と、元入力座標に展開した式のASTノード上限 |
| `allowed_variables` | 使用を許す元列名。手法別の探索入力制限を確認 |
| `require_units` | 共通評価で単位適格性を要求 |
| `unit_search:true` | 探索時にも単位を利用する必須要求。非対応なら事前拒否 |
| `fixed_constants` | 値とunitを固定し、fitで変更しない定数 |
| `equation_template` | 固定外枠、未知slot、固定/自由/共有係数の宣言 |
| `required_responses` | 指定点での値範囲や有限差分の符号等 |

`require_units` だけでは全手法が次元制約付き探索になりません。ParFam/E2Eの一般的な単位誘導は未対応です。未知単位を偽のunit1へ変えて実行しません。

未知が含まれていても、既知の単位・数値尺度の矛盾は不適格です。`require_units:false` は矛盾を許す指定ではありません。既知の差分に無次元scalarを掛けた意味は、係数の左右・固定/自由/共有によらずdifferenceです。その他の未知roleや単位は推測で補いません。

単位名はAstropy 7.2.3で解決します。電気・物質量も共通入力で使えます。例えばCSVの電流がmA、時間がms、電荷がuCなら、`data.units` にその単位を宣言します。内部ではA・s・Cへ換算し、公開入力・予測結果では宣言した単位を保持します。新規入力はこの形式だけです。`source_units`は内部の凍結記録であり、公開入力では指定しません。`V/cm`、`mA/cm^2`、`Ohm.m`、`cm^-3`、`mmol/g`、`mTorr`も使用できます。単位名、換算と未知の解釈は結果へ保存され、再読込でも保持されます。

`eV`はエネルギー、Kは温度です。相互関係にはボルツマン定数等の既知式を明示します。sccmは基準温度・圧力を明示した既知式で扱います。標準条件を推測しません。Hzとrad/s、絶対温度と温度差も別に宣言します。dBm等の非線形座標は現在の単位換算では未対応です。

形が完全に既知で係数だけ未知なら `known_form`、一部の関数が未知ならtemplateを使います。[Python例](../examples/partial_equations.py)から始めてください。templateはworking座標の `x0,x1,...` 順で記述します。CSVのcmをmとして使わないようvalidateの変換を確認します。同じslot名は同じ関数・係数を共有します。

PySRでは各slotの `allowed_operators` を個別に指定できます。複数slotや同じslotを異なる引数で呼ぶ式では全体の元の観測値に対してfitします。自由外側係数は既定で宣言した `value` から開始します。`bounds: [0.8, 1.2]` は両側閉区間、`bounds: [0.8, null]` は下限だけです。値を一点に固定する場合は `trainable: false` を指定します。`template_parameter_initialization: native` は無境界のときに使えます。手法ごとの既知外枠と制約の対応範囲は仕様書の該当節を確認してください。

E2Eの固定アフィン外枠は、working各量が明示unit1で、全入力を同じ順序で受ける単一の未知関数に対応します。無次元量をCSVで百分率として記録している場合は、`data.units`に`pct`を宣言し、working単位は`1`へ換算されます。同じ未知関数を繰り返し呼ぶときも、保存式は係数を共有し、元座標の `max_nodes` は外枠と展開後の全呼出しを数えます。既知項が入力に依存するときは、その有限性を確認できる入力範囲を宣言してください。

TorchSISSOの `dimensional: true` では、実際に探索へ渡す列の基本次元の有理線形結合で目的次元を表せることが必要です。例えば速度だけから長さを予測する設定は事前検査で止まり、速度と時間を渡せばこの条件を通ります。既知外枠がある場合は、未知関数の仮引数と出力の次元で判定します。

同じ1引数の未知関数を異なる2変数に適用する固定外枠 `b(X)+a*(h(x_left)+h(x_right))` も指定できます。2回とも同じ固定非零係数を使い、同じ記述子と係数を共有します。倍率が入力に依存する場合や呼出しごとに異なる場合は、手法ごとの対応範囲を確認してください。

known_formはTrainの元の目的変数に対して自由係数を推定します。明示fitも準備済みのhard/soft/filterを継承します。hardは制約付き推定、softは宣言した応答罰則、filterは推定後の確認です。固定係数は保持し、native探索の係数推定と明示fitの推定器は別に記録します。

応答条件の部分例:

```yaml
requirements:
  required_responses:
    enforcement: hard
    points: [{x: 0}]
    bounds: [0.99, 1.01]
search:
  response_mode: search
```

新規要求の既定は `search` / `hard` です。条件を探索の生成・fitness・係数fitのどこへ渡すかは手法ごとに異なります。softに対応しない手法は拒否します。`filter` は明示した事後判定対照です。要求を満たさない実装へ無言で切り替えません。

全入口の共通評価で、式と宣言単位から係数次元の一意性と積・比の関係を保存します。native書出しは一意な単位だけを補完しますが、manual/fit等の宣言を表示目的で書き換えません。例えばy=a+b*c*x（x:1、y:m）ではaと積b*cがmでも、b/c各個の単位は未確定です。parameters.csvの宣言unitとdimensionally_implied_unitを分けて読みます。部分情報だけで全体の単位を合格にしません。合成量の単位も元式から一意に定まる場合だけ使い、物理係数の数値識別とは区別します。PySRの既知式では、slotと外側係数の単位を全て宣言すると、全体式の探索fitnessへ単位条件を適用できます。

微分条件は方向またはfeature、order、step、tolerance、pointsを明示します。全入力列を含む有限点を指定し、差分stencilもdomain内に置きます。任意の条件点生成には `sampling` が使えますが、Sobol点や全頂点も連続領域の保証にはなりません。設定詳細・E2Eの限定的な区間証明は仕様書を参照してください。

応答の指定点・差分stencil、自動生成された有限domain点、E2Eの任意の限定区間分母検査は別の証拠です。点検査の合格から連続単調性やIEEE有限性を推論しません。必須検査の失敗は既存の用途判定に反映されます。未確認・unknownはその性質の不成立を断定する情報ではありません。合否・採用可否は既存のrequired条件と適格判定に従います。

角周波数と通常の逆時間の和など、量種が未確定の式はunknownを保持し、単位必須では適格代表に入りません。soft応答尺度はinput_map前の問題座標とTrainから決めます。有限点の合格は物理機構や全域の保証ではありません。[責務と成立条件](architecture_review.md)

prepare後に単位・条件・予算を部分的に差し替えることはできません。変更時は同じ固定splitを用いた別prepare・新しいrunにします。

単位の次元が一致していても、明示したvalue/differenceを式から確定できない場合はunknownです。require_unitsを指定すると、その式は適格代表になりません。未確定を合格へ補ったり、係数がたまたま0であることから意味を推測したりしません。

## 5. 探索と比較を実行する

```powershell
python scripts/run_linux.py --profile core -- python -m ml_platform_symbolic validate my_problem.json
python scripts/run_linux.py --config my_problem.json --run-dir results/my_run/calculation --compare
```

`my_problem.json` は自分の完全設定です。`my_run` は未使用名にします。directory名は任意で、比較出力は指定runの`outputs/`です。既定出力rootは `results` です。探索だけなら `--compare` を省略します。コードを更新した場合は `--build` で選択した実行イメージを更新します。

通常起動は全手法の静的入力確認と実行イメージの解決を探索前に行います。`allow_partial_engines: true` の場合は手法固有の阻害を記録して残りを実行します。停止・未実行・候補なしは `calculation/discovery_results.csv` で確認します。`requirements.allowed_variables` を指定した主5手法では、許した列をnativeに渡し、共通の領域・単位・式の評価は元の問題に戻して行います。座標変換やtemplateとの一部の組合せは事前に拒否されます。

評価目的を指定するときは通常コマンドに `--study-plan plan.json` を追加できます。単位、Selectionの観測ID、領域・スライス、層ラベルの設定は探索前に検査します。例えばSelectionに実在する順序付き観測IDで変化量を評価する設定です。

```json
{
  "purpose": "response_comparison",
  "question": "設定変更前後の観測差を式は再現するか",
  "response_validation": {
    "pairs": [["before-01", "after-01"]],
    "tolerance": {"value": 0.5, "unit": "N"},
    "scope": "同一装置で事前に指定した変更前後"
  },
  "final_history": "unknown"
}
```

この計画は観測差の共通評価に使います。探索の目的関数と標準の手法別代表規則は別に保存されます。`tables/paired_response.csv` に比較した変化量の誤差と許容差が出ます。新規studyの `regions`、`slices`、`derivative_steps` はCSV側の列・単位を使用します。組成など入力を単独で動かせない場合は、実行可能な方向を指定した応答経路を使います。

**構造を制限した式を比較する。** 全式と一つの入力を使わない式を、それぞれsourcesのmanualで宣言します。保存係数のまま比較する場合はそのIDを使います。再推定する場合はfitで別候補を作り、新しいstudyのsourcesへ `{"derived": "fit/fit_0.json"}` を追加します。同じprepared_runを使い、列順・量・座標・Train・要求のbindingを保ちます。least_squaresは元のhard/soft/filterを継承し、旧response_constraintsフラグによるhard上書きは受け付けません。Studyだけに追加した条件は事後確認です。bindingのないderivedは受理しません。

`compare --pair-id ID` を候補ごとに指定すると、同じSelection行で比較できます。`choose --audit-id ID` を必要な候補ごとに指定して監査対象を固定します。`choose` の `--id` を省くと採用は保留のままです。`audit STUDY --decision CHOICE --run-dir AUDIT` は固定した候補をFinalで採点します。別の観測表で確認する場合は `--external REQUEST.json` を使います。`outputs COMPARISON --decision CHOICE --audit AUDIT --output OUTPUT` で `tables/audit_metrics.csv` を読み出せます。入力が連動するデータでは複数の式が同程度に当たるため、入力の組合せが異なる観測も使って、結論が成立する範囲を確かめます。 [外部観測の宣言](../benchmarks/README.md#別の観測表で固定代表を監査する)

監査では、比較に保存され、かつ両方のIDが `--audit-id` に含まれるペアを引き継ぎます。`tables/audit_pair_rows.csv` で観測IDごとに入力、左右の予測、左−右の予測差と二乗誤差差を確認できます。二乗誤差差が正なら、その行で左の式の誤差が大きいことを表します。`tables/audit_pair_metrics.csv` には全体・群・層・領域・Train範囲別の件数と差を出します。全行で予測できない区画は共通有効行だけで採点せず、欠測と理由を残します。

観測が足りないときは、既存のstudy planの `slices` に、変える列・調べる値・ほかの全列の固定値を公開単位で指定できます。`tables/slice_pair_rows.csv` で、どの入力条件で固定した式の予測が分かれるかを確認します。この表は観測値を結び付けていない指定点での予測差です。観測誤差、現場でその条件を再現できるか、項の因果的寄与はそれぞれ別の証拠が要ります。

感度解析の自動刻みは、Trainの尺度・宣言domain・数値の表現可能性から決めます。hとh/2が整合せず、または丸め誤差が支配する微分は欠測と有効maskを保存します。値が出ないことをゼロ感度と読み替えません。明示する `derivative_steps` は公開入力単位の有限差分幅です。自動刻みと明示した有限差分の意味を区別します。

係数が区別できるかを調べるときは、`parameter_evidence_ids` に対象IDを入れます。`metadata/report.json` の候補ごとの `local_parameter_identifiability` を、同じIDの断面・観測比較と照合できます。局所感度のrankは保存された係数とSelection入力で得た値です。

公開データを使う場合は、比較を始める前に明示取得・分割を準備します。

```powershell
python scripts/run_linux.py --profile core --setup-network --output-root data -- python scripts/prepare_validation_data.py --dataset yacht --out data
```

取得utilityの `--dataset` を省略するとYachtだけを対象にします。既存source.zipを使うときは `--offline` を追加し、ネット取得をしません。比較途中で既存表・splitを上書きしないでください。metadata.jsonに出典、source/table/split SHA、派生列・群の定義を記録します。列の厳密一致から作る群は、実際の船型/実験IDの独立性を保証しません。既露出/履歴不明のFinalと事前学習重複unknownを保持します。

公開入力の出典はUCIの [Yacht](https://archive.ics.uci.edu/dataset/243/yacht+hydrodynamics)、[Airfoil](https://archive.ics.uci.edu/dataset/291/airfoil+self+noise)、[Concrete](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength)（CC BY 4.0）です。Yachtは無次元、Airfoilのtarget dBは圧力Paと同じ次元ではありません。Concreteは配合kg/m³・材齢day・target MPaです。比較に通すため偽の単位を付けず、単位から未知機構を推定しません。

5手法を使う実例は [benchmarks/yacht/main.json](../benchmarks/yacht/main.json) です。データ・固定分割・classic/e2e/core image・E2E資産を準備してから実行します。

```powershell
python scripts/run_linux.py --config benchmarks/yacht/main.json --run-dir results/yacht-main/calculation --compare
```

この設定は開始例で最良設定ではありません。全手法が実行記録にあることを確認し、未実行・候補なし・不適格・partialを成功数へ混ぜません。

## 6. グラフと結果を読む

### 6.1 最初に開く場所

```text
results/my_run/calculation/outputs/
  README.txt      手法の実行状態、候補数、適格性、固定代表の指標
  equations.txt   代表式、依存変数、係数の役割、成立条件
  figures/        PNG/SVG、独立した数式画像
  tables/         指標、適格性、係数、制約、図の元CSV
  metadata/       表示JSON、出力hash、描画できない理由
```

まず `README.txt` で実行状態と適格性を読み、代表式・観測差へ進みます。問題、候補、study、comparisonは指定run直下に残ります。通常比較は共通Selection RMSEで手法/seedごとの適格な表示代表を固定します。全候補と全精度係数は計算記録と詳細表に残ります。`equations.txt` と `interpretation_conditions.csv` では、分母や対数引数などの成立条件ごとに、依存する入力・係数と観測点で確認した範囲を読めます。任意の項分解や係数プロファイルは、必要な対象IDと問いを明示して `evaluate` で追加します。条件は `-1 <= operand <= 1` と `-1 < operand < 1` のように開/閉境界まで表示します。公開入力のpctならoperandを0.01*xと表しますが、値・閾値・距離は表に記したworking量です。入力の換算と全体出力の換算を混同しません。

`selection_pair_rows.csv` には同じSelection観測での予測差、`selection_pair_groups.csv` と `selection_pair_segments.csv` には群・層・範囲別の集計が入ります。予測差RMSは式どうしの予測の隔たりです。符号付き対応MSE差は同じ観測に対する二乗誤差の左−右で、正なら右の式の誤差が小さくなります。`simpler_alternatives.csv` は同じ手法とseedで適格な小さい式を見つけるための表です。用途上意味のある差を検証するときは、対照式・範囲・改善幅を先に定め、固定した式を後続観測で採点します。

入力の組合せがTrainの観測からどれだけ離れているかを調べるには、study planに `"input_distance": true` を指定します。元の公開入力ごとにTrainの最小値から最大値の幅で尺度を揃え、最も近いTrain点までの無次元距離を計算します。`input_distances.csv` でSelectionと読み込んだFinal・外部監査の距離を観測IDで確認でき、Selectionの同行ペア表にも距離が入ります。Trainで一定だった入力の変化は別欄、計算できない距離は区分付きの空欄です。距離の値はTrainの観測設計と密度に依存するため、予測の妥当性や採用には別の証拠を使います。

適用条件ごとの外れを確認する場合は、比較前にstudy planの `strata_column` に条件を記録した観測表の列名を指定し、許容RMSEを `engineering_tolerance` の `value` と `unit` で指定します。固定代表をFinalか外部観測で採点すると、全体、指定層、Train各軸の範囲内外ごとにRMSE、有効予測率、判定を確認できます。範囲区分は実行座標に基づきます。採点した観測で代表を変更したり係数を再fitしたりしません。

実測の時期や設備をまたいで検証する場合は、観測データの訪問・試験・装置などの実際の識別子を用意し、`split.group_column` と固定分割を指定します。Final採点要約の区画別行数・群数で指定どおりの割付を確認できます。図表作成が失敗した場合は、完了済みの `test/` と元の比較を指定して再出力できます。新規監査は保存時のハッシュで、予測配列に加えて誤差・件数・履歴・証拠区分も照合します。 [Final採点の実行例](../benchmarks/README.md)

比較後に別のロットや時期の測定を得た場合は、元の比較と別の観測表を `benchmarks/score.py --external` に渡します。元の式、係数、許容RMSE、層の定義で評価します。外部表のsample ID、群、測定量・単位を確認し、凍結した目的変数の宣言範囲から外れる観測がある場合はそのIDを示します。公開単位に変換しきれない表示値は欠測として記録され、保存指標は作業単位で参照できます。 [外部観測監査の実行例](../benchmarks/README.md#別の観測表で固定代表を監査する)

対照に対して用途上意味のある改善幅を確認する場合は、比較前のstudy planに次のように指定します。`region` は既存の名前付き領域です。`all` が既定の領域名です。監査では同じ領域の全行で「対照RMSE − 候補RMSE」を計算し、`summary.csv` の `comparison_*` 列に出します。行が空、または有効な予測が揃わない場合は判定を保留します。改善幅の判定と絶対RMSEの許容値はそれぞれ読んでください。

```json
{"prediction_comparison":{"reference":{"engine":"linear","seed":43},
 "region":"all","minimum_rmse_improvement":{"value":0.1,"unit":"K"}}}
```

### 6.2 図ごとの見る点

| 図 | 読み方 | 読み違えないこと |
| --- | --- | --- |
| 誤差と複雑度 | 横軸sourceノード数、縦軸Selection RMSE。左下ほど小さく誤差が低い | native token数やnative lossとは別。不適格印と欠測を確認 |
| 観測値対予測値 | 対角線からのずれ、端の外れ、偏りを見る | 実際の共変量での散布図。固定条件の応答曲線ではない |
| 残差 | `観測−予測` の零線からの偏り、曲がり、ばらつきの変化を見る | 横軸を確認。時系列や因果関係と推定しない |
| 応答 | 他変数の固定条件、基準点、方向、無効点を確認 | 曲線の滑らかさや指定点passは点間保証ではない |
| 代表間の差分 | 同じSelection行・群で予測が異なる箇所を見る。明示pathがあれば固定条件の応答差も確認する | 観測行の差と共通経路の差は適用条件が異なる |
| 数式・係数 | 単位、固定/自由/従属/共有、外枠とslotを確認 | 未知補正関数と観測残差は別 |

共通pathが保存されていなければ代表間応答図は作れません。Finalは保存済みの証拠があるときだけSelectionと別図で表示します。長い式は数式画像と完全式TXTを使い、図内の省略表示をそのまま計算式として転記しません。

RMSEは大きな誤差を強く反映し、MAEは絶対誤差の平均、R²は基準に対する相対指標です。単位・partition・重みが同じ場合だけ比較します。finite率、制約適格性、sourceノード数、native収束状態も別々に確認します。無効行を除いた見かけの精度改善を成功としません。

### 表示の約束

単一系列は黒、多系列は手法に対応する色を使います。応答の線種は凡例と対応します。観測対予測は同じ軸範囲・等アスペクトで、一致線が45度になります。ノード数は整数目盛です。

RMSEの正値が100倍以上に広がる場合は対数軸を使います。ゼロ混在時は最小正値まで線形、その上を対数とし、その尺度を図に明記します。ゼロを微小値へ置換しません。大きな基準値の微小差はoffset表示を確認します。全候補図で良好な式の細差が見えにくい場合は、代表図と数値表を読みます。

×は保存されたチェックによる除外で、探索timeoutと同義ではありません。欠損・無効点をまたいで線をつなぎません。pair差分の符号は図のleft minus rightを確認します。比較の反例点は名前付き公開入力と単位、元のworking点と列・単位を併記します。公開座標へ換算できない点は理由とともに欠測として示します。長い軸名や高次元条件が省略される場合も、完全な単位・条件・失敗理由は併記TXTへ残ります。

### 6.3 再描画

```powershell
python scripts/run_linux.py --profile core -- python -m ml_platform_symbolic outputs results/my_run/calculation/comparison --output results/my_run-redraw
```

既定の表示対象は保存した代表IDです。`--show ID` は今回の表示だけを指定し、`--no-figures` は式/表のみ、`--html` は任意HTMLです。描画は保存値を参照し、別の新規directoryへ出力します。

## 7. 採用・解釈・保存

通常は探索 → study → compare → outputsで止めます。用途へ採用する場合だけ、目的・範囲・許容値・理由を先に固定して `choose`、必要な独立校正、`finalize` へ進みます。`--retain` は保留です。

| 用途 | 判断する内容 |
| --- | --- |
| `local_prediction` | 固定した予測器、独立校正、同じ予測区間と判断の対応。Finalで選び直さず、露出履歴と独立支持を区別 |
| `parameter_interpretation` | estimand、単位、観測モデル、fit参照。固定Xの区間を潜在物理係数の保証にしない |
| `response_comparison` | 明示した順序付きペアの観測差と予測差。ペアの独立性や因果性を推定しない |

用途判断には、その時点のFinal露出と用途の範囲を保存します。標準holdoutのStudy作成後にFinalを開き、同じ比較から選び直す判断は、独立支持なしに採用へ進めません。別の独立観測による校正は、予測器を固定してから行います。当初から既露出のデータで行う判断は、観測上の探索的な判断として読み、未使用Finalによる確認と区別してください。保存表示は判断時点と現在の露出を分けます。

予測用途のfinalizeは採用した1件を共通監査で採点し、保存した予測・有効mask・指標から要約を作ります。Finalで再選択・再fitせず、要約作成のための再採点もしません。Finalのない保存や、係数・応答の用途へFinal採点を追加しません。

`a*x+h(x)` のhはaの変更を吸収し得ます。`f(x)+g(x)`にも分解の自由度があります。良い予測と成分名だけでは係数・成分を一意に解釈できません。独立した入力変化、追加測定や基準条件が必要です。局所Jacobianのrankも大域識別性ではありません。

係数や合成量の区間を求めるときはlikelihood_profilerで、対象ID、観測誤差、信頼水準、有限のscan範囲、量の定義・単位・計算範囲を明示します。固定Xのconditional_modelには既知Gaussian sigmaを使います。latent_relationは、既知の独立・等分散x/y誤差を宣言したaffine式と、その意味を保持した保存fitが対象です。非線形EIVや相関誤差へ自動で拡張しません。

問いはStudyの`questions`へ一度宣言します。量の定義・単位・信頼水準・観測モデル・scopeを固定し、解析はそのidと有限のscan範囲、計算予算だけを受けます。`parameter_ranges`、解析optionsのsigmaや直接式定義は新規受付から削除しました。採用幅は別の`quantity_tolerances`へ置き、採否基準のない探索的な問いも同じ形式で実行できます。

入力・sourcesを設定したplanで、自由係数a（N/m）の問いを作る例です。scopeの`local_numerical`は局所数値区間、`full_parameter_domain`は宣言した係数可行集合全体を要求します。後者も全入力領域での法則や有限標本の被覆保証を意味しません。

```python
from ml_platform_symbolic import create_study, evaluate_equations
from ml_platform_symbolic.question_results import conditional_request

plan['questions'] = {'slope': {
    'unit': 'N/m',
    'request': conditional_request(
        {'expression': 'a'}, confidence_level=0.95,
        observation_model={'family': 'iid_gaussian_known_sigma', 'sigma': 0.05, 'unit': 'N'},
        scope={'extent': 'full_parameter_domain'},
    ),
}}
plan['quantity_tolerances'] = {'slope': {'unit': 'N/m', 'max_width': 0.1}}  # 採用幅が必要な場合だけ
study = create_study(plan, run_dir='precision-study')
analysis = evaluate_equations(
    study, 'likelihood_profiler', run_dir='precision-analysis',
    options={'ids': ['line@manual'], 'quantities': [{'id': 'slope', 'range': [0, 4]}]},
)
```

異なるsigma等を仮定する感度検討は別qidへ宣言します。問いを変更・追加するときは同じpreparedと候補を参照した新Studyを作り、既存Studyを更新しません。式と`prediction_at`は一方だけを指定します。保存後に問いの定義やscopeを付け替えません。

既定は区間端点だけを計算します。独立自由係数のprofile曲線も必要なら、該当する`quantities`の項へ`'step': 0.1`等を明示します。刻みはその問いの出力単位です。単位や係数名から固定刻みの大量の曲線点を自動生成しません。固定・共有係数や一般の合成量にcurve stepを指定した場合は、対応する曲線へ代替せず拒否します。

曲線の有無で問いの単位・観測仮定・scopeは変わりません。係数が初期値ゼロで物理boundsを持たない場合も、内部の数値尺度をTrainの感度と既知の観測誤差で調整します。調整できない場合の基準尺度は識別性や区間成立の証拠ではありません。尺度を作るために物理boundsを追加する必要はありません。尤度閾値より先に宣言した係数境界へ到達する場合は、その境界で閉じる区間として検査します。識別不能や無効な予測は別に残します。

端点は局所計算の結果と、係数にaffineな固定構造・既知Gaussian誤差・affine条件/量について独立に全範囲を確認した結果を区別します。入力基底はx²やexp(x)でも構いません。個別係数が識別できなくても、その和などは識別できる場合があります。未対応・未確定をゼロ幅と表示しません。保存された前提・scope・fit参照は通常のtables/quantities.csv、equations.txt、任意HTMLで確認できます。

維持する公式受入は[tests/cico_acceptance.py](../tests/cico_acceptance.py)です。過去のresults内driverは当時の入力仕様と実行結果であり、現行の実行入口にはしません。

target support/hard応答付きの区間と既知誤差affine familyのlatent区間は、全OS共通のSciPy SLSQP拡張を使い、同じ条件を最適点と端点へ適用します。一般hard条件のないconditionalは公式Julia LikelihoodProfiler/CICOを使います。環境エラーによるsolver切替ではありません。native rawを保持し、対応するθ-affine族の全係数範囲は共通の独立確認として補足します。soft罰則は観測尤度ではないため区間評価を拒否し、filterは事後確認のままです。

公式経路は`--profile equation-evidence --build`と通常launcherを使います。維持対象のnative試験は、image内installed source、独立な区間参照値、周期係数のfull保留/local採用、ゼロ初期値、曲線指定、係数境界、係数結果・派生fitの保存再読込を担当します。scan限界と計算予算不足は採用へ進めません。[現行形式での実行と検証](validation.md)を参照します。固定環境と問いの受入であり、主5手法全体の性能評価ではありません。

区間の狭さだけで採用せず、保存thetaからの端点値、元の条件、Trainと量の定義へのbindingを確認します。full結果のendpointsは元Float演算の誤差も含む外側範囲、numerical_endpointsは元式・元条件で可行な計算点です。証明用の外側集合の最適点とは区別し、精度判断は外側幅を使います。Float差分がゼロでも固定量と認定しません。新しい推定方針はv3で、TXT/CSV/HTMLにinference_policy_versionを保存表示します。現行v3以外の成功したprofile質問は読み込みません。scan端、係数境界、可行領域境界、尤度閾値交差を区別し、非線形量の局所停止や量が動かない計算をゼロ幅の証明にしません。[尤度評価の方式と確認範囲](developer_spec.md#35-条件付き尤度と端点の根拠)

同じstudyへ添付した複数解析の数量は、一括実行した場合と同じ定義・binding・scopeで比較します。解析参照を保持するため、別fitや異なる区間を同名だけで上書きしません。

`--compare`は予測器を自動保存しません。明示decision付きfinalizeは、scalar・ensemble・implicitの予測を同じ`Prediction`で保存します。成果物`model_bundle`は`prediction.json`を指し、`load_prediction`で再読込します。portableなscalar式の推論には探索native/checkpointは不要です。

```python
from ml_platform_symbolic import load_prediction

predictor = load_prediction(result.artifacts['model_bundle'])  # finalizeの戻り値
values = predictor.predict(frame)  # 宣言した列・公開単位のDataFrame
```

評価済みの候補は、変数とtargetのdomain、単位、入力map、換算を一つの`record.applicable_schema`に保持します。評価・fit・監査・校正・保存後のPredictionは同じ固定値を使い、保存時に広いschemaを渡して適用範囲を拡大できません。

新規のgeneric宣言には`ml_platform_symbolic.hypotheses`の`Prediction`と`save_prediction`を使います。`Prediction.bind(record, schema)`で固定してから`save_prediction(path, prediction)`を呼びます。現行Studyの固定recordは`Prediction(record, metadata)`を使います。独立したscalar宣言には`model.save_model / load_model`を使います。

派生fitの再利用は、保存時と同じTrain・列順・数量・凍結換算・要求を照合します。係数解析結果を採用するときは元の親subjectと解析参照も確認します。ディレクトリ名が同じことや係数名・単位の一致だけでは、同じfitの証拠になりません。

結果全体は`export_result` / `load_result`で持ち出せますが、残差・評価点などを含むため匿名・data-freeの配布ではありません。

外部拡張のdomainを使う新しいモデルは、明示導入した実装の指紋も保存します。別processで同じmodule/versionでも実装が違う場合は、以前の適用領域として予測せず拒否します。拡張コードは保存物から自動導入しません。

scalarモデルは現行の単位・role判定方針を保存し、読込時も同じ条件を検証します。旧判定方針は受理しません。

新しいscalar/ensemble/implicit predictorの保存では、量のrole・単位・ASTと凍結座標/geometryを同じ基準で確認します。valueからdifferenceへ変更したのに旧valueのoffsetが残る場合などは保存を拒否し、変換を無言で修復しません。既存の明示的な数値校正は保持します。旧判定policyの保存物は読み込みません。[現行形式での実行と検証](validation.md)

保存式の分母や単調性を連続区間で確認するときは、`evaluate --method interpretation` のoptionsに `rational_interval` を指定します。例は公開単位が℃の気温を0〜20 ℃で動かし、他の入力を公開単位で固定する断面です。対象を有理式に限定し、`rational_intervals.csv` に証明、反例、未確定、対象外と範囲を表示します。観測範囲の点検、浮動小数点での有効率、探索中の制約はそれぞれ別の記録で確認します。 [実行例](../benchmarks/README.md#固定式の閉区間を検査する)

区間の証明を採用に必須とするには、事前のstudy planの `required_rational_interval` に `rational_interval` と同じ内容を指定し、評価結果を `compare --evaluation` で添付します。`choose` は同じ候補・実行view・断面について、分母非零を示す保存結果を照合します。弱単調性を指定した場合は、その証明も必要です。証拠の欠落、範囲の不一致、未確定、反例は保留になります。判定理由は `decision.json` の `rational_interval_support` で確認できます。

## 8. 困ったときと確認範囲

仮想環境イメージとDドライブの問題は解決済みです。保存容量は、結果出力・Linux一時領域・依存環境・Docker/WSL背後のhost領域を分けて確認します。launcherは起動前・各stage・実行中約5秒間隔で空きを確認し、`container_execution.json` のstorage記録へ保存します。`--storage-reserve 5g` 等で必要な余裕を指定できます。これは精度予算や将来出力の上限ではありません。容量不足時は条件を変えず停止し、所有containerの停止確認後に保存済み候補の回収を試します。容量が戻らなければsnapshotを保持して止めます。

project内の出力pathのほか、外部の専用絶対rootを指定できます。外部root使用時の相対run-dirはそのroot基準です。次はDが接続済みで、親directory `D:/symbolic` が存在する場合の例です。比較出力の親もroot内になるよう二段のrun-dirを使います。

```powershell
python scripts/run_linux.py --config my_problem.json --output-root D:/symbolic/runs --run-dir experiment01/calculation --storage-reserve 5g --compare
```

外部rootはcontainer内の `/run-output` に対応します。後続CLIを `--` で直接実行する場合も、このcontainer側pathを使います。config・入力はproject側に置きます。rootはdrive/share全体やhome/projectの祖先を避け、runには新しい空directoryを指定します。sourceはread-onlyで、宣言した出力rootだけを書込可能にします。

通常commandにも終了・失敗・storage・cleanupの永続記録を残します。既定は`<output-root>/executions/<日時-ID>/container_execution.json`です。commandで`--run-dir`を明示した場合は記録先だけを変え、command自身のcwdや出力先は変えません。実際のguest終了codeと、build/Docker起動の失敗を区別します。

出力先変更はDocker/WSL仮想ディスクの移設ではありません。native一時領域はLinux `/tmp` を維持します。物理backingのhost directoryが分かる場合は、`--storage-check-root C:/実際の保存directory` を追加して観測できます（複数指定可、読取のみ）。未指定ならbackingの空きはunknownです。guest内の空きだけでhost容量が十分とは判断しません。

TorchSISSOは全組合せのsolveを分割し、行数・SIS条件・候補数を維持します。これはRAM利用の改善で、特徴展開や単一solveに必要な全メモリの上限保証ではありません。

JSON/候補保存は同じfilesystemの一時fileから置換し、書込失敗時に旧正常fileを保持します。native完了と保存失敗は別状態です。通常reportとplot_dataはcompact JSONになりましたが、全候補・行・数値精度・invalid maskは保持します。原データ・固定split・式と係数・条件/単位・比較/Final履歴・評価正本を削除して容量を合わせません。表示出力を整理するときも、参照と再生成可能性を確認し、manifestからPNG/CSVだけ抜き取りません。所有外cache/volumeや共有assetは自動削除しません。[保存責務と検証範囲](developer_spec.md#ストレージと保存失敗)

### 実行環境を増やさない

通常の主5手法には`core / classic / e2e`、公式係数解析には`equation-evidence`を共用します。runごとのhost venvや日付/candidate別imageタグは作りません。必要なprofileだけ、既存の固定タグを`--build`で更新します。任意手法用のimageは使用時にbuildし、定義・固定依存・assetと、導入済みimageを分けて保持します。

直接の一時検証は`docker run --rm`を使います。通常launcherは終了状態・OOM等を確認してから所有containerを削除するため、その後始末を置き換えません。終了した検証containerは、固有の結果がhostにあることを確認して削除します。container参照がゼロでも、次の実行に必要な固定profileや他サービスのimageを未使用とは断定しません。

新しいbuildはuvのダウンロードcacheを残さず、Juliaの取得・SHA照合・展開・archive削除を同じRUNで行います。既存image内のuv cacheはvenvとhardlinkを共有する場合があり、表示容量の全量を冗長とは扱いません。Dockerのlayer/cache使用量とWindowsの空き容量も分けて確認します。[現行形式での実行と検証](validation.md)

| 状態 | 次に確認すること |
| --- | --- |
| `blocked` / unsupported | 指定option、単位、template、応答条件の併用。必要条件を勝手に外さない |
| asset/hash不一致 | 指定manifestと固定source/checkpoint。別版へ黙って置換しない |
| OOM / timeout / partial | 予算・実使用量・完了候補。未収束と精度不足を区別 |
| storage_capacity / storage_failure | host/guest別の空き、明示reserve、storage_errorと最後の正常snapshot。保存失敗をnative精度の失敗にしない |
| 候補なし・全候補不適格 | 文法、係数単位、domain、制約の矛盾、失敗理由 |
| 図がない | metadataの理由と保存配列の有無。再fitで埋めない |
| Windowsのrename権限エラー | 計算記録を保持し、新規出力先と実行ログを確認。権限を無断変更しない |

途中終了の原因は `calculation/discovery_results.csv` の `termination_reason` とworker・コンテナの終了コードで確認できます。専用Dockerのメモリ記録が利用できる場合はOOM killの実測増分を保存し、コンテナ自体の失敗ではDockerの停止状態を確認します。回収された `partial` は照合済みの候補なので、完了した探索と区別したうえでSelectionで評価できます。

探索コンテナ自体が止まった場合も、停止確認済みで完了候補が保存されていれば、通常ランチャーが同一imageで検証して回収します。`allow_partial_engines: true` は回収した `partial` を使って後続処理へ進む指定です。停止を選んだ場合も、有効な回収結果は元の探索記録に残します。

小さいnative機構試験、保存再読込、通常PNG経路の確認と、広い実データでの品質は別です。現行sourceで新規実行した証拠だけを実装・性能の確認に使います。保存済み代表をFinalから選び直しません。テスト件数や1回の完走を普遍的な有用性・必要RAMへ一般化しないでください。

再現用の問題選択は [benchmarks](../benchmarks/README.md)、小例は [examples](../examples/README.md)、検証手順は [tests](../tests/README.md) を参照します。

## 外部拡張と予測値の利用

外部手法・解析・domainの教材は[拡張例](../examples/extensions/README.md)を参照します。通常の一括起動でも明示した宣言を渡せます。拡張packageは選んだ各runtimeへ同じ版・実装で事前導入します。

```powershell
python scripts/run_linux.py --config my_problem.json --runtime-extensions my_extensions.json --run-dir results/my_extension/calculation --compare
```

my_extensions.jsonはmodule/versionのJSON listです。必要ならsearch.runtimesの手法ごとにprofileを明示します。保存モデルを読むだけで拡張が導入されることはありません。

Prediction.evaluate(frame, units=..., output_unit=...)は全行の値と有効maskを返します。無効行はそのまま保持し、maskを無視して精度を計算しません。通常のpredictは同じ判定に従い、無効行を含む入力を拒否します。出典・schema等の共有contextは変更できません。条件を変更するときは新しい問題・宣言を用意します。

一般の解析質問は値・件数・評価区画等をCSVのdetailsとTXTへ保持します。残差の経験分位を係数区間と呼びません。required_analysesは指定解析の完了条件であり、それだけで物理的支持や採用可否を決めません。

## オフライン配布と権利

通常sourceは `python scripts/export_source.py --output build/source-copy` で新規directoryへ書き出し、`SOURCE_MANIFEST.json`を照合します。実測data・結果・weights・cache・秘密は含めません。利用・複製・受渡しの権限を確認し、ローカル利用の許可を外部公開の承認に読み替えません。

固定wheelhouseが必要な場合だけ `scripts/build_internal_release.py` を使用します。作成済みlean bundle内では次を実行します。Linux x86-64 / Python3.11 / glibc2.28以上向けで、Windows PythonへLinuxwheelを導入しません。

```text
python3.11 verify_manifest.py
python3.11 -m venv .venv
.venv/bin/python -m pip install --no-index --find-links wheelhouse --require-hashes -r requirements-lean.txt
.venv/bin/python -m pip check
.venv/bin/python examples/basic.py --output results/basic
```

lean bundleはnative library/Julia/GPU/checkpointを含みません。必要profileはnative-source側で別途buildします。`MANIFEST.json`、`RELEASE_STATUS.json`、`NOTICES`、`THIRD_PARTY.json`を確認し、権利pendingを承認済みと扱いません。本体・共有core・依存のLICENSE/NOTICEを保持し、モデル重みや実測datasetの条件を別に確認します。既存依存を持つimageの確認は、clean rebuildや別OS/GPUでの成功を意味しません。
