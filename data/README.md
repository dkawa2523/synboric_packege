# ベンチマーク入力

探索式を観測で比べる6ケースと、指定式の係数を認証値に照合する1ケースを収録しています。表の区画数は順にTrain・Selection・Finalです。行IDと分割は同じ入力の再計算で保持します。NOAAには内部Finalがなく、NISTは全行をfitします。 [ケース別の実行手順](../benchmarks/README.md)

| 代表 | 判定する用途 | 固定入力・区画 | 由来 |
| --- | --- | --- | --- |
| Yacht | 船型群を分けた多変量実測、予測精度と元入力AST複雑度の比較 | [182 Train / 56 Selection / 70 Final](yacht/metadata.json)、全308行・22群 | UCI243、DOI10.24432/C5XG7R、CC BY4.0。source.zipと取得hashを保持 |
| refraction | 三角関数・分母・角度の意味、8,000学習行の品質と資源 | [8,000 / 1,000 / 1,000](refraction/metadata.json)、公式の行順と区画 | SRSD-Feynman、固定revision、CC BY4.0。raw3区画・URL・hashを保持 |
| Langmuir | 少数実測、圧力・係数単位、探索式と機構参照の解釈限界 | [11 / 3 / 3](langmuir/metadata.json)、全17行 | Sunほか1998のAI-Descartes収録表。固定revision、原表とrepositoryのMIT noticeを保持 |
| NOAA | 同地点の別年へ固定代表を運ぶ実測監査、温度offsetと事前条件による採否 | [2022 Train364行 / 2023 Selection365行](noaa/metadata.json)。内部Finalなし。[2026外部表302行](noaa/external-2026/metadata.json) | NOAA NCEI USCRN、NC Asheville 8 SSW、WBAN53877。原payload、取得時刻、hash、除外台帳を保持 |
| nonlinear_noisy_ood | 複合非線形・ノイズ・相互作用、内挿と入力範囲外の予測 | [192 / 48 / 120](nonlinear_noisy_ood/metadata.json)。Finalは内挿60・外挿60 | 固定PCG64合成観測、noise σ0.05。生成seed/hash、clean参照を保持 |
| dimensional_sparse | 複数単位と不要特徴を全て保持した探索、元座標の式、内挿/外挿 | [120 / 40 / 140](dimensional_sparse/metadata.json)、全6入力。Finalは内挿80・外挿60 | 固定PCG64合成観測、ノイズの標準偏差は0.02 m |
| NIST Chwirut2 | 指定式・公式2開始点による共通係数solver | [全54行](nist/Chwirut2.dat)をfit。holdoutではない | NIST StRD、Ceres収録原文、[NIST-PD notice](nist/LICENSE-NIST-PD.txt) |

### 元観測と固定した条件

Yachtの群は入力の船型5値の完全一致から構成しました。予測精度と式の簡潔さを評価できますが、船型群の一致だけから元実験IDや流体機構を特定することはできません。 [原ZIPの指紋](yacht/source.sha256) · [表・分割の由来](yacht/metadata.json)

LangmuirのCSV圧力はkPaです。入力設定はkPaを直接宣言し、共通の単位境界で換算します。17点の曲線で小さい誤差差が出ても、吸着機構・係数一意性を決めません。有次元log等で候補が不適格なら、無言の補正をせず理由を残します。

NOAAは同じ観測地点で別年へ式を適用する監査です。2026年の固定監査窓は1月1日から10月31日までの304日で、欠測かつ非補正IRだった2日を除いた302行を使います。保存した原payloadには1月1日から11月17日までの321日があり、11月1日から17日までの17日は固定窓の外にあります。窓の終端を選んだ理由は未記録です。除外台帳は固定窓内の2日を記録します。2025年の既取得外部表は[原観測と由来](noaa/external-2025/metadata.json)として保持します。Train範囲の判定には入力軸ごとの最小値と最大値を使います。温度degCはoffsetを持つ値、誤差のKは差として扱います。

### 選択後に使う独立参照

Refractionの公開式、合成ケースの生成式とノイズなし参照値は、代表を固定してから採点に使います。探索にはノイズを含む観測と宣言した列を渡し、Dimensional Sparseの不要特徴も保持します。固定代表について、同じFinal行上の元観測に対する誤差と、参照に対する誤差を区別して照合できます。 [Refractionの参照式](refraction/scorer-truth.json) · [非線形・ノイズの参照](nonlinear_noisy_ood/scorer-reference.json) · [単位と不要特徴の参照](dimensional_sparse/scorer-reference.json) · [参照を使う採点](../benchmarks/README.md#採点専用の参照)

Chwirut2はNIST StRDの非線形回帰用データです。同梱のASCIIはCeres収録版で、54観測、公式開始点、認証係数・RSSを含みます。固定したSHA-256は `c37e5522a34f9a57e18d7d10f8736202eabc0c33b8e7ad0010e618db04b57411` です。NIST-PDのnoticeはこの資料に付属します。 [同梱原文](nist/Chwirut2.dat) · [Ceresの収録原文](https://raw.githubusercontent.com/ceres-solver/ceres-solver/master/data/nist/Chwirut2.dat) · [NISTの原資料説明](https://itl.nist.gov/div898/strd/nls/data/chwirut2.shtml) · [NISTの認証値](https://www.itl.nist.gov/div898/strd/nls/data/LINKS/v-chwirut2.shtml) · [fitの手順](../benchmarks/nist.md)

## 由来・露出・保存範囲

入力・由来ファイルの指紋はmanifest、ラベルの利用歴はexposureに保存しています。内部Finalを持つ5ケースとNOAAの2025・2026年外部表はすべて既露出です。実装や設定を変えて再探索しても、この履歴は `known_exposed` のままです。 [入力と由来の指紋](manifest.json) · [露出台帳](exposure.json)

原観測、分割、取得元、license notice、除外台帳、利用歴を、表とともに保持します。過去のモデル・Study・比較・図表は、実行した時点の証拠として検証記録から参照します。[実行と検証](../docs/validation.md)

Airfoil、Concrete、CCPP、Abalone、friction、VDP1、USGS Potomac、Proton、Misra1a、rational_unknown、sine_unknownは現行対象から除外します。未評価のものも評価待ちへ戻しません。未知位相/周波数の長距離外挿や動的系の長期積分を、この7用途で実証済みとは扱いません。

## 機構確認

[既知外枠](../benchmarks/partial_equations/README.md)はmultiplicative / positive_domain / wrong_prior / zero_factorの4対照、seed1729を保持します。全体損失、外側logの実数領域、構造不一致、倍率0で観測情報がない条件を確認します。性能データセット数へ加算しません。異なる入力への同名関数共有は既存のnative・保存テストで確認します。

## Yachtの元ZIPから表と分割を再現する

同梱の原ZIPと指紋を新しいディレクトリへコピーし、リポジトリ直下から次を実行します。元ZIPをオフラインで読み、既定seed 42で船型群を分割します。比較に使う原本は `data/yacht/` にあります。

```powershell
$destination = 'results/yacht-acquisition'
New-Item -ItemType Directory -Path "$destination/yacht" -ErrorAction Stop | Out-Null
Copy-Item -LiteralPath data/yacht/source.zip,data/yacht/source.sha256 -Destination "$destination/yacht"
py -3.13 scripts/prepare_validation_data.py --out $destination --offline
```
