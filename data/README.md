# ベンチマーク入力

評価用途が異なる7代表に絞ります。同じ用途の入力を分野・容量・入力数の差だけで追加しません。実行入口は[比較実験](../benchmarks/README.md)、入力の正本は各表と固定splitです。

| 代表 | 判定する用途 | 固定入力・区画 | 由来 |
| --- | --- | --- | --- |
| Yacht | 船型群を分けた多変量実測、予測精度と元入力AST複雑度の比較 | [182 Train / 56 Selection / 70 Final](yacht/metadata.json)、全308行・22群 | UCI243、DOI10.24432/C5XG7R、CC BY4.0。source.zipと取得hashを保持 |
| refraction | 三角関数・分母・角度の意味、8,000学習行の品質と資源 | [8,000 / 1,000 / 1,000](refraction/metadata.json)、公式の行順と区画 | SRSD-Feynman、固定revision、CC BY4.0。raw3区画・URL・hashを保持 |
| Langmuir | 少数実測、圧力・係数単位、探索式と機構参照の解釈限界 | [11 / 3 / 3](langmuir/metadata.json)、全17行 | Sunほか1998のAI-Descartes収録表。固定revision、原表とrepositoryのMIT noticeを保持 |
| NOAA | 同地点の別年へ固定代表を運ぶ実測監査、温度offsetと事前条件による採否 | [2022 Train364行 / 2023 Selection365行](noaa/metadata.json)。内部Finalなし。[2026外部表302行](noaa/external-2026/metadata.json) | NOAA NCEI USCRN、NC Asheville 8 SSW、WBAN53877。原payload、取得時刻、hash、除外台帳を保持 |
| nonlinear_noisy_ood | 複合非線形・ノイズ・相互作用、内挿と入力範囲外の予測 | [192 / 48 / 120](nonlinear_noisy_ood/metadata.json)。Finalは内挿60・外挿60 | 固定PCG64合成観測、noise σ0.05。生成seed/hash、clean参照を保持 |
| dimensional_sparse | 複数単位と不要特徴を全て保持した探索、元座標の式、内挿/外挿 | [120 / 40 / 140](dimensional_sparse/metadata.json)、全6入力。Finalは内挿80・外挿60 | 固定PCG64合成観測、noise σ0.02 m。元入力AST40節点、加減乗除 |
| NIST Chwirut2 | 指定式・公式2開始点による共通係数solver | [全54行](nist/Chwirut2.dat)をfit。holdoutではない | NIST StRD、Ceres収録原文、[NIST-PD notice](nist/LICENSE-NIST-PD.txt) |

Yachtの群は入力の船型5値の完全一致から作ったもので、元実験IDではありません。正解機構がないため、良い予測を流体機構や因果の同定と呼びません。refractionの公開真式は採点参照に限り、探索演算や初期値の選択へ使いません。

LangmuirのCSV圧力はkPaです。入力設定はkPaを直接宣言し、共通の単位境界で換算します。17点の曲線で小さい誤差差が出ても、吸着機構・係数一意性を決めません。有次元log等で候補が不適格なら、無言の補正をせず理由を残します。

NOAAは同じ地点の年次検証です。地点間転移の証拠ではありません。2026年表は304公表日から欠測/非補正IRの2日を除いた302行で、除外理由も保持します。2025年の既取得外部表も[原観測と由来](noaa/external-2025/metadata.json)として保持しますが、追加の評価用途や必須runには数えません。入力ごとのTrain範囲内にある年次表を実測OODと呼びません。温度degCはoffsetを持つ値、誤差のKは差として扱います。

合成ケースの真式・clean値・重要変数名は採点専用です。nativeへ渡す特徴はmain.jsonの明示列だけです。dimensional_sparseの内挿/外挿はspeedの公開入力領域で分け、不要特徴を消しません。ParFamの稠密な関数族サイズと他手法が直接探索する疎なASTサイズは別です。

Chwirut2は公式2開始点から、認証予測の相対L2誤差とRSS相対誤差が両方1e-6以内かを確認します。構造探索・未知物理・大域最適性・holdout精度の証明には広げません。

## 由来・露出・保存範囲

[manifest.json](manifest.json)は明示した入力・由来ファイルのSHA256、[exposure.json](exposure.json)は利用歴です。保持した探索用5ケースのFinalとNOAA外部表は既露出です。sourceや設定を更新してもknown_exposedを維持し、未使用testへ戻しません。Chwirut2には独立testがありません。新しい性能の判断には、新sourceで生成した計算証拠を使います。

原観測、split、取得元、license notice、除外台帳、利用歴を残し、旧モデル・study・比較・図表は現行の実行根拠にしません。表の移動で数値・列・行・区画を変えていません。

Airfoil、Concrete、CCPP、Abalone、friction、VDP1、USGS Potomac、Proton、Misra1a、rational_unknown、sine_unknownは現行対象から除外します。未評価のものも評価待ちへ戻しません。未知位相/周波数の長距離外挿や動的系の長期積分を、この7用途で実証済みとは扱いません。

## 機構確認

[既知外枠](../benchmarks/partial_equations/README.md)はmultiplicative / positive_domain / wrong_prior / zero_factorの4対照、seed1729を保持します。全体損失、外側logの実数領域、構造不一致、倍率0で観測情報がない条件を確認します。性能データセット数へ加算しません。異なる入力への同名関数共有は既存のnative・保存テストで確認します。
