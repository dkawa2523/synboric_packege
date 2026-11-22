# 既知外枠の機構確認

prepare_inputs.pyは共通実行へ渡す入力だけを生成します。multiplicative / positive_domain / wrong_prior / zero_factorの4ケース、固定seed1729を保持します。性能データセット数へ加算しません。

| 対照 | 確認する境界 |
| --- | --- |
| multiplicative | x*h(z)の全体損失。倍率で割った疑似教師が一般には損失重みを変えること |
| positive_domain | 未知関数の外側logと全体式の実数定義域 |
| wrong_prior | 指定固定外枠と独立入力の構造不一致。有限点補間の不可能性まで広げない |
| zero_factor | Train/Selectionの倍率が0で未知関数の観測情報がない条件 |

既定はmultiplicative、template_enumeration、search seed17、worker30秒/32構造です。この予算例を精度上限や主5の性能証明と読みません。

```powershell
python scripts/run_linux.py --profile core -- python benchmarks/partial_equations/prepare_inputs.py --output results/partial-input
python scripts/run_linux.py --config results/partial-input/multiplicative/problem.json --study-plan results/partial-input/multiplicative/study-plan.json --run-dir results/partial-current/calculation --compare
python scripts/run_linux.py --profile core -- python benchmarks/score.py --comparison results/partial-current/calculation/comparison --output results/partial-current-final
```

新規outputへ入力を生成し、通常launcherで探索・Study・Selection比較を行います。独自campaign状態や旧layout判定はありません。入力生成時に観測[-1,1]^2、予測domain[-1,2]^2、clean内挿32＋外挿32点を先に固定し、未知関数の真式を探索へ渡しません。外挿は観測外でも宣言domain内です。元fixtureのFinalは使いませんが、公開合成族なのでhistoryはknown_exposedです。選択はSelection、採点は固定代表を使います。--cases/--enginesは入力生成時に明示します。手法ごとのprofileは通常launcherが選びます。

data/partial_equations/syntheticの4ケース/1729は元の400行を保持します。入力生成はそのTrain120・Selection40を保持し、新しいFinal64点を加えます。test_data.pyでhash、ID対応、固定区画、倍率0の負の対照を確認します。元CSVを再生成して上書きする入口は持ちません。新しい比較用のFinal参照はdefinitions.pyのscorer-only関数で生成し、探索の設定や初期値には渡しません。

同名関数を異なる引数へ共有する意味は既存のnative・保存テストで確認します。除外したadditive/shared_component/Abalone/confounded/gaugeの専用入力や旧runをこの入口へ戻しません。
