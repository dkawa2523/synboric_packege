# 既知外枠の機構確認

固定外枠と未知関数を組み合わせたとき、元の観測と全体式に対して要求が伝わるかを、4つの対照で確かめます。入力生成は [prepare_inputs.py](prepare_inputs.py)、探索・比較・監査は通常の入口を使います。

| 対照 | 確認する境界 |
| --- | --- |
| multiplicative | x*h(z)の全体損失。倍率で割った疑似教師が一般には損失重みを変えること |
| positive_domain | 未知関数の外側logと全体式の実数定義域 |
| wrong_prior | 指定固定外枠と独立入力の構造不一致。有限点補間の不可能性まで広げない |
| zero_factor | Train/Selectionの倍率が0で未知関数の観測情報がない条件 |

既定はmultiplicative、template_enumeration、search seed17、worker30秒/32構造です。この予算例を精度上限や主5の性能証明と読みません。

```powershell
py -3.13 scripts/run_linux.py --profile core -- python benchmarks/partial_equations/prepare_inputs.py --output results/partial-input
py -3.13 scripts/run_linux.py --config results/partial-input/multiplicative/problem.json --study-plan results/partial-input/multiplicative/study-plan.json --run-dir results/partial-current/calculation --compare
py -3.13 scripts/run_linux.py --profile core -- python benchmarks/score.py --comparison results/partial-current/calculation/comparison --output results/partial-current-final
```

新しい出力先を指定します。入力生成時に観測範囲 $[-1,1]^2$、予測の宣言域 $[-1,2]^2$、ノイズなしの内挿32点と外挿32点を固定します。外挿点は観測範囲の外側で、宣言域の内側です。採点専用関数で生成したFinalに対し、Selectionで固定した代表を採点します。元fixtureとは別の点を生成しますが、公開合成族なので履歴は `known_exposed` です。ケースや手法は入力生成時に `--cases` と `--engines` で指定できます。[固定代表の明示監査](../README.md#固定代表の明示監査)

data/partial_equations/syntheticの4ケース/1729は元の400行を保持します。入力生成はそのTrain120・Selection40を保持し、新しいFinal64点を加えます。通常の [入力テスト](../../tests/test_benchmark_data.py) がhash、ID対応、固定区画、倍率0の負の対照を確認します。元CSVを再生成して上書きする入口は持ちません。新しい比較用のFinal参照はdefinitions.pyのscorer-only関数で生成し、探索の設定や初期値には渡しません。

同名関数を異なる引数へ共有する意味は既存のnative・保存テストで確認します。この4対照で評価するのは固定外枠と観測の意味が保たれるかです。[テストの責務](../../tests/README.md)
