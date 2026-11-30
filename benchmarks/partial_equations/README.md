# 既知外枠の機構確認

固定外枠と未知関数を組み合わせたとき、元の観測と全体式に対して要求が伝わるかを、4つの対照で確かめます。入力生成後は共通の探索・比較・監査を使います。 [入力生成](prepare_inputs.py) · [元観測の由来](../../data/README.md#機構確認)

| 対照 | 確認する境界 |
| --- | --- |
| multiplicative | x*h(z)の全体損失。倍率で割った疑似教師が一般には損失重みを変えること |
| positive_domain | 未知関数の外側logと全体式の実数定義域 |
| wrong_prior | 指定固定外枠と独立入力の構造不一致。有限点補間の不可能性まで広げない |
| zero_factor | Train/Selectionの倍率が0で未知関数の観測情報がない条件 |

既定は `multiplicative`、手法は `template_enumeration`、seed 17、worker上限30秒、最大32構造です。以下は固定coreで一つの対照を実行する例です。手法一般の精度を判定する条件は設けていません。

```powershell
py -3.13 scripts/run_linux.py --profile core -- python benchmarks/partial_equations/prepare_inputs.py --output results/partial-input
py -3.13 scripts/run_linux.py --config results/partial-input/multiplicative/problem.json --study-plan results/partial-input/multiplicative/study-plan.json --run-dir results/partial-current/calculation --compare
py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic audit results/partial-current/calculation/study --comparison results/partial-current/calculation/comparison --run-dir results/partial-current-final
py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic outputs results/partial-current/calculation/comparison --audit results/partial-current-final --output results/partial-current-readout
```

新しい出力先を指定します。入力生成時に観測範囲 $[-1,1]^2$、予測の宣言域 $[-1,2]^2$、ノイズなしの内挿32点と外挿32点を固定します。外挿点は観測範囲の外側で、宣言域の内側です。採点専用関数で生成したFinalに対し、Selectionで固定した代表を採点します。元fixtureとは別の点を生成しますが、公開合成族なので履歴は `known_exposed` です。ケースや手法は入力生成時に `--cases` と `--engines` で指定できます。[固定代表の明示監査](../README.md#固定代表の明示監査)

各ケースの元の400行からTrain 120行とSelection 40行を保持し、入力生成時に新しいFinal 64点を加えます。Final参照は `definitions.py` の採点用関数から作ります。探索に渡すものは固定外枠・未知関数の宣言と採用した観測です。 [定義](definitions.py) · [指紋・行ID・倍率0の対照](../../tests/test_benchmark_data.py)

同名関数を異なる引数へ共有する意味は既存のnative・保存テストで確認します。この4対照で評価するのは固定外枠と観測の意味が保たれるかです。[テストの責務](../../tests/README.md)
