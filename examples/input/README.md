# 入力設定

一つの寸法付き観測を使って、どの列・単位・条件が探索に渡るか、生成された式のどこで適格性を判定するかを確かめる例です。

| ファイル | この例で確かめる内容 |
| --- | --- |
| [観測CSV](input_demo.csv) | 行ID `sample_id`、群 `batch`、入力 `length`（cm）、目的変数 `response`（mm）。公開座標で宣言した域はそれぞれ1〜12 cm、0〜30 mm |
| [固定分割](input_demo_split.csv) | `sample_id,partition` で12行をTrain 6行・Selection 4行・Final 2行に指定。六つの群はそれぞれ一つの区画に属する |
| [問題設定](input_demo.json) | `linear`、seed 42、元座標の式に加算・乗算を許可、最大12ノード、単位適格を必須とする。1、6、12 cmで応答が0〜30 mmに収まる条件は `search.response_mode: filter` で生成後に確認 |

リポジトリ直下のPowerShellで、まず入力を確認します。

```powershell
py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic validate examples/input/input_demo.json
```

`inputs_valid`、cm・mmから作業単位mへの換算、区画ごとの行・群数、応答検査の適用段階を読みます。続けて探索とSelection比較を行う場合は、新しい出力先を指定します。

```powershell
py -3.13 scripts/run_linux.py --config examples/input/input_demo.json --run-dir results/input-demo/calculation --compare
```

`results/input-demo/calculation/outputs/report.html` の **Method results** で、生成した候補と単位判定を確認します。この入力での確認ではlinear候補2件がともに `units:unknown` となり、必須条件を満たす代表は0件でした。代表同士の誤差と残差の比較を試すには [basic.py の実行例](../README.md#入力と探索)を使います。 [自分のCSVで指定する項目](../../docs/user_manual.md#32-自分のcsvで指定する) · [実行した確認と限界](../../docs/validation.md)
