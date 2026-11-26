# 入力設定

[入力設定](input_demo.json) は [観測CSV](input_demo.csv) の `length` をcm、`response` をmmで宣言し、[分割表](input_demo_split.csv) に記録した群の区画を使います。演算の許可集合、元入力座標での式サイズ上限、単位の要求も同じ設定にあります。指定3点の応答には `search.response_mode: filter` を選び、候補が生成された後に検査する指定を例示しています。

```powershell
py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic validate examples/input/input_demo.json
```

このコマンドは設定と必要な入力を検証します。比較まで実行した確認では、保存されたlinear候補2件はいずれも単位判定が未確定（`units:unknown`）で、必須の単位条件を満たす代表は得られませんでした。入力検証の通過と候補の適格性は別の結果です。適格代表を含む最小例は `basic.py` を使います。[入力ガイド](../../docs/user_manual.md#3-データと設定) [利用例一覧](../README.md#入力と探索) [実行と検証](../../docs/validation.md)
