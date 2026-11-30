# 有限応答制約の機構確認

同じノイズ付き観測で、値域・増加応答の条件を探索へ渡した場合と条件なしの場合を比較します。固定した代表について、観測の予測誤差と、探索に使わなかった点での条件違反を別々に数えます。

## 処理の責務

`prepare_inputs.py` が共有する元表・分割、条件ごとのproblem.json、共通のstudy-plan.jsonと別検証点を作ります。以下はPySRを選ぶ例です。固定coreとclassicを用意し、リポジトリ直下のPowerShellで実行します。

Train 16行とSelection 24行は別の観測で、両条件に同じ表・分割を使います。Finalはノイズなしの内挿61行と外挿81行です。探索へは17中心の条件を渡し、終了後は別の103中心で応答を検査します。差分幅は `1e-4`。公開された合成族とseedを使うため、Final履歴は `known_exposed` です。

```powershell
py -3.13 scripts/run_linux.py --profile core -- python benchmarks/constraints/prepare_inputs.py --engines pysr --output results/constraints-input
foreach ($arm in 'none', 'search') {
    $runDir = "results/constraints-$arm"
    py -3.13 scripts/run_linux.py --config "results/constraints-input/$arm/problem.json" --study-plan results/constraints-input/study-plan.json --run-dir "$runDir/calculation" --compare
    py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic audit "$runDir/calculation/study" --comparison "$runDir/calculation/comparison" --run-dir "$runDir/final"
    py -3.13 scripts/run_linux.py --profile core -- python benchmarks/constraints/check_response.py --comparison "$runDir/calculation/comparison" --audit "$runDir/final" --checks results/constraints-input/response-checks.json --output "$runDir/response"
}
```

既定の [settings-main.json](settings-main.json) は、同じ主5手法・許可演算・元AST上限64・worker上限600秒で、条件なしの `none` とhardを要求する `search` を生成します。設定内の手法に絞る場合は `--engines` を指定します。予算やseedの変更、`filter` 対照の追加、探索へのsoft罰則は、`--settings` で指定するJSONの `methods`、`max_wall_seconds`、`seed`、`test_seed`、`arms`、`response_enforcement` に明示します。要求した段階で制約を扱えるかは実行前の確認で読みます。

`--known-relation`は、宣言した定数1と同じ未知h(x)を全armへ渡します。同名関数や外枠を別fitへ変換しません。対応しない組合せの阻害理由は通常のprepare reviewへ残します。

`check_response`は採点・通常発行と同じ監査読込で、完了済み監査を固定比較と代表IDに結び付けます。準備時に凍結した別103点だけに共通の `prediction_constraints` を適用し、無効点を保持します。探索、代表、係数、観測の採点値は保存済みのものを参照します。検査結果の範囲は指定した有限点です。

結果を読むときは同じ区画・同じ代表を選び、探索中のhard/soft、候補の有限点適合、solverの終了理由を確認してください。 [共通の比較と監査](../README.md) · [応答条件の指定](../../docs/user_manual.md) · [手法と条件の適用段階](../../docs/developer_spec.md)
