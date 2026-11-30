# 有限応答制約の機構確認

同じ観測・分割・演算・候補予算で、条件なし、生成後の明示filter、探索中の制約を比較する機構確認です。探索中のhard/soft、候補の有限点適合、solverの収束状態を、それぞれ保存した根拠から読み取ります。

## 処理の責務

`prepare_inputs.py`は入力CSV・split・各armのproblem.json・共通study-plan.jsonと別検証点を生成するだけです。モデルを起動せず、独自の代表選択や精度採点を行いません。探索・Study・Selection比較は通常のlauncher、Final採点・露出記録・保存配列は共通scorerが担当します。

Train16 / Selection24は同じノイズ付き観測です。Finalはcleanな内挿61＋外挿81点、別応答検査は103中心でh=1e-4です。探索の条件は17中心で、別検査点を探索へ渡しません。生成seedをprepare時に固定し、公開された合成族なのでFinal履歴はknown_exposedです。新しい点を独立な法則発見と呼びません。

```powershell
py -3.13 scripts/run_linux.py --profile core -- python benchmarks/constraints/prepare_inputs.py --output results/constraints-input
py -3.13 scripts/run_linux.py --config results/constraints-input/none/problem.json --study-plan results/constraints-input/study-plan.json --run-dir results/constraints-none/calculation --compare
py -3.13 scripts/run_linux.py --config results/constraints-input/search/problem.json --study-plan results/constraints-input/study-plan.json --run-dir results/constraints-search/calculation --compare
py -3.13 scripts/run_linux.py --profile core -- python benchmarks/score.py --comparison results/constraints-search/calculation/comparison --output results/constraints-search-final
py -3.13 scripts/run_linux.py --profile core -- python benchmarks/constraints/check_response.py --comparison results/constraints-search/calculation/comparison --audit results/constraints-search-final/test --checks results/constraints-input/response-checks.json --output results/constraints-search-response
```

既定の [settings-main.json](settings-main.json) は、同じ主5手法・許可演算・元AST上限64・worker上限600秒で、条件なしの `none` とhardを要求する `search` を生成します。設定内の手法に絞る場合は `--engines` を指定します。予算やseedの変更、`filter` 対照の追加、探索へのsoft罰則は、`--settings` で指定するJSONの `methods`、`max_wall_seconds`、`seed`、`test_seed`、`arms`、`response_enforcement` に明示します。要求した段階で制約を扱えるかは実行前の確認で読みます。

`--known-relation`は、宣言した定数1と同じ未知h(x)を全armへ渡します。同名関数や外枠を別fitへ変換しません。対応しない組合せの阻害理由は通常のprepare reviewへ残します。

`check_response`は採点・通常発行と同じ監査読込で、完了済み監査を固定比較と代表IDに結び付けます。準備時に凍結した別103点だけに共通の `prediction_constraints` を適用し、無効点を保持します。探索、代表、係数、観測の採点値は保存済みのものを参照します。検査結果の範囲は指定した有限点です。

通常の比較・監査は共通入口を使います。手法ごとの能力、要求した適用段階、有限点適合が意味する範囲は仕様書を参照してください。[比較実験](../README.md) [入力と応答条件](../../docs/user_manual.md#43-単位既知式応答条件) [応答制約の仕様](../../docs/developer_spec.md#33-応答制約)
