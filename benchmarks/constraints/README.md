# 有限応答制約の機構確認

同じ観測・分割・演算・候補予算で、条件なし、生成後の明示filter、探索中の制約を比較する機構確認です。探索中のhard/soft、候補の有限点適合、solverの収束状態を、それぞれ保存した根拠から読み取ります。

## 処理の責務

`prepare_inputs.py`は入力CSV・split・各armのproblem.json・共通study-plan.jsonと別検証点を生成するだけです。モデルを起動せず、独自の代表選択や精度採点を行いません。探索・Study・Selection比較は通常のlauncher、Final採点・露出記録・保存配列は共通scorerが担当します。

Train16 / Selection24は同じノイズ付き観測です。Finalはcleanな内挿61＋外挿81点、別応答検査は103中心でh=1e-4です。探索の条件は17中心で、別検査点を探索へ渡しません。生成seedをprepare時に固定し、公開された合成族なのでFinal履歴はknown_exposedです。新しい点を独立な法則発見と呼びません。

```powershell
py -3.13 scripts/run_linux.py --profile core -- python benchmarks/constraints/prepare_inputs.py --output results/constraints-input --settings benchmarks/constraints/settings-main.json --test-seed 17001
py -3.13 scripts/run_linux.py --config results/constraints-input/none/problem.json --study-plan results/constraints-input/study-plan.json --run-dir results/constraints-none/calculation --compare
py -3.13 scripts/run_linux.py --config results/constraints-input/search/problem.json --study-plan results/constraints-input/study-plan.json --run-dir results/constraints-search/calculation --compare
py -3.13 scripts/run_linux.py --profile core -- python benchmarks/score.py --comparison results/constraints-search/calculation/comparison --output results/constraints-search-final
py -3.13 scripts/run_linux.py --profile core -- python benchmarks/constraints/check_response.py --comparison results/constraints-search/calculation/comparison --audit results/constraints-search-final/test --checks results/constraints-input/response-checks.json --output results/constraints-search-response
```

[settings-main.json](settings-main.json) を使う上の例は、同じ主5手法・許可演算・元AST上限64・worker上限600秒で、条件なしの `none` とhardを要求する `search` を生成します。設定を省略すると `none`、`filter`、softを要求する `search` を生成します。手法や予算を変更する場合は入力生成の `--engines`、`--seconds` に指定し、手法が要求した段階で制約を扱えるかを実行前の確認で読みます。

`--known-relation`は、宣言した定数1と同じ未知h(x)を全armへ渡します。同名関数や外枠を別fitへ変換しません。対応しない組合せの阻害理由は通常のprepare reviewへ残します。

`check_response`は完了済み共通監査の代表ID・Study・comparisonのhashを照合し、prepare metadataで凍結した別103点に既存の共通prediction_constraintsを適用します。無効点を保持し、再fit・再選択・観測の再採点・新しいFinalアクセスは行いません。探索条件点とは別の有限点検査であり、全域の保証ではありません。

通常の比較・監査は共通入口を使います。手法ごとの能力、要求した適用段階、有限点適合が意味する範囲は仕様書を参照してください。[比較実験](../README.md) [入力と応答条件](../../docs/user_manual.md#43-単位既知式応答条件) [応答制約の仕様](../../docs/developer_spec.md#33-応答制約)
