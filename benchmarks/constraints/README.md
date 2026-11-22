# 有限応答制約の機構確認

同じ観測・分割・演算・候補予算を使い、条件なし、明示filter、探索中の制約を区別します。hard/soft、有限点/全域保証、有限fit/solver収束を混同しません。これは機構の対照であり、性能データセットを追加する入口ではありません。

## 処理の責務

`prepare_inputs.py`は入力CSV・split・各armのproblem.json・共通study-plan.jsonと別検証点を生成するだけです。モデルを起動せず、独自の代表選択や精度採点を行いません。探索・Study・Selection比較は通常のlauncher、Final採点・露出記録・保存配列は共通scorerが担当します。

Train16 / Selection24は同じノイズ付き観測です。Finalはcleanな内挿61＋外挿81点、別応答検査は103中心でh=1e-4です。探索の条件は17中心で、別検査点を探索へ渡しません。生成seedをprepare時に固定し、公開された合成族なのでFinal履歴はknown_exposedです。新しい点を独立な法則発見と呼びません。

```powershell
python scripts/run_linux.py --profile core -- python benchmarks/constraints/prepare_inputs.py --output results/constraints-input --settings benchmarks/constraints/settings-main.json --test-seed 17001
python scripts/run_linux.py --config results/constraints-input/none/problem.json --study-plan results/constraints-input/study-plan.json --run-dir results/constraints-none/calculation --compare
python scripts/run_linux.py --config results/constraints-input/search/problem.json --study-plan results/constraints-input/study-plan.json --run-dir results/constraints-search/calculation --compare
python scripts/run_linux.py --profile core -- python benchmarks/score.py --comparison results/constraints-search/calculation/comparison --output results/constraints-search-final
python scripts/run_linux.py --profile core -- python benchmarks/constraints/check_response.py --comparison results/constraints-search/calculation/comparison --audit results/constraints-search-final/test --checks results/constraints-input/response-checks.json --output results/constraints-search-response
```

`settings-main.json`は実際に入力へ渡す主5手法のoptions、演算、元AST上限64、none/search、hard、外側600秒だけを指定します。数字は実行条件で、精度・必要RAMの推奨値ではありません。settingsなしはnone/filter/search、探索のsoftを明示します。`--engines`と`--seconds`を変更する場合は実行前に行い、Finalから選び直しません。基準手法だけの機構確認には`--engines mean linear`を使えます。

`--known-relation`は、宣言した定数1と同じ未知h(x)を全armへ渡します。同名関数や外枠を別fitへ変換しません。対応しない組合せの阻害理由は通常のprepare reviewへ残します。

`check_response`は完了済み共通監査の代表ID・Study・comparisonのhashを照合し、prepare metadataで凍結した別103点に既存の共通prediction_constraintsを適用します。無効点を保持し、再fit・再選択・観測の再採点・新しいFinalアクセスは行いません。探索条件点とは別の有限点検査であり、全域の保証ではありません。

通常の利用と結果の読み方は[共通入口](../README.md)、能力の正本は[ユーザーマニュアル](../../docs/user_manual.md#43-単位既知式応答条件)と[開発者仕様](../../docs/developer_spec.md#33-応答制約)です。独自のcampaign段階・Test lock・旧結果のcollectorは維持しません。
