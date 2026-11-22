# Yacht

全308行・船型22群を固定182 Train / 56 Selection / 70 Finalへ分けます。[main.json](main.json)は主5手法の明示比較、[baselines.yaml](baselines.yaml)は小さい基準例です。予測精度と元入力AST複雑度を同じ群分割で比較し、流体機構の同定と混同しません。

```powershell
python scripts/run_linux.py --config benchmarks/yacht/main.json --study-plan benchmarks/yacht/study-plan.json --run-dir results/yacht-current/calculation --compare
```

入力はdata/yacht/table.csvとsplit.csv、由来と利用歴は[data](../../data/README.md)を参照します。Finalは既露出で、明示採点まで開きません。通常の比較・監査は[共通入口](../README.md)を使います。
