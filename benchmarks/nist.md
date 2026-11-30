# NIST Chwirut2の係数推定

固定式 $f(x)=\exp(-b_1x)/(b_2+b_3x)$ を二つの公式開始点から全54観測に当てはめ、各結果をNISTの認証値と照合します。全観測を係数fitに使うため、ここで判断できるのは指定式の数値解と認証値の一致です。 [同梱原文・指紋・原典の所在](../data/README.md#選択後に使う独立参照)

リポジトリ直下で固定coreを用意し、新しい出力先を指定します。既定の関数評価上限は各開始点1,000です。原文のハッシュを確認後、供給式・原座標・開始値をそのまま使用します。

```powershell
py -3.13 scripts/run_linux.py --profile core --run-dir results/nist-current/command -- python scripts/benchmark_nist.py --output results/nist-current/calculation
```

`calculation/report.html` で両開始点の係数、判定、観測対予測と残差を読みます。`calculation/results.json` には原文行番号、54組の保存観測・予測、認証係数、fit値、予算、各指標が入ります。認証予測に対する相対L2誤差と認証RSSに対する相対誤差の**両方が事前許容値 `1e-6` 以下**なら `agreement`、閾値超過なら `disagreement` です。計算に失敗した開始点は `failed` と理由を記録します。欠損した予測を除いた一部の観測だけで一致とは判定しません。 [配布版の係数・全216描画点との独立照合](../docs/validation_history.md#供給式の係数推定)

保存結果の `case_context.source` にはプログラムに固定された従来の大文字URLが入ります。現在の公式案内と認証値はこちらです。 [NISTのデータ説明](https://itl.nist.gov/div898/strd/nls/data/chwirut2.shtml) · [公開認証値](https://www.itl.nist.gov/div898/strd/nls/data/LINKS/v-chwirut2.shtml)
