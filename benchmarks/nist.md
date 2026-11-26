# NIST Chwirut2の係数推定

指定された $f(x)=exp(-b_1x)/(b_2+b_3x)$ を、公式の2開始点から全54観測に当てはめ、共通係数solverの数値結果を公開認証値と照合します。全観測をfitに使うため、判断の対象は指定式についての参照一致です。式の座標には原典の数値を使用します。

実行前に、認証予測への相対L2誤差と認証RSSへの相対誤差を両方1e-6以内と定めます。前者は認証予測ベクトル、後者は通常の重みなしRSSを参照します。公式の両開始点をそのまま使い、全行を保持し、restart・初期値補正・別の式族への置換をしません。既定は各開始点1000関数評価です。有限結果、solver失敗、許容値との不一致を分けます。

```powershell
py -3.13 scripts/run_linux.py --profile core -- python scripts/benchmark_nist.py --cases Chwirut2 --output results/nist-current/calculation/results.json
```

`results.json` は原典のハッシュ、開始値、認証値、fit値、観測数、原文行番号、予算、ライブラリ版、各指標と失敗理由を保存します。 `results.report/report.html` で **Full-data fit** の観測図と試行ごとの判定を読みます。各開始点の `agreement`、`disagreement`、`failed` は保存した指標と理由で確認します。入力が欠損または認証ハッシュと不一致の場合は実行を拒否します。

原典はNIST ITL StRD、ローカルの[data/nist/Chwirut2.dat](../data/nist/Chwirut2.dat)はCeres mirrorの原文です。SHA256はc37e5522a34f9a57e18d7d10f8736202eabc0c33b8e7ad0010e618db04b57411へ固定します。[NIST-PD notice](../data/nist/LICENSE-NIST-PD.txt)を保持します。このnoticeを他のコレクションへ拡張しません。

ローカル原文はCeresの収録版で、同じ内容を取得し直す場合も上記のハッシュを照合します。[Ceresの収録原文](https://raw.githubusercontent.com/ceres-solver/ceres-solver/master/data/nist/Chwirut2.dat) [NISTの認証データ説明](https://www.itl.nist.gov/div898/strd/nls/data/Chwirut2.shtml)

原文解析・全行保持・認証objectiveを確かめるテストと、solverを実際に動かした記録は別の根拠です。[実行と検証](../docs/validation.md)
