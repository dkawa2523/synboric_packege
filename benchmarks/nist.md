# NIST Chwirut2の係数推定

指定された式exp(-b1*x)/(b2+b3*x)と公式2開始点を使い、全54観測で共通係数solverを確認します。構造探索・機構の真偽・holdout精度・大域最適性の証明には使いません。単位1は原典の数値座標で、物理単位の推定ではありません。

実行前に、認証予測への相対L2誤差と認証RSSへの相対誤差を両方1e-6以内と定めます。前者は認証予測ベクトル、後者は通常の重みなしRSSを参照します。公式の両開始点をそのまま使い、全行を保持し、restart・初期値補正・別の式族への置換をしません。既定は各開始点1000関数評価です。有限結果、solver失敗、許容値との不一致を分けます。

```powershell
python scripts/run_linux.py --profile core -- python scripts/benchmark_nist.py --cases Chwirut2 --output results/nist-current/calculation/results.json
```

scripts/benchmark_nist.pyはoffline専用です。原典hash、開始値、認証値、fit値、観測数、原文行番号、予算、ライブラリ版、各指標、失敗理由を保存します。終了成功は出力作成を示し、全試行が基準達成したことを意味しません。欠損/破損入力は取得し直さず拒否します。

原典はNIST ITL StRD、ローカルの[data/nist/Chwirut2.dat](../data/nist/Chwirut2.dat)はCeres mirrorの原文です。SHA256はc37e5522a34f9a57e18d7d10f8736202eabc0c33b8e7ad0010e618db04b57411へ固定します。[NIST-PD notice](../data/nist/LICENSE-NIST-PD.txt)を保持します。このnoticeを他のコレクションへ拡張しません。

取得元: https://raw.githubusercontent.com/ceres-solver/ceres-solver/master/data/nist/Chwirut2.dat 。公式説明: https://www.itl.nist.gov/div898/strd/nls/data/Chwirut2.shtml 。mutable URLから取得し直す場合も同じbyte hashが必要です。

fast testは原文解析・全行保持・認証objectiveの再現、予測誤差とRSSの区別を確認します。実solverによる最適化と独立に扱います。
