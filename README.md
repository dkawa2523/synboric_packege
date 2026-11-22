# 関数同定基盤

観測・変数・単位・既知式・制約を共通入力し、異なる手法が探した式を同じ条件で評価・比較し、保存後も同じ意味で利用するPythonパッケージです。
処理は **共通入力の凍結 → native探索 → 共通評価・代表間比較 → 保存と再利用** の順です。
中心は **PySR / ParFam / TorchSISSO / E2E / PhySO**。mean/linearは比較基準です。
同じ入力でも探索空間・制約の適用段階・保証は手法ごとに異なります。
0.97は現行の入力・保存形式だけを扱います。旧成果物の読込・移行・再保存用の分岐は持たず、検証は新規実行します。[実行証拠と限界](docs/validation.md)は、各手法の探索性能や科学的な識別性と分けて確認します。

## 使う

WindowsではPythonのlauncherからLinux Dockerを使います。初回は [導入](docs/user_manual.md) を確認してください。

```powershell
python scripts/run_linux.py -- python examples/basic.py --output results/basic
```

これは小さな合成例の探索・Selection比較です。5手法すべての実行や精度保証ではありません。
自分の問題では [入力](docs/user_manual.md) に沿ってCSV、単位、固定split、条件と予算を設定します。

```powershell
python scripts/run_linux.py --config my_problem.json --run-dir results/my_run --compare
```

`my_run`は新しい名前にします。directory名は任意です。比較出力はその中の`outputs/`へ保存します。
既定の出力rootは`results`です。別rootではその中へ新しいrunを作ります。
探索のみなら`--compare`を省略します。比較は採用判断・再fit・Final採点を行いません。
必要な手法を `search.engines` に指定します。通常起動は全手法を事前確認し、観測ペアなどの解析条件は `--compare --study-plan plan.json` で渡せます。
メモリなどの実行資源は利用可能量と問題に合わせて明示し、上限到達を精度限界と解釈しません。

```text
results/my_run/outputs/
  README.txt     手法の実行状態と固定したSelection代表
  equations.txt  代表式、変数、既知部と推定部、成立条件
  figures/       PNG・SVGと独立した数式画像
  tables/        指標・制約・グラフの元CSV
  metadata/      表示用JSONと出力hash
```

入力、候補、study、comparisonの計算記録は`results/my_run/`に残ります。ライブラリとCLIは同じ`prepare_problem` / `run_discovery`を使い、探索時に問題設定を再提出しません。

## 読む順序

| 文書 | 内容 |
| --- | --- |
| [ユーザーマニュアル](docs/user_manual.md) | 役割、導入、データ・設定、5手法、実行、式・グラフと結果の読み方 |
| [開発者仕様書](docs/developer_spec.md) | 背景、実装の工夫、構成と責務、手法ごとの接続・限界、保存、検証、参考文献 |
| [設計と改修状況](docs/architecture_review.md) | 再現した問題、実装・確認範囲、残件 |

用途別の小例は [examples](examples/README.md)、回帰テストは [tests](tests/README.md)。
開発前に [プロジェクト方針](AGENTS.md) を読みます。版の正本は `pkgs/symbolic/pyproject.toml` です。
source、wheel、実行imageが一致するかは版名だけでなくmanifestとhashで確認します。

## 範囲

単位、既知式、応答条件の全併用に全手法が対応するわけではありません。
未対応は実行前に拒否し、無制約探索や別手法へ置換しません。
有限点の制約適合は全域保証ではなく、良い予測は機構・因果・未知法則の同定ではありません。
Trainで探索、Selectionで代表固定、必要な場合だけFinalを採点します。既露出Finalを未知testへ戻しません。

`data/`・`pretrained/`は入力と資産、`runtime/`はローカル環境、`results/`は実行結果、`build/`は開発生成物です。
これらの個別実行や過去結果は第三者向けのsource手順には含めません。
