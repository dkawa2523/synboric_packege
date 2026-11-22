# 0.97.0の検証範囲と限界

保存済みの最終検証記録を要約します。対象runtimeは111ファイル、payload SHA256は`05b8cd693e1d3921e37be386fc7e53eabe9cd7ab801f00ed62addad8a9618350`です。通常回帰と主5手法nativeの実行前後で、このpayloadが一致しています。

| 検証 | 実行結果 | 確認した範囲 |
| --- | --- | --- |
| 通常回帰 | 1685 passed / 9 skipped / 224 native deselected / 失敗0 | 共通入力・数量意味・評価・保存・実行境界の回帰。skipとdeselectは実行済みの証拠に数えません |
| PySR / ParFam / TorchSISSO / E2E / PhySOのnative受入 | 10 passed / skip0 | 維持対象のnative探索・単位・既知外枠・独立対照・保存再読込。classic9件、E2E1件 |
| 公式installed Julia/CICO経路 | 3 passed / skip0 | installed sourceとの一致、8ケースの7採用/1保留、負対照、8保存予測のbytes一致、単位条件、Finalアクセス0 |
| 未知関数の数量境界 | native2 passed | Kとmでの仮引数・出力・共有関数の数量宣言と保存後の一致 |

導電率・反応速度の2合成例では単位換算、宣言済み式の係数fit、元観測への予測、保存後の値とmaskのbytes一致を確認しました。NIST Chwirut2は全54行・公式2開始点で認証値との一致を確認していますが、holdout評価ではありません。Langmuirは現行設定で新規実行し、148記録・4代表・6ペアと、その4代表の保存後再利用を確認しました。

これらは固定環境での接続・意味・保存の受入です。全ベンチマークと主5手法の性能総当たり、任意の物理モデルの発見、因果、構造不確かさ、一般非線形の大域区間を実証したものではありません。LangmuirのSelection3点や単位unknownの候補から、吸着機構や係数一意性を断定しません。手法固有の未対応、無効値、予算不足、解析上の保留を成功へ読み替えません。

詳細な実行記録・JUnit・数値出力はローカルの`results/acceptance/current/`に保存します。主要記録は`verification.json`、`core-final/verification.json`、`native-final/verification.json`、`cico-final/verification.json`です。生成結果はソースリポジトリへ含めません。検証の責務は[tests/README.md](../tests/README.md)、現在の仕様は[開発仕様](developer_spec.md)、実行方法は[利用手順](user_manual.md)を参照してください。
