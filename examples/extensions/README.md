# 明示的な拡張の例

既知次数の多項式と持込み式を比べる例、不等間隔の観測で一つの周期成分を探す例があります。同じ外部packageに入った独立のモジュールを明示登録し、いずれも基盤の通常の探索・Selection比較・結果packageを使います。

| ファイル | 役割 |
| --- | --- |
| [installed_extension/](installed_extension) | 本体2.2.0を必要とする独立package。NumPy多項式・非連結域・指定点解析を提供するモジュールと、Astropyを使う周期探索モジュールを収録 |
| [periodic.py](periodic.py) | [Lomb–Scargle法の実行手順](#不等間隔の時刻から周期を探す)。周期応答と直線の2例で探索手法を比較し、どちらの式も別のディレクトリへ受け渡す |
| [runtime.py](runtime.py) | 探索した二次式を `f`、持込み式 `g(x)=1+2x` を `g` として比較・解析する。両式を同梱し、同じ新CSVから点値・二点間の差を計算する |

## インストールして実行する

Linux Dockerを用意し、リポジトリ直下のPowerShellで実行します。`--run-dir` はランチャーの記録、`runtime.py --output` は例の計算先です。再実行時は両方に新しい名前を指定します。

```powershell
$extensionCode = @'
from importlib import import_module, metadata
import pathlib
import shutil
import subprocess
import sys
import tempfile

example, module, output = sys.argv[1:]
assert metadata.version('ml-platform-symbolic') == '2.2.0'
with tempfile.TemporaryDirectory(prefix='symbolic-extension-', dir='/tmp') as temporary:
    staged = pathlib.Path(temporary) / 'extension'
    shutil.copytree('/work/examples/extensions/installed_extension', staged)
    subprocess.run([
        'uv', 'pip', 'install', '--python', sys.executable,
        '--no-index', '--no-build-isolation', str(staged),
    ], check=True)
    assert metadata.version('workbench-demo-extension') == '1.0.0'
    extension_module = import_module(module)
    assert 'site-packages' in pathlib.Path(extension_module.__file__).resolve().parts
    print('Installed extension module:', extension_module.__file__, flush=True)
    subprocess.run([
        sys.executable, f'/work/examples/extensions/{example}.py', '--output', output,
    ], check=True)
'@
py -3.13 scripts/run_linux.py --profile core --build --run-dir results/extension-example-execution -- python -c $extensionCode runtime workbench_demo_extension /work/results/extension-example
```

この最後の行は多項式の例を実行します。観測は `y = 1 + 2x + 0.4x²` の合成80行、単位1、宣言域 `[0.2,0.9] ∪ [1.3,2.7]`。Train 48行・Selection 16行・既露出のFinal 16行を固定します。

教材sourceは読取専用なので、書き込み可能な一時領域にコピーしてから、coreのsetuptoolsと導入済みの本体を使って `--no-index` でインストールしています。登録は `register_runtime_extension("workbench_demo_extension", "1.0.0")` です。受取側のCLIも必要な拡張のモジュール・版を `--runtime-extensions` に明示します。

## 予測の差を保存結果と照合する

`results/extension-example/receiver/result/report.html` を開きます。**Method results** で探索のTrain行数・fit回数・費用、**Equation comparison** で元座標ASTの大きさ・同じSelection行での誤差と予測差を確認できます。数量の比較は保存係数での二点の値を示します。

| 受取名 | 左端 `x=0.5` | 右端 `x=1.5` | 右−左 |
| --- | ---: | ---: | ---: |
| `f`（探索した二次式） | 約2.1 | 約4.9 | 約2.8 |
| `g`（持込み一次式） | 2 | 4 | 2 |

二次式の応答差は約0.8大きくなります。二点の間には宣言域外の区間があります。計算先の以下の記録を突き合わせます。

- `receiver/f-points/predictions.csv` と `receiver/g-points/predictions.csv` では、新CSVの `left, gap, right` 各行に点値または無効理由が付きます。`gap` の `x=1.1` は域外です。
- `receiver/f-difference/` と `receiver/g-difference/` は `left` と `right` の差を計算した結果です。各 `predictions.csv` に両行ID・点値・単位、`inputs.csv` と `prediction_info.json` に実使用入力と演算が残ります。
- `verification.json` の `endpoint_differences` で両式の差、`max_absolute_error` で採用した式と合成観測の点値の最大絶対誤差を確認します。比較した二式を受け渡し、教材の許容値 `1e-6` で予測用途に採用したのは `f` です。Finalの照合は既知の次数族の技術確認に使います。

## 自分の問題に登録する

同じ登録の後、自分のCSV・固定分割を指定したProblemを `prepare_problem` に渡します。`search.engines = ["numpy_polynomial_demo"]` と `search.engine_options.numpy_polynomial_demo.degree` を指定し、`run_discovery` で予定のseedを選びます。教材が扱うのは入力一列、入出力の単位1、次数1〜4です。加算・乗算と、次数2以上なら整数乗を許可します。比較相手は `create_study` の `sources` に元の単位・係数で指定できます。

別環境で実行するときは、凍結した実装指紋に一致する拡張を明示的に導入します。手法固有の検査や公開境界を実装する手順は開発者仕様書にあります。 [共通入力と比較の手順](../../docs/user_manual.md#5-探索と比較を実行する) · [adapterを追加・変更する](../../docs/developer_spec.md#adapterを追加変更する) · [利用例一覧](../README.md)

## 不等間隔の時刻から周期を探す

一列の時刻から `offset + sine × sin(ωt) + cosine × cos(ωt)` を探索する外部手法が `lomb_scargle` です。上のインストール節で定義したPowerShell変数 `$extensionCode` を使って実行します。

```powershell
py -3.13 scripts/run_linux.py --profile core --run-dir results/periodic-execution -- python -c $extensionCode periodic workbench_lomb_scargle /work/results/periodic-example
```

1. `results/periodic-example/receiver/oscillation/result/report.html` の **Equation comparison** で、周期式とlinearの代表が同じSelection 30行でどれだけ違うかを読みます。不等間隔の時刻120行をTrain 60・Selection 30・Final 30に固定し、公開CSVのmsを作業秒へ換算します。変位の単位はmです。合成応答の0.733 Hzはグリッド点の間にあり、0.74 Hzが選ばれました。Selection RMSEは周期式0.0365 m、linearの代表（定数式）0.4644 mです。
2. `receiver/trend/result/report.html` は同じ時刻、分割、予算で、観測を直線にした対照例です。周期モデルのTrainスコアは0.26 Hzで最大になりますが、Selection RMSEは0.6658 m、直線は約 $2.3 \times 10^{-15}$ mです。レポートの固定式監査では、Selectionで定めた同じ二式をFinal 30行で再fitせずに採点しています。合成則を明示した既露出のFinalで、用途閾値や採用判断は設定していません。
3. **Method results** で両手法の経過時間と入力行数を確認します。各ケースの `discover/lomb_scargle/0/engine_summary.json` にグリッド61点のrank検査・スコア計算、選択周波数での係数fit、照合用のnative予測呼出し数が残ります。参照先の `periodogram.json` にグリッド全体のスコア、評価不能な点の理由と選択点があります。

受取側には標準の式演算と入力仕様が入ったpackageを移設しています。各ケースの `receiver` で新しいプロセスが両式を実行し、`verification.json` に保存係数から独立に計算した点値との最大絶対差・域外理由を記録します。インストール用コマンドが終了した後、新しいcoreコンテナーで点予測できます。新CSVは秒です。時刻9秒の行は、元の宣言域0〜8秒の外にあるため理由が残ります。

```powershell
$receiver = 'results/periodic-example/receiver/oscillation'
py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic predict "$receiver/result" --subject lomb_scargle --data "$receiver/new-input.csv" --units "$receiver/units.json" --run-dir "$receiver/periodic-points"
py -3.13 scripts/run_linux.py --profile core -- python -m ml_platform_symbolic predict "$receiver/result" --subject linear --data "$receiver/new-input.csv" --units "$receiver/units.json" --run-dir "$receiver/linear-points"
```

### 自分の時系列への指定

`register_runtime_extension("workbench_lomb_scargle", "1.0.0")` の後、`search.engines` に `lomb_scargle`、`search.engine_options.lomb_scargle.frequencies_hz` に正・有限・厳密な昇順の数値配列を指定します。例は0.20〜1.40 Hzの61点、0.02 Hz刻みです。入力は作業単位が秒となる時間列一つ、目的変数は単位を宣言します。演算は `add,mul,sin,cos` が必要です。単位付きのoffsetと振幅を組み立て、元入力での式サイズ・単位を共通評価で確認します。既知外枠、生成中の応答やtarget境界の強制は対応範囲外です。詳細は[外部adapter本体](installed_extension/workbench_lomb_scargle.py)にあります。

固定したAstropy 7.2.3の `LombScargle` は平均項をfitする1調和モデルです。各周波数について倍精度で `method="chi2"` を使い、最良定数モデルからの重み付き残差平方和の減少割合を計算します。Trainの重みは `fit_risk: rows` または `equal_groups` に従います。周波数はHz（毎秒のサイクル数）、実行式の `omega` は選択した `2πf` rad/sで固定し、残り3係数はその周波数でfitした値を保存します。係数表での固定は、Trainで周波数を選んだ後の状態です。 [Astropyの規格化と単位](https://docs.astropy.org/en/stable/timeseries/lombscargle.html#periodogram-normalizations) · [使用版の実装](https://github.com/astropy/astropy/blob/v7.2.3/astropy/timeseries/periodograms/lombscargle/implementations/chi2_impl.py) · [Zechmeister & Kürster (2009)](https://arxiv.org/abs/0901.2573)

標準化スコアの分母がゼロの定数系列、または全グリッド点で設計行列の数値rankが3未満なら識別した周期式は0件です。複数点で同じ最大スコアの場合は先の点を選びます。観測時刻によるalias、探索範囲と刻みで候補周波数は変わります。ピークの有意性や周期の信頼区間はこの手法で計算していません。 予算の期限に達した時点でグリッドに未評価点があれば、完了したスコアと件数を `partial` として保存し、グリッド全体で最大の周波数の選定と予測式の発行を保留します。単一の計算中に外側の実行上限に達した場合の状態はランチャーの終了記録に残ります。
