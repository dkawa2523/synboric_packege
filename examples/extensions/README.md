# 明示的な拡張の例

探索手法、実行域、追加解析を明示登録し、別workerで呼び出された実装が保存後も同じ意味で使えることを確認する教材です。二次多項式のfamilyを実行前に指定し、二つの区間に分かれた入力域で実行します。

| ファイル | 役割 |
| --- | --- |
| [installed_extension/](installed_extension) | 本体とは別にインストールする教材package。既知次数のNumPy polynomial adapter、非連結domain、領域確認evaluator |
| [runtime.py](runtime.py) | 別workerでの発見・解析と保存後推論を確認。`--output` は新しいdirectory |
| [feasible_response_evaluator.py](feasible_response_evaluator.py) | 実行可能方向の解析を加えるevaluator。単体のCLIではない |
| [residual_quantiles_evaluator.py](residual_quantiles_evaluator.py) | 保存残差の経験分位を加えるevaluator。信頼区間ではない |

本体2.2.0と教材extension 1.0.0を、通常のcoreで導入します。次のPowerShellはリポジトリ直下で実行します。 `--run-dir` はランチャーの実行記録、`runtime.py --output` は例の計算結果です。両方に新しい保存先を指定します。

```powershell
$extensionCode = @'
import importlib.metadata
import pathlib
import shutil
import subprocess
import sys
import tempfile

assert importlib.metadata.version('ml-platform-symbolic') == '2.2.0'
with tempfile.TemporaryDirectory(prefix='symbolic-extension-', dir='/tmp') as temporary:
    staged = pathlib.Path(temporary) / 'extension'
    shutil.copytree('/work/examples/extensions/installed_extension', staged)
    subprocess.run([
        'uv', 'pip', 'install', '--python', sys.executable,
        '--no-index', '--no-build-isolation', str(staged),
    ], check=True)
    assert importlib.metadata.version('workbench-demo-extension') == '1.0.0'
    extension_module = importlib.import_module('workbench_demo_extension')
    assert 'site-packages' in pathlib.Path(extension_module.__file__).resolve().parts
    print('Installed extension module:', extension_module.__file__, flush=True)
    subprocess.run([
        sys.executable, '/work/examples/extensions/runtime.py',
        '--output', '/work/results/extension-example',
    ], check=True)
'@
py -3.13 scripts/run_linux.py --profile core --build --run-dir results/extension-example-execution -- python -c $extensionCode
```

`/work`は読取専用なので、buildする教材sourceだけをcontainerの`/tmp`へコピーします。coreに固定されたsetuptoolsを使い、依存resolverを有効にしたまま、導入済みの本体2.2.0との整合を確認します。extensionの導入は`--no-index`で行い、導入後は同じcontainerのPythonで実行します。container終了後も`results/extension-example`とlauncherの実行記録はhostに残ります。再実行時は上の二つの保存先を新しい名前へ変更してください。

終了時は `results/extension-example/verification.json` で探索と領域評価の状態、保存モデルのハッシュ、再読込後の予測の最大絶対誤差を確認します。合成データのFinalは既露出と宣言しており、ここでの誤差は既知familyの接続と保存後の再現を評価するための値です。

別環境で実行する場合も、凍結した実装指紋に一致する拡張を明示的に導入します。保存モデルの読込と拡張の導入は別の操作です。[拡張手順](../../docs/developer_spec.md#adapterを追加変更する) [利用例一覧](../README.md)
