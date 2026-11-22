# nonlinear_noisy_ood

[main.json](main.json)は固定192 Train / 48 Selection / 120 Final、全2入力を保持します。Finalは内挿60・入力範囲外60です。複合非線形、相互作用、全区画でσ0.05のGaussianノイズを持ちます。真式/clean値はscorer-onlyで、nativeへ渡しません。

[study plan](study-plan.json)はregion層別とRMSE0.15の条件を保持し、全体平均で外挿の失敗を隠しません。Finalは既露出です。新係数や新しい点を、未知物理や事前学習から独立した法則の証拠と呼びません。

実行は[共通入口](../README.md)、固定seed・表/split hashは[metadata](../../data/nonlinear_noisy_ood/metadata.json)を参照します。
