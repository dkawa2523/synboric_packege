# Langmuir

[main.json](main.json)は全17実測をTrain11 / Selection3 / Final3へ固定します。CSV圧力はkPa、吸着量はmol/kgです。新入力はCSV座標を直接宣言し、共通の単位変換で圧力を換算します。列・行・splitを変えません。

自由探索の式と機構を仮定した参照式は別の知識条件です。次元の成立、予測精度、機構・係数の識別を分け、有次元log等の変換拒否は失敗理由として保存します。少数点の誤差差だけで機構を決めません。

[study plan](study-plan.json)は既露出Finalを保持します。実行は[共通入口](../README.md)、原表・出典・licenseは[metadata](../../data/langmuir/metadata.json)を参照します。
