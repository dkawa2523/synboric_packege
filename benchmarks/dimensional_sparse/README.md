# dimensional_sparse

[main.json](main.json)は固定120 Train / 40 Selection / 140 Final、6入力、元入力AST40節点、加減乗除を保持します。速度・時間・長さ・質量・温度の単位を渡し、不要特徴も探索から消しません。Finalは内挿80・speed範囲外60です。

[study plan](study-plan.json)はspeedの内挿[0.2,2.0] m/sと外挿[2.0,3.0] m/sを分けます。境界は共に含みますが、固定観測にちょうど2.0の行はありません。新しい誤差閾値は仮定しません。Finalは既露出です。

ParFamの稠密な族の事前サイズと、他手法の疎な式サイズを区別します。係数次元の補完を物理係数の識別と呼びません。実行は[共通入口](../README.md)、固定seed・原表hashは[metadata](../../data/dimensional_sparse/metadata.json)を参照します。

主5の同時設定ではworkerの安全上限を900秒とし、元のParFam/PhySO/E2Eの上限を縮めません。PySRはnative288秒、60反復・5集団・80 cycle・集団46、TorchSISSOは展開2・2項・k8を保持します。Torchのworker安全上限は900秒へ広がりますが、行数・候補/特徴予算を削減しません。この設定の再実行結果は未生成です。
