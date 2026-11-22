# NOAAの同地点年次監査

[main.json](main.json)はNOAA USCRNのNC Asheville 8 SSW、WBAN53877で2022年364行をTrain、2023年365行をSelectionにします。内部Finalはありません。2026年の別表は302行、2025年の既取得表は364行です。両方の原payload・欠測/補正IRによる除外台帳・取得metadataを保持します。

同地点の年次検証であり、地点間転移の実証ではありません。並行観測の日平均気温と日積算日射から、同じ日の補正済みIR地表温度を予測します。翌日予報ではありません。日射MJ/m²を1e6/86400で24時間平均W/m²へ換算し、温度degCのoffsetを保持します。

[study plan](study-plan.json)はSelection代表固定後の絶対RMSE3 Kと、宣言した入力領域でのlinearから0.1 K改善を別々に確認します。閾値は例示の工学条件です。外部表のhistoryはknown_exposedで、既取得表の再利用を未使用testと呼びません。入力範囲内の表から実測OODを主張しません。

実行・外部採点は[共通入口](../README.md)、採用する表は[data/noaa/external-2026/request.json](../../data/noaa/external-2026/request.json)、出典と列の意味は[protocol](../../data/noaa/protocol.json)を参照します。
