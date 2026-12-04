# 門檻內的小幅單一模型偏移

[protocol.json](protocol.json) 固定 90 組已訓練 clean 模型、Task 10 的單一偏移者輪替、+0.1／+0.2／+0.3、T=−0.5／+0.5、U/Q 以及 200+200 的搜尋預算。以同樣的本地反推初值重算盲測、原 T=0 資格反推，以及任務目標錨點。完整資料及實際通過兩道門檻的子組各使用六個比較的校正家族。

```sh
python run.py round2-small-shifts --workers 1 --output-dir NEW_RUN
python -m experiments.baselines.round2_followups.analyze --source NEW_RUN --output-dir NEW_ANALYSIS
```

保留原模型及固定成員，不重做招募。+0.3 的資格效果依逐案 MSE 及可行性驗證判斷。偏移、模型查詢、原始資料來源與統計分析都可在 [第二輪重現說明](../../baselines/round2_followups/README.md) 審核。

[EU 補充實驗](eu_supplement/README.md)沿用同一批保存模型、資格判定、盲測預測及任務錨點，只新增 EU 搜尋。統計將主要合格聯盟與完整固定名冊分開。
