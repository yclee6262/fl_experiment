# 第三輪保存端點重評與結算

請從實驗 repo 根執行。下列例子以 `materials/round-3` 為受控副本，依供件清冊保留 `results/` 相對結構。正式合成資料與模型依原 manifest 放在 `outputs/`。以未使用的新輸出路徑執行，保留原結果。程式來源以供件紀錄和各批 manifest 為準。

~~~sh
src=experiments/contribution/round3_delivery
revision=materials/round-3
out=outputs/round3-reproduction
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg

# B01、B05–B07：預讀 E1–E5、既有端點及 stage4_v1。無模型呼叫。
python "$src/run_r3_b1.py" --experiment-root . --round3-root "$revision" --results "$out/b1"

# B02/B03：使用 A03 清冊、已保存模型、端點與 pooled checkpoint。執行前向推論。
python "$src/r3_b2_forward.py" --experiment-root . --round3-root "$revision" --output "$out/forward"
# B04：保留不同實驗批次的共同樣本，輸出 joined-arms.csv 及配置比較。
python "$src/r3_b2_comparison.py" --round3-root "$revision" --forward "$out/forward" --output "$out/b2"

# I2：直接用保存輸入及預測。輸出 metrics.csv、paired-vs-U.csv 和配置表。
python "$src/i2_external_panel_analysis.py" --experiment . --inputs "$revision/results/I2-external-evaluator-supplement" --output "$out/i2"
# I7：讀保存分數、外部端點預測、W3 成本、E1/E2 原端點與 E3 相依結構。
python "$src/i7_settlement_replay.py" --round3 "$revision" --experiment . --output "$out/i7"
~~~

- B1 處理 960 個原始交付，含 4,068 個有效模型臂及 4,062 個有效錨點臂。B05 的幾何分層包含 Host 箱域。輸出 B01/B05/B06/B07 逐臂、分組與規約資料。B1 可保留同種子配對及團隊分層。入口以整批運算，沒有單案例選項。
- B2 有 `--smoke` 小批執行選項。本地供件僅在乾淨副本查指令，未重做前向。完整預期分母為 E1/E2 1,654 個未入選合格面板有效模型臂，E3 2,400 個 pooled 有效模型臂。兩評分器沒有五者共同樣本。
- I2 的保存資料重算使用 `case-inventory.csv`、`base-arms.csv`、`endpoint-predictions.csv`、`provider-inventory.csv`、`blind-predictions.csv` 及原輸入清冊。若需重新建構盲測預測，`i2_frozen_panel_inputs.py --experiment . --round3 "$revision" --output "$out/i2-inputs"` 需提供 E1/E2 原模型、盲測資料及 B2 保存輸出，另有 `--smoke`。此步涉及前向，完整重評新增的資訊與計數依清冊解讀。
- I7 保留 356 個共同 E1/E2 案例及 E3 600 個保存交付。輸出 achievement-by-condition.csv、ledger-summary.csv、e3-m1-tv-by-condition.csv 等。連續研究試算和整數付款規約分開，試算不觸發真實付款。入口整批運算，不重搜、不訓練、無新增模型查詢。
- R1 細分用 `r1_evaluator_common_sample.py --round3 "$revision" --output "$out/r1" --figures "$out/r1-figures"`。R2 補充用 `r2_anchor_supplement.py --round3 "$revision" --experiment . --output "$out/r2" --figures "$out/r2-figures"`。先建立新 `"$out/r2"` 並只複製保存的 anchor-scores.csv，讓同路徑上的報告輸出遠離原研究封存。
- [S05](../displacement_reassessment/README.md) 涵蓋 12 案末輪重播、144 臂及分析。[I3](../anchor_quality_integration/README.md) 涵蓋正式錨點品質和小型外評稽核。兩處均有前向入口，先讀計數與原模型依賴。
