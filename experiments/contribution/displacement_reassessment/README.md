# I2-H-S｜保存端點的位移扣除重評

這是第三輪 I2-H 的離線補充。從已保存的 SLSQP 實際交付點辨別可唯一回推的係數。以方向接受狀態及查詢紀錄重建各錨點累積位移，在同一案例比較扣除端點、原有整任務／最後一輪角色移除，以及有號方向投影。

從 repo 根目錄執行。輸入需有正式 E1–E3、歷史 Task 11、N1 已保存路徑，以及論文庫 round-3 的 B02/B03、R2 與 I2-H 結果。只需展示規約或讀取既有結果時，直接開啟保存的試算檔。

~~~sh
revision=materials/round-3
destination=outputs/displacement_reassessment/NEW
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m experiments.contribution.displacement_reassessment.analyze --revision "$revision" --output-dir "$destination"
python -m experiments.contribution.displacement_reassessment.diagnostics --revision "$revision" --results "$destination"
~~~

首個入口拒絕已存在的結果目錄。前向評分只用原有端點及可行的代數扣除點，用 float32 輸入、CPU、同一 checkpoint，優先重用既有預測。第二個入口純資料分析，拒絕覆寫個別結果。

- **coefficient-cases.json**、**coefficient-truth-*.csv** 保存係數重建、秩、零空間擾動、可行性與真值配置。最小範數表示及人為移位只作敏感度對照。
- **directional-points.jsonl**、**scores.csv** 保留原點、替代端點、符號、缺值及範圍。越界扣除點沒有獎金配置。
- **common-comparisons.csv**、**case-*-comparison.csv**、**common-single-start-stability.csv** 保存共同案例的兩種比較口徑及原始起點敏感度。
- **manifest.json**、**evaluation-cost.csv**、**new-predictions.csv** 保存輸入指紋與邏輯、去重和重用成本。new_if_alone 依方法計，同一點若被多方法重用，只在 manifest 的實際執行量算一次。
- **S05-frozen-12.json** 與 CSV 保存依種子排序選出的 12 個候選及末輪凍結狀態。程式從已記錄的 query 順序還原狀態與原步長，未執行末輪回放或反事實搜尋。

跨估計對象的 TV 是配置差異。同一估計對象不同評分器的 TV 是相對於該定義之合成參照的差異。

## I2-H-F｜S05 正式末輪 A/M/J

[固定規約](s05_protocol.json)只使用 I2-H-S 已凍結的 12 案。執行順序為完整末接受輪回放、三類反事實及共同評分。回放失敗保留該案失配並繼續；不改用另一案。逐臂固定 32-panel 上限，階段及全包模型呼叫各自硬限。該入口不會重跑原完整搜尋。

~~~sh
revision=materials/round-3
study=outputs/displacement_reassessment/NEW-S05
frozen=outputs/displacement_reassessment/i2-h-s-20261208
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m experiments.contribution.displacement_reassessment.s05 --frozen "$frozen" --formal outputs/round2_whole_task_roles/formal_v1/E3 --revision "$revision" --output-dir "$study"
python -m experiments.contribution.displacement_reassessment.s05_analysis --run "$study" --frozen "$frozen" --output-dir "$study/analysis"
python -m experiments.contribution.displacement_reassessment.s05_figures "$study/analysis" "$study/figures"
~~~

首命令會對既有模型進行凍結末輪及端點推論。已有正式結果時，可以直接閱讀保存結果或只用後兩個離線入口，無須再呼叫模型。新的分析和圖檔應使用不存在的輸出目錄。結果包含逐筆 query-ledger.jsonl、原輪與每臂有效性、兩類 TV、成本清冊及來源指紋。S05 的 pooled 僅作研究參照，等權完整面板是對照。M 的同目標量由固定端點回覆還原，沒有另增評分器或預算。
