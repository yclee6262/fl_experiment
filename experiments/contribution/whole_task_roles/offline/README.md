# 第二輪第四階段離線分析

以驗收過的 E1–E6、第二階段已保存的配對資料與終態查核摘要為輸入。此入口只讀保存結果，僅產生衍生統計與圖。主規格見 [protocol.json](protocol.json)。

| 主題 | 主要輸出 |
| --- | --- |
| W1 | 逐案搜尋權重、逐模型固定端點評分重算與全體摘要 |
| W2 | 逐隊有效分母、兩種聚合的配置、按隊區間及跨 m 配對差 |
| W3 | 每案、分角色、求解器與隊伍規模的成本分流，多任務交叉及累積量 |
| W4 | 含 reserve 的門檻曲線、共享起點的雙池風險、成本前緣及試算中的最低成本候選 |
| N3–N6 | 原始配對的家族校正區間、資格、名冊、搜尋秩、既有終態 MSE，以及歷史賽局 |

## 重現

從實驗 repo 根目錄執行。來源快照及逐檔雜湊保存在結果目錄，原資料由 manifest 指定的各歷史路徑提供。`N5_terminal_audit_source.txt` 為前階段 FedAvg 終態行的唯讀摘錄，第四階段核對它的來源及六組界線。

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 KMP_USE_SHM=0
archive=outputs/round2_revision/stage4_v1
result=outputs/round2_revision/stage4_reproduced
module=experiments.contribution.whole_task_roles.offline
python -m "$module.run" --output-dir "$result" --n5-receipt "$archive/N5_terminal_audit_source.txt"
python -m "$module.verify" "$result"
python -m "$module.requirements" "$result"
python -m "$module.verify_screens" "$result"
MPLBACKEND=Agg python -m "$module.figures" "$result"
python -m pytest -q
```

在 `stage4_v1` 的初次正式執行中，`--n5-receipt` 指向本機暫存中的來源摘錄。相同 bytes 已保存於 `N5_terminal_audit_source.txt`。完成正式分析之後才執行規模試算。兩步各有 manifest 和獨立驗收。金額、風險與成本的試算格點都是描述性分析。應用端事前條件、獨立交付及角色歸因驗證是正式付款的前提。
