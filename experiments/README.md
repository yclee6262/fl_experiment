# 實驗入口

[論文 v5（190 頁）第四輪 RQ3 實驗及重現指南](contribution/round4_evaluation/README.md) ｜ `python run.py round4 --help`。C 批請使用專屬環境。

從專案根目錄執行 `python run.py <入口> [參數]`。輸出使用新資料夾。

| 入口 | 用途 | 詳細說明 |
|---|---|---|
| `stages` | 資格、招募、反推、搜尋、可選剪枝與結算 | [shared](shared/README.md) |
| `baseline` | FedAvg 訓練反推與協作流程比較 | [baselines](baselines/README.md) |
| `initialization` | U/Q/E/S 與六種兩兩混合的十法重播 | [alpha](alpha/README.md) |
| `alpha-roles` | 受控輸出偏差、十法及目標／方向權重2×2 | [alpha/weight_roles](alpha/weight_roles/README.md) |
| `nonzero-initialization` | 四目標下的十法初始化與硬查詢上限 | [alpha/nonzero_targets](alpha/nonzero_targets/README.md) |
| `nonzero-subspace` | K<D、實際秩、非零目標及全空間比較 | [baselines/nonzero_subspace](baselines/nonzero_subspace/README.md) |
| `nonzero-roles` | 固定團隊重新反推四目標與角色介入 | [contribution/nonzero_targets](contribution/nonzero_targets/README.md) |
| `alpha-summary` | 彙整十法既有結果與配對比較 | [alpha/analysis](alpha/analysis/README.md) |
| `coalition` | 枚舉一至三人聯盟及預算比較 | [coalition](coalition/README.md) |
| `roles` | 固定端點下的錨點／模型／聯合效果與分潤 | [contribution](contribution/README.md) |
| `settlement-replay` | 以保存分數重算服務費、影子獎金與保留額 | [contribution/settlement_policy](contribution/settlement_policy/README.md) |
| `start-stability` | 固定模型的反推／求解起點、角色與影子付款穩定度 | [contribution/start_stability](contribution/start_stability/README.md) |
| `sampling` | 既有搜尋路徑的抽樣分配差異 | [contribution](contribution/README.md) |
| `contribution` | CA+V、CA+CM、J、完整 LOO 冷快取成本重播 | [contribution](contribution/README.md) |
| `loo-scaling` | 合格乾淨團隊的人數、維度與交互作用探索 | [contribution](contribution/loo_allocation_validation/README.md) |
| `loo-allocation` | LAST_J、CUM_A 對完整 LOO 的分配誤差與peer成本 | [contribution](contribution/loo_allocation_validation/README.md) |
| `calibration` | 獨立的 alpha 校正迴圈研究 | [alpha_calibration](alpha_calibration/README.md) |

初始化與角色實驗固定案例，和包含招募、剪枝及付款的完整流程是不同設計。alpha 校正研究獨立保留於 `alpha_calibration/`；比例搜尋與其他探索位於本機封存區。

`paired-benchmark`：正式配對決策與資源比較，詳見[baselines/paired_benchmark](baselines/paired_benchmark/README.md)。

`round2-decision` 與 `round2-small-shifts`：重用既有模型的第二輪反推、資格、初始化和求解器比較。另有保存資料的[分析與重現說明](baselines/round2_followups/README.md)。

`rq2-small-offset-eu`：[小幅單一偏移的 EU 補充比較](alpha/small_shifts/eu_supplement/README.md)，沿用原模型、錨點與 U／Q 的交付結果。

`round2-whole-task-roles`：按原交付求解器重解錨點、模型與共同角色移除的 [N1 pilot](contribution/whole_task_roles/README.md)。

`round2-whole-task-formal`：兩目標的正式角色移除、雙分支多起點重播及敏感度分析。詳見[正式規約與執行](contribution/whole_task_roles/formal/README.md)。

`round2-role-offline`：重驗第二輪結果並離線分析評分、穩定性、成本與容忍度。詳見[第四階段分析](contribution/whole_task_roles/offline/README.md)。
