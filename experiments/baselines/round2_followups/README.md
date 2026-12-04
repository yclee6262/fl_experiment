# 第二輪配對決策與既有證據查核

[protocol.json](protocol.json) 鎖定重用 Task 8 的四項實驗。每項用獨立輸出路徑與 manifest，包含來源、環境、程式雜湊及每個案例的校驗值。原模型、正式分潤及主基準維持原有設定。案例涵蓋先期指定的 seed，不依結果增減。

## 執行

從專案根目錄使用保存來源與數值環境。正式環境為 Python 3.11.5、NumPy 1.24.3、SciPy 1.13.1、PyTorch 2.2.1，CPU。啟動各程序時限制 BLAS／OpenMP 為一個執行緒。單程序模式可避免環境的共用記憶體限制；可用環境才設定多程序。以下 NEW 為不存在的路徑。

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 KMP_USE_SHM=0
python run.py round2-decision stage0_off --workers 1 --output-dir NEW_STAGE0
python run.py round2-decision nonzero_full --workers 1 --output-dir NEW_NONZERO
python run.py round2-decision d10_initializers --workers 1 --output-dir NEW_D10
python run.py round2-decision slsqp_steps --workers 1 --output-dir NEW_STEP
python run.py round2-small-shifts --workers 1 --output-dir NEW_SHIFTS
python -m experiments.baselines.round2_followups.analyze --source NEW_RUN --output-dir NEW_ANALYSIS
```

`--smoke` 使用各工作包首個原案例，輸出須另存，不能納入正式統計。`--resume` 只接受同一來源、規約、程式與環境的原 run，既有完整 case 依雜湊驗證。五個正式工作包的常用輸出位於 `outputs/round2_revision/`。真值只作評估，用戶可追溯每列「選定的 X、objective、預算及查詢」至逐案 JSON。分析目錄有逐案配對、整組校正區間、個案有效數與成本紀錄。小幅偏移的獨立規約及說明見 [small_shifts](../../alpha/small_shifts/README.md)。

| 工作包 | 比較範圍 |
|---|---|
| Stage 0-off | 90 個不相容比例 0.3 的案例。保持 Stage 1 盲測品質訊號、殘差多樣性、出價及預算，關閉硬裁切 |
| 非零完整決策流程 | T=+0.5 的 180 案，重做資格反推、招募、錨點、所有搜尋與兩種 FedAvg 的反推。成員原組不變時重用對應已訓練模型。延續表 6.1／6.2 的 Stage 0–3 決策及成本口徑 |
| D=10 初始化 | 60 案，每案保留同一組模型、成員及錨點，重用 U 並新增 Q、EU 搜尋。逐案保存線性／仿射秩和實際交付分支 |
| 差分敏感度 | 每個 D×ρ 的前 10 seeds，四個步長、同一 200-panel 係數分支與原起點。供數值診斷，求解器預設維持原值 |

## 既有資料

```sh
python -m experiments.baselines.round2_followups.audit_direction \
  --source outputs/paired_benchmark/task8_formal_v1 --output-dir NEW_DIRECTION_AUDIT
python -m experiments.baselines.round2_followups.audit_saved_statistics --output-dir NEW_BOUNDS
python -m experiments.contribution.start_stability.analyze_multistart \
  --source outputs/contribution_start_stability/task11_formal_v1 --output-dir NEW_MULTISTART
```

方向重播使用保存的 query oracle。它可核對交付與接受路徑的對齊，尚未驗證獎金分數。統計查核保留原配對及家族校正，另出事後界限與三種重用情境。多起點分析以團隊為單位，估計的是正式政策未釋出獎金時的條件配置敏感度。三項均不新增模型查詢。

重現套件需要原 Task 8、Task 5、Task 10 與 Task 11 的資料、模型及已核對快照。使用各 manifest 的輸入路徑和 SHA-256。資料若留在作者與審查者已核准的封存，請從封存複本取用；整理包保留本輪程式、protocol、結果及來源校驗清單，不包含原模型檔及私有對話。
