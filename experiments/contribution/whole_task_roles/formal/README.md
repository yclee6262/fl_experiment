# 第二輪正式整任務角色移除

[protocol.json](protocol.json)固定六個工作包的資料來源、案例、重播、成本及統計規則。主分析對 A（錨點）、M（模型）、J（共同）分別移除後，固定原交付求解器重解。用同一等權同儕評分器評估反事實與原交付的絕對目標損失。Full-panel 是同端點的評分器診斷。A、M 用於兩個獨立獎金池的研究試算，J 用於聯合效果與非加成性診斷。

E1／E2 讀取各自原選擇、模型、錨點和 trace，重播勝出分支。E3 固定 20 隊與 200 份原反推準備資料，每組起點保留原 w，建立 600 組雙分支交付，全部重載模型重播兩分支。E4／E5 共用 E1 各條件最低的兩個固定 seed。E6 以 E1–E3 原始回覆診斷投影，保留不可比較的投影前後損失。

## 重現

從實驗 repo 根目錄以相同版本的 Python、PyTorch、NumPy 及 SciPy 執行，指定尚不存在的輸出路徑。manifest 保存程式與輸入的 SHA-256、程式工作樹、依賴版本及命令。實驗分支的 `--resume` 會檢查已產生檔案及輸入、程式版本，幾何檢查失敗的角色仍保留原紀錄和缺值。

```sh
set -e
export KMP_USE_SHM=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
result_root=outputs/round2_whole_task_roles/REPRODUCTION
experiment=experiments.contribution.whole_task_roles.formal
for package in E1 E2 E3 E4 E5; do
  python -m "$experiment.run" "$package" --output-root "$result_root"
  python -m "$experiment.verify" "$result_root/$package"
done
python -m "$experiment.analyze" "$result_root"
python -m "$experiment.verify_analysis" "$result_root"
MPLBACKEND=Agg python -m "$experiment.figures" "$result_root/analysis"
```

單批實驗也可由 `python run.py round2-whole-task-formal --help` 啟動。E1–E5 每批保存 `manifest.json`、逐案壓縮 JSON 及 `independent_acceptance.json`。`analysis/` 保留逐案、逐臂、逐隊分析、重抽樣區間、敏感度及 E6 投影。評分缺值不填零。配對 TV 含獎金保留，m=15 為全樣本參照。子集的描述性區間依團隊重抽樣。兩張 PDF 由驗收後的 CSV 生成。保留原歷史輸出中 manifest 指定的 models、準備紀錄與 trace，才能重跑正式搜尋。
