# 方法與流程測試

[論文 v5（190 頁）第四輪 RQ3 實驗及重現指南](../experiments/contribution/round4_evaluation/README.md) ｜ `python run.py round4 --help`。C 批請使用專屬環境。

從 repo 根目錄執行 `python -m pytest -q`。

測試範圍包括 box constraints、數值 FedAvg、十法的權重組成及 cached evidence、支持訊號、paired analysis 與缺失／重複案例處理。另以 `test_alpha_calibration.py` 保留獨立校正研究的接受／拒絕、停止與結算回歸案例；本機封存的其他探索不再收集。

單元測試不需要歷史模型；用完整本機資料重播初始化、角色與成本，需依各實驗 README 另行執行。快照目錄保留的是歷史求解器，不自動當作本次 pytest 的額外測試套件。

`test_alpha_solver_diagnostics.py` 驗證數值診斷的差分設定在例外後恢復、推論精度介面與原模型等價，以及拒絕覆寫輸出；歷史模型的逐案重播由 `experiments/alpha/solver_diagnostics/` 執行。

`test_whole_task_roles.py` 驗證兩種原分支重播、三個角色介入、投影、同儕計分與查詢守恆，並檢查零權重、單人與空聯盟的缺值狀態。

`test_round2_offline.py` 與 `test_stage4_requirements.py` 覆蓋離線分析中的 reserve、金額換算、起點規模、風險條件、零預算及無最低成本候選的情況。
