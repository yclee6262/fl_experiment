# Qualification-compatible small offsets · EU supplement

本研究將 EU 加入原有的小偏移 U／Q 配對。三個偏移量、兩個目標及 90 個 source seeds 由原登錄與逐案紀錄決定。資格在原 T=0 門檻檢查時已固定。502 個合格任務是主要母群。另 38 個未通過資格的任務納入獨立的 540 案固定名冊診斷。

## 重現

在專案根目錄使用原 manifest 環境。正式版本為 Python 3.11.5、NumPy 1.24.3、SciPy 1.13.1、PyTorch 2.2.1，CPU 單執行緒。模組式分析沿用 \`.local_scripts\` 的相容匯入，由根入口先準備。使用未存在的 \`NEW\` 路徑。

\`\`\`sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 KMP_USE_SHM=0
python run.py rq2-small-offset-eu preflight --output-dir NEW
python run.py rq2-small-offset-eu search --output-dir NEW --workers 1
PYTHONPATH=.local_scripts:. python -m experiments.alpha.small_shifts.eu_supplement.analyze \
  --source NEW --output-dir NEW/analysis
PYTHONPATH=.local_scripts:. python -m experiments.alpha.small_shifts.eu_supplement.verify \
  --source NEW --analysis NEW/analysis --output NEW/analysis/independent_verification.json
\`\`\`

[protocol.json](protocol.json) 固定原 run 和分析來源。前置查核驗證逐案及模型雜湊、成員、偏移、資格與搜尋起點，並逐值重算原 12 組校正比較。EU 透過既有盲測快取介面呼叫正式 initializer，一個 seed-offset 共用一組擬合。查核完成後，\`preflight.json\` 固定來源、擬合及統計規約。求解直接讀取已保存的任務錨點。每個分支驗證第一筆評估與原搜尋的精確輸入、float32 輸入及模型回覆。現行 Host 唯一程式差異為本實驗未傳入的顯式起點參數，前置查核比對其餘語法樹與原 Git 版本。搜尋使用原 200+200 panel cap。在相同輸入及規約下遇到中斷時，可以 \`search --resume\` 接續。完整案例以雜湊校核。

分析由保存的原 U／Q 和 EU 紀錄建立三方配對，獨立核算 EU 的端點及實際查詢。F1 重現既有 Q−U 六項，F2 校正 12 項新對比，F3 對三種對比共同作 18 項敏感度分析。D1–D3 是固定名冊對照的獨立家族。未校正區間、勝負平手、描述性相對區間及逐案差值在 CSV。EU 權重、E 擬合及盲測集成 MSE 每個 seed-offset 只計一次。任何實驗內參數沿用正式規約。

## 產物

\`NEW/search/\` 保存獨立 manifest、逐案搜尋與原結果識別。分析目錄含 Table A–C、校正區間、逐案權重、描述性關聯、共享準備、各條件搜尋成本及兩張 PDF/PNG 圖。查詢以模型與輸入配對計數，傳輸量為保存的 float32 數值資料口徑。核對結果及摘要檔雜湊見 \`acceptance.json\`。
