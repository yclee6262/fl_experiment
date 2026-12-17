# 碩士論文研究重現指引

[論文 v6 核心與全篇結果重現（Git 程式＋單一資料包）](experiments/contribution/round5_reproduction/README.md) · `python run.py round5 --help`

[論文 v5（190 頁）第四輪 RQ3 實驗及重現指南](experiments/contribution/round4_evaluation/README.md) ｜ `python run.py round4 --help`。C 批請使用專屬環境。

程式入口是 [fl_experiment](https://github.com/yclee6262/fl_experiment)。論文 LaTeX、研究證據索引及作者驗收由作者另外管理。GitHub 的程式版本不含完整逐案資料與模型。

## 取得論文 v6 程式與資料

請先閱讀[更新後的操作指南](experiments/contribution/round5_reproduction/README.md)，再於新的目錄完整取得固定版本。下列命令只用於全新副本。

~~~sh
git clone https://github.com/yclee6262/fl_experiment.git
cd fl_experiment
git switch --detach thesis-v6
git tag -n30 -l thesis-v6
test "$(git rev-parse HEAD)" = 0e0db2c51130adf33a65c3917439047ff7eaaf26
~~~

版本已含四批變更。固定版與資料包內的候選期說明由標籤附註及第五輪修訂回覆第 7 頁取代。請勿套用補丁。具名審查者可向作者申請資料包，依回覆所列雜湊核對後使用。202 頁 v6 以資料包內 `figure-table-index-v6.tsv` 為準。Quick 核對核心統計，Full 另重建實證表圖與指定離線結果。這些驗證未涵蓋重新訓練或搜尋。

## 歷史研究環境及上游入口

以下為歷史批次紀錄。184 頁稿的[舊索引](THESIS-FIGURE-TABLE-INDEX.tsv)及下列一般環境不能取代 v6 專屬依賴。請依各批次保存的 manifest、來源快照或 commit 核對歷史版本。

依賴見 [requirements.txt](requirements.txt)。本次在 macOS arm64、Python 3.11.9 的獨立 venv 從零安裝，`pip check` 通過。完整解析版本見 [實驗供件驗證環境](project_support/thesis-delivery-environment.txt)。前次隔離驗證沿用 Python 3.11.5、NumPy 1.24.3、SciPy 1.13.1、pandas 2.0.3、Matplotlib 3.7.2 及 PyTorch 2.2.1；本次一般依賴使用 NumPy 1.26.4。保存結果重建的核心 CSV 程式只用 Python 標準函式庫，圖形另外用 Matplotlib，無需 GPU。歷史重播依各批 manifest 的環境與容差。完整訓練或搜尋的執行時間由各批原紀錄說明。

## 各批入口、依賴及計算規模

以下 CLI 從 repo 根執行。完整命令中的新輸出位置與輸入範例參考各 README。相關歷史版本使用各實驗輸出根下的 manifest、獨立驗收與來源快照。實驗費用以原批次保存的 panel 或模型呼叫帳本為準。

| 論文範圍 | 存在的入口與輸入 | 批次、計算及輸出 |
| --- | --- | --- |
| §6.2 RQ1 | `python run.py paired-benchmark --help`、`python run.py round2-decision --help`，見 [基準](experiments/baselines/paired_benchmark/README.md)、[兩目標及診斷](experiments/baselines/round2_followups/README.md)、[共享求解器規約](experiments/shared/SOLVER_POLICY.md)。輸入為種子 30000–30029、合成任務規約及對應保存模型。 | 各目標 180 案，D=2/5/10 與兩名冊條件。Task 8 可從生成資料、訓練走至兩分支搜尋。第二目標與敏感度可用保存模型，由執行入口控制批次。輸出 case／models／trace 及配對統計。 |
| §6.3 RQ2 | `python run.py initialization --help`、`python run.py nonzero-initialization --help`、`python run.py alpha-roles --help`，見 [十法](experiments/alpha/README.md) 與 [偏移補充](experiments/alpha/small_shifts/eu_supplement/README.md)。 | 十法固定聯盟、模型與錨點，各目標及析因各用自己的面板預算、種子和家族。初始化歷史重播可用 `--seeds` 給單 seed。小偏移 EU 用保存 U/Q，正式合格主要樣本 502，固定名冊診斷 540。重播會推論及搜尋。保存結果分析輸出配對區間、權重及成本。 |
| §§6.4.1–6.4.3 E1–E6 | `python run.py round2-whole-task-formal --help`，見 [正式規約](experiments/contribution/whole_task_roles/formal/README.md)。E3 另需 Task 11 的隊伍與準備紀錄。 | E1/E2 各 180、E3 為 20 隊 600 交付、E4/E5 各 12 案。可選實驗包，正式規約不是任意單案入口。E1–E5 涉及反事實搜尋及模型回覆，不訓練。E6 讀保存端點和投影紀錄，從正式分析入口產出。 |
| §§6.4.2–6.4.4 W1–W4 | `python -m experiments.contribution.whole_task_roles.offline.run --help`，見 [離線入口](experiments/contribution/whole_task_roles/offline/README.md)。輸入 E1–E6、W 批次、原第二輪配對資料與 N5 摘錄。 | 離線整批，不讀模型推論、無搜尋。輸出配置區間、資源用量、篩選格點與圖。 |
| 第三輪 R1、R2、I7 | [共同端點、域／秩及結算](experiments/contribution/round3_delivery/README.md)，[I3 錨點品質](experiments/contribution/anchor_quality_integration/README.md)、[末輪 S05](experiments/contribution/displacement_reassessment/README.md)。 | 需要 A03 清冊、E1–E5 存檔、B1/B2/I2 評分、Task 11 及 W3/W4 等指定資料。前向腳本、末輪搜尋與離線腳本分開。無重訓。 |
| Appendix D–E | [歷史角色](experiments/contribution/README.md)、[校正](experiments/alpha_calibration/README.md)。 | D.1–D.5 各使用原保存軌跡、歷史 LOO/Shapley／成本與固定費影子帳本，各批單案選項依原入口。E 的歷史校正是探索性；依其原資料、規約和種子，完整執行會含模型擬合及搜尋。 |

## Level 1 — 從保存結果重建

從本地供件取得 `level1-f01-f02-fig64-controlled.zip`，先核對交付清冊的 SHA-256，再於乾淨 checkout 根解壓。資料包含下列三份 CSV，以及 Figure 6.4 使用的 `materials/derived_records.jsonl`。執行前請確認輸出資料夾未存在。

    unzip level1-f01-f02-fig64-controlled.zip

    python experiments/contribution/reviewer_refinement/rebuild.py \
      --model-arms materials/f01-f02/joined-arms.csv \
      --anchor-scores materials/f01-f02/anchor-scores.csv \
      --rank-audit materials/f01-f02/B05-arms.csv \
      --output-dir outputs/reviewer_refinement/reconstruction \
      --plot

輸出至 `outputs/reviewer_refinement/reconstruction/`：

| 結果 | 對應論文 |
| --- | --- |
| `F01-model-distributions.csv` | Table C.23 評分器符號分布 |
| `F01-pairwise-agreement.csv` | Table C.24 共同臂的兩兩一致 |
| `F02-anchor-summaries.csv`、`F02-domain-rank-crosstab.csv` | Table C.25 錨點域分層及秩交叉核對 |
| `manifest.json`、`F01-model-distributions.png`（選用） | 輸入、計數與符號分布圖 |

本輪已執行，讀取 4,068 個模型臂及 4,062 個有效錨點臂，另識別 6 個無效錨點臂，模型呼叫數為零。若繪圖環境無權寫入快取，將 MPLCONFIGDIR 指向可寫暫存目錄。若只需 CSV，可省略 --plot。輸出目錄須不存在。

| 論文位置 | 指引、所需輸入 | 產物 |
|---|---|---|
| §6.2／Tables 6.1–6.5、Appendix B | [配對基準](experiments/baselines/paired_benchmark/README.md) 與 [第二輪補充](experiments/baselines/round2_followups/README.md)。部分摘要已提交於對應 results 目錄。 | 兩目標配對比較、成本、資格與幾何摘要 CSV。 |
| §6.3／Appendix B 初始化與小偏移 | [實驗入口](experiments/README.md)，參見 rq2-small-offset-eu 及各初始化程式。受控輸入包含保存 U/Q/EU 端點及資格資料。 | 原本保存的配對與多重比較統計。 |
| §6.4／Appendix C 角色評估 | [E1–E6 的程式](experiments/contribution/whole_task_roles/formal/README.md)、[W1–W4 離線分析](experiments/contribution/whole_task_roles/offline/README.md)，須取得原始 manifest 及有效逐案、逐臂、逐隊資料。 | 配置、成本、經濟容忍度與規約摘要。Figure 6.5–6.7 依各自 W2/W4 圖源及保存輸入。 |
| Appendix C.6 第三輪 | 本節命令重建 F01/F02；I7 見 [保存試算入口](experiments/contribution/round3_delivery/README.md)。 | 符號分布、成對一致、秩／幾何診斷與保存的結算試算。 |
| Appendix D 歷史局部估值 | [角色研究目錄](experiments/contribution/README.md)及各批來源快照；末輪見 [S05 入口](experiments/contribution/displacement_reassessment/README.md)。 | 歷史對照、末輪與整任務成本，依各自範圍判讀。 |

## Level 2 — 保存搜尋重播及模型重評

從作者取得原批次 manifest、data.npz、models.pt 或指定 checkpoint、有效性紀錄及搜尋 trace，依 manifest 還原到 outputs 下的原批次相對目錄。以 E1 的 Task 8 案例為例，輸入位於 outputs/paired_benchmark/task8_formal_v1/seed30000_d2_rho0/，該目錄需有 case.json、data.npz、models.pt 及 best_of_400_trace.json.gz。對應保存反事實為 outputs/round2_whole_task_roles/formal_v1/E1/seed30000_d2_rho0.json.gz。先核模型、trace 與 manifest SHA。如果沒有完整輸入，仍可使用保存結果完成 Level 1。

本輪驗證 CLI 及上述代表性案例輸入。

    python run.py round2-whole-task-formal --help
    python -m experiments.contribution.whole_task_roles.formal.verify --help

以下命令執行 E1 正式實驗批次，而非僅執行上述代表性案例。執行前須取得整批所需資料。

    python run.py round2-whole-task-formal E1 --output-root outputs/round2_whole_task_roles/replay-new
    python -m experiments.contribution.whole_task_roles.formal.verify outputs/round2_whole_task_roles/replay-new/E1

E1 批次及其驗證會進行研究運算，本輪僅作指令核對。

## Level 3 — 完整實驗流程

按 [配對基準 protocol](experiments/baselines/paired_benchmark/README.md) 的種子、模型與資料規格生成資料、訓練模型，進行資格審查、招募及搜尋。保存有效與失敗紀錄後再依各批 E1–E6、W1–W4 規約做角色評估及分析。T=+0.5、偏移、初始化與歷史評估各依相應 protocol。完整運算成本以原批次所記錄的模型呼叫、panel、訓練與資源資料為準。

    python run.py paired-benchmark --output-dir outputs/paired_benchmark/full-run-new
    python -m experiments.baselines.paired_benchmark.analyze \
      --source outputs/paired_benchmark/full-run-new \
      --output-dir outputs/paired_benchmark/full-run-new/analysis

以上是流程說明，本輪未重跑。

## 資料取得及排錯

- 目前 Git 追蹤部分結果 CSV、規約及繪圖原料。完整 raw outputs、模型及第三輪逐臂表須向作者索取。已查看目前提交的規則和 checkpoint 檔案清單，未見納入 LFS 的模型。尚無已確認的 Release 資料資產。
- 使用作者授權的受控副本，先核版本、雜湊及相對路徑。若輸入缺漏，記錄受影響的重現層級及實驗批次。
- 所有重建使用獨立輸出目錄。若命令拒絕覆寫，選取一個新目錄。
- 完整資料與 checkpoint 的取用及收件者下載測試，須等作者授權與安排。


### Figure 6.4 權重三元圖

§6.3.1 p.72（PDF 94）使用 `figures/initializer_simplex.pdf`。原繪圖來源為論文 repository 的 `8d87492e88ad2ed8fd0854984d5e8cfa4802d3d3`，以相同內容保留為 [plot_initializer_simplex.py](experiments/alpha/analysis/plot_initializer_simplex.py)。[執行方式](experiments/alpha/analysis/README.md) 使用 Task 5 的 `analysis_verified/derived_records.jsonl`，SHA-256 `ad88bbe4733ba527a4bb18759ad4fb7b6e3408b4e2ed1dea102a7fa03cfcf098`。90 個乾淨案例乘十法。在前次受控環境中以 Matplotlib 3.7.2 重建並與論文原圖作 150 dpi 像素比對，結果相同。PDF 檔案雜湊可因生成時間等 metadata 不同。重製只讀已保存資料，無模型呼叫。

Level 2/3 的本輪驗證只涵蓋列明的入口、參數及代表輸入。新的資料或不同套件版本可能改變搜尋路徑。模型權重、含序列化物件的 checkpoint 及完整 trace 只從作者確認來源取得，先驗證雜湊。


## 驗證狀態

| 項目 | 狀態 |
| --- | --- |
| 全新 Python 3.11 環境、requirements.txt、基本 CLI | 已安裝、pip check 及 CLI 通過。實際環境見上方清冊。 |
| 四份 CSV 與 manifest | 從 Level 1 資料包實際重建，與核准保存證據逐檔相同。 |
| F01 統計圖 | 已實際重建；新 wheel 與前次環境的 PNG 像素略有差異，輸入與四份統計表一致。 |
| Figure 6.4 | 已用原繪圖程式及保存資料重製並完成 150 dpi 影像比對。 |
| Level 2、Level 3 | COMMAND / INPUT CHECKED。核指令及代表性輸入。 |
| 其他歷史圖表 | 依圖表索引追溯凍結來源，未全面重製。 |
| 外部收件者下載及資料權限 | PENDING EXTERNAL DELIVERY。 |
| 原始實驗、模型查詢及訓練 | 本輪無執行。 |
