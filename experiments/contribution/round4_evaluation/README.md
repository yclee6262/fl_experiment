# 論文 v5（190 頁）第四輪 RQ3 實驗與重現指南

以下命令均從 fl_experiment 根目錄執行。只想檢視程式，可直接讀下表或執行 `python run.py round4 --help`。只有 `c-run` 會重新搜尋與呼叫模型。其他命令皆使用既有紀錄。此套件不執行實際付款。

## 環境與無資料測試

原 C 批使用 macOS arm64 CPU、Python 3.11.5，單執行緒。請另建環境，使用本目錄的 [requirements.txt](requirements.txt)。根目錄第三輪環境的 NumPy 版本與 C 批不同。C 批執行會嚴格比對 NumPy 1.24.3 和 torch 2.2.1 的版本字串，含平台後綴的版本可能不符。跨平台浮點差異可能改變搜尋路徑。

~~~sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r experiments/contribution/round4_evaluation/requirements.txt
python run.py round4 --help
python -m pytest -q --noconftest tests/test_round4_evaluation.py
~~~

測試只檢查合成小例的數值零分、缺失及 reserve、路徑轉換、檔案指紋、防誤啟動、防覆寫與語法。通過不代表已重現研究結果。

## 論文定位與工作入口

| v5 定位 | stage | 程式及主要輸出 |
|---|---|---|
| §5.4、§6.4.1 共同端點及 §6.4.4 達成估計 | b01-04 | evaluate_frozen_panels.py，T1–T7、role-arms、achievement-joint-rows |
| §6.4.1、Table C.25 幾何分層 | b05 | b05_geometry.py，同域／縮域及共同支持 |
| §6.4.2、附錄 C 正分門檻 | b06 | b06_thresholds.py，historical-joint、historical-pools 及單起點外評診斷 |
| §6.4.4 備援與非對稱代價 | b07 | b07_fallback_risk.py，實際四案及 356 案模擬、asymmetric-risk |
| §6.4 外評多起點樣本及預算 | roster、design | c_prospective_roster.py、c_design_options_audit.py，prospective-selected、matched-plan-cases、verification.json |
| §6.4.1–6.4.4 外評跨起點比較 | c-run、c-analysis | r4_c_run.py、r4_c_analysis.py，execution-receipt.json、metrics、cross-start-pairs、execution-costs |
| §5.4–5.7 方法選擇、§6.4 結算敏感度 | d-pairs、d06 | r4_d_pairs.py、d06_s.py，pairs、risks 及門檻轉移診斷 |
| 補充分析圖 | plot-b01-04、plot-b05-07、plot-c | plot_frozen_panel_comparison.py、plot_b05_b07.py、r4_c_figures.py，分別產出 3、2、2 組圖 |

表中為證據對照。分析圖供核對研究結果，論文排版、歷史 E1–E6 及第三輪結果另見[既有重現指引](../../../REPRODUCIBILITY.md)。

## 取得輸入與目錄結構

Git 僅提供研究程式、測試及指紋。請向論文作者索取獲准使用的 v5 對應保存資料，按需要指定以下批次。沒有逐案輸入時可執行無資料測試，不能僅靠 Git 重建數據。切勿拿其他模型或新擬合權重填補。

- 預設 R3、R4 根目錄分別為 ../fl_thesis/revision/round-3 與 ../fl_thesis/revision/round-4。可在各命令加 `--round3 /path/to/round-3 --round4 /path/to/round-4`。提供資料目錄即可，不需論文 repo 的程式或 LaTeX。
- R3/results 需 A03-case-inventory.tsv、I2-external-evaluator-supplement（含逐模型預測、成員、盲測、權重及輸入 SHA）、I7-integration、R2-anchor-supplement、R3-B1 等原目錄。inventory_saved_inputs.py 可盤點。
- R4/results 需 B01-B04、B05、B06、B07、C-design、C-design-review、R4-C（含原始 primary、replay、attempts、凍結規約、起點、回條及 analysis）、R4-D/preparatory-analysis、D06-S。R4/plan 保留 R4-C-execution-protocol.md、R4-D06-S-analysis-protocol.md。
- 實驗 repo 的 outputs/ 下還原 round2_whole_task_roles/formal_v1（各 E 組壓縮 JSON、manifest 及 analysis）、round2_revision/stage4_v1（W2_team、W4_team）。設計稽核與搜尋另需 paired_benchmark/task8_formal_v1 下對應的 models.pt 和歷史軌跡。僅使用可核實來源的模型。
- [原始腳本 SHA](original-scripts.sha256) 對應論文工作區凍結的 15 份程式。此處調整路徑、來源紀錄與入口，保留原始資料及演算法。原實驗 repo 基準 0bc8d6cd，非本次搬移的 commit。絕對路徑依 fl_experiment、round-3、round-4 目錄定位，保留原檔雜湊核對。

## 1. 核對保存表格與重畫圖形

verify 使用 [88 份參照表 SHA](reference.sha256)，只檢查 R4/results 下列入清冊的檔案。只重畫圖時可單獨提供對應表格，例如 plot-c 只需要 R4-C/analysis/metrics.csv。每個輸出子目錄須尚不存在，重試時更換 run ID。

~~~sh
out=outputs/round4_evaluation/replay01
python run.py round4 verify
python run.py round4 plot-c --output-dir "$out/fig-c"
python run.py round4 plot-b01-04 --output-dir "$out/fig-b1"
python run.py round4 plot-b05-07 --output-dir "$out/fig-b2"
~~~

## 2. 保存端點離線分析

各 stage 預設讀凍結輸入，不會自動把上一步結果當新基準。下列命令分別執行，不需先啟動 c-run。若要串接，另備可寫的 R4 副本，將新輸出依目錄結構置於其 results 下，使用 --round4 指向副本。不要修改原始檔或忽略 SHA 不符。

~~~sh
out=outputs/round4_evaluation/replay02
python run.py round4 inventory --output-dir "$out/inventory"
python run.py round4 b01-04 --output-dir "$out/B01-B04"
python run.py round4 b05 --output-dir "$out/B05"
python run.py round4 b06 --output-dir "$out/B06"
python run.py round4 b07 --output-dir "$out/B07"
python run.py round4 roster --output-dir "$out/C-design"
python run.py round4 design --output-dir "$out/C-design-review"
python run.py round4 c-analysis --output-dir "$out/analysis"
python run.py round4 plot-c --analysis "$out/analysis" --output-dir "$out/figures"
python run.py round4 d-pairs --analysis "$out/analysis" --output-dir "$out/pairs"
python run.py round4 d06 --analysis "$out/analysis" --output-dir "$out/D06-S"
~~~

B 批 E1/E2 種子 30000–30029。360 案中 356 案有外部面板，A、M 分別有 1,653、1,654 個有效臂，雙池共同完整 355 案。缺失不補零。核對樣本鍵、分母及 verification.json，再比對相應表格。重抽樣種子 20261211，依各階段程式保留種子配對，跨起點配對不可當成獨立樣本。

## 3. 從保存模型重新搜尋（高成本，選用）

僅在需要獨立重跑 C 批且具備完整輸入時執行。此步不重新訓練。執行前確認 matched-plan-cases.csv 與 verification.json 屬同一套設計。程式依設計檔核對輸入指紋，固定外評面板及 External-E 權重。保留原始搜尋目標，四種外評共用端點。

~~~sh
out=outputs/round4_evaluation/search01
python run.py round4 c-run --confirm-search --output-dir "$out/raw"
python run.py round4 c-analysis --raw "$out/raw" --output-dir "$out/analysis"
~~~

C 批限 D=2、10。10 個種子配對兩維度與兩目標，共 40 個原交付，各加 4 個起點。新增 160 次雙分支交付、640 個 A 及 640 個 M 移除，另做 8 次抽樣完整重播。模型—點總上限 1,298,764。檢查 execution-receipt.json、replay-verification.json、analysis/static-verification.json。預期含原起點共 200 個交付、400 個起點配對。若重播不符，保留差異與失敗紀錄，不追加挑選起點。

配對一致率需併看全 reserve 比例、有效配置及真值正分保留。合成真值僅供離線對照。每池 500 單位、E₀=0.05 的上限試算不代表已付款或已驗證部署可靠性。
