# 論文 v6｜保存結果重現

適用於 202 頁論文。使用完整 Git 歷史取得程式及固定版本，向作者取得具名審查用的單一資料附件與獨立傳遞的 SHA-256。只從可信任的版本及附件執行。請勿轉寄或公開散布研究材料。

## 固定來源及環境

請保留本頁作為操作指南，在新目錄執行下列命令。固定提交已包含全部四批變更，無須另套補丁。標籤內及資料 ZIP 的候選期 README 由附註標籤和第五輪修訂回覆第 7 頁取代。兩個模式共用 `thesis-v6-data.zip`。請勿混用先前兩包或淺層複製。

~~~sh
set -e
git clone https://github.com/yclee6262/fl_experiment.git
cd fl_experiment
git switch --detach thesis-v6
git tag -n30 -l thesis-v6
test "$(git rev-parse HEAD)" = 0e0db2c51130adf33a65c3917439047ff7eaaf26
~~~

歷史檔依 [pins.tsv](pins.tsv) 和資料包 meta/restore.tsv 取出。各研究批次的來源版本以各自的紀錄為準。資料包根目錄 `figure-table-index-v6.tsv` 對應 88 項圖表。

<a id="appendix-d"></a>
**附錄 D 索引補註**　p.167 表 D.1 比較兩個非零目標下的 LOO 與 Shapley。表後另列 T = 0 的隊內 Spearman 相關，請從固定版本的 [rank_summary.csv 第 32 列](https://github.com/yclee6262/fl_experiment/blob/0e0db2c51130adf33a65c3917439047ff7eaaf26/experiments/contribution/role_statistics/results/rank_summary.csv#L32)及[第 92 列](https://github.com/yclee6262/fl_experiment/blob/0e0db2c51130adf33a65c3917439047ff7eaaf26/experiments/contribution/role_statistics/results/rank_summary.csv#L92)查閱。選取 `role=J`、`judge=F`、`reference=pooled_whole_task_LOO`、`metric=spearman`，兩組各 10 隊。這兩列不在表 D.1 的 TV 統計內。

使用 macOS arm64、Python 3.11.5、符號連結、Git 與足夠空間（建議至少 10 GB）。Full 另需 Conda 與 Poppler（驗證時 pdftotext 24.09.0、pdftoppm 26.11.0）。按模式選擇 [核心依賴](requirements-core.txt) 或 [全篇依賴](requirements-v6.txt)。既有環境、轉移後的新環境與不同平台的像素結果須分開判斷。以下沿用同一終端。先設定 ARCHIVE 為資料 ZIP 絕對路徑，DIGEST 為獨立取得的 64 位小寫雜湊，MODE 為 quick 或 full。

~~~sh
set -eu
: "${MODE:?quick or full}" "${ARCHIVE:?absolute ZIP path}" "${DIGEST:?independent SHA-256}"
SRC="$PWD/experiments/contribution/round5_reproduction"
BASE=$(mktemp -d /tmp/thesis-v6.XXXXXXXX)
echo "$BASE"
case "$MODE" in quick) REQ=requirements-core.txt ;; full) REQ=requirements-v6.txt ;; *) exit 1 ;; esac
python3.11 -m venv "$BASE/env"
PY="$BASE/env/bin/python"
"$PY" -m pip install -r "$SRC/$REQ"
"$PY" -m pip check
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR="$BASE/mpl"
"$PY" -IB "$SRC/restore_data.py" "$MODE" "$ARCHIVE" "$BASE/work" --sha256 "$DIGEST"
~~~

## 核心配對研究

~~~sh
for job in summary replay baseline; do
  "$PY" -IB "$SRC/run.py" "$job" --data "$BASE/work/core/data" --output-dir "$BASE/$job"
done
cat "$BASE/replay/reproduction-results.tsv"
for result in baseline-summary baseline-by-dimension; do
  cmp "$BASE/work/core/expected/$result.tsv" "$BASE/baseline/$result.tsv"
done
~~~

summary 從保存結果整理 8 項。replay 以保存端點及預測核對 34 項，包含配對差和區間，絕對容差 1e-12。baseline 另列三個配置基準。對照兩份 TSV 及保存的逐項預期結果，失敗時保留日誌與差異，不調整輸入或容差。正式 U-Pred 與歷史 E-Pred 均依原方法名報告。

## 全篇保存結果重建（full）

以下 L1 兩個命令使用獨立的繪圖環境，沿用驗證時的 macOS arm64 套件及 FreeType。L2 回到原先的 `$PY`。其他平台可能因字型、渲染器或浮點運算出現差異。逐位元及像素結果只適用已驗證環境，跨平台須另比對數值容差、資料系列與標記，保留錯誤及差異紀錄，不可直接宣告通過。

~~~sh
conda create -p "$BASE/render" --no-default-packages -y \
  --override-channels -c https://repo.anaconda.com/pkgs/main \
  python=3.11.5 numpy=1.24.3 matplotlib-base=3.7.2=py311h7aedaa7_0 \
  freetype=2.12.1 pillow=10.4.0 pip
RP="$BASE/render/bin/python"
"$RP" -m pip install -r "$SRC/requirements-v6.txt"
"$RP" -m pip check
KIT="$BASE/work/kit"
cd "$BASE/work/restored/fl_experiment"
cat "$BASE/work/omissions.txt"
(cd .. && shasum -a 256 -c "$KIT/corrigenda/inputs.sha256")
"$RP" -IB "$KIT/tables.py" all "$BASE/L1"
"$RP" -IB "$KIT/verify.py" "$BASE/L1" L1
~~~

預期還原 56,398 條，omissions.txt 僅列舊 prepare.py、stage_check.py 與原核心 ZIP。缺少必要輸入立即停止。L1 的 tables.py 自動呼叫 plots.py。逐項讀 review-items.tsv、review-cells.tsv、validation.tsv 及圖形日誌。驗收目標為 70 表、3,689 格、5,426 格內分項、七圖及另外 11 項來源定位。圖 6.1、6.7 沿用已核可的等價呈現，其他五圖比對像素。概念圖 3.1 只核對來源，重編另需合法字型和 XeLaTeX。

完整驗收接著執行保存中間資料重算也在上述還原根目錄執行。不得從原始搜尋、推論或訓練入口替代。工作目錄不可置於原研究庫內。逐一檢查 offline_v6.py 列出的每個返回碼，非零須停止查明。自動化作業的每份日誌與失敗狀態都必須保留。

~~~sh
OUT="$BASE/L2"
mkdir "$OUT"
"$PY" -IB "$KIT/offline_v6.py" "$OUT"
"$PY" -IB "$KIT/extra_jobs.py" "$OUT"
"$PY" -IB "$KIT/roles.py" "$OUT"
"$PY" -IB "$KIT/extended.py" "$OUT" C
"$PY" -IB "$KIT/extended.py" "$OUT" I2
"$PY" -IB "$KIT/diagnostic_replay.py" "$OUT"
"$PY" -IB "$KIT/check_outputs.py" "$OUT"
"$PY" -IB "$KIT/verify.py" "$OUT" L2
~~~

逐一核對 261 份記錄。核對時須區分逐位元一致、端點雜湊映射、列順序及固定權重與中繼資料差異。以 verify.py 結果判讀，勿忽略中間差異。缺件的 unverified.tsv 只核對原識別，不能視為已取得檔案。

## 研究規約與版本邊界

- RQ1 與附錄 A/B 使用 experiments/baselines 下 paired_benchmark、nonzero_subspace 及 round2_followups。主種子 30000–30029，零與正目標主要對比重抽種子 20261123、20261130。B.6 與 D.2 另用 0–4。P6 僅保留規約節錄。
- RQ2 與附錄 B/E 使用 experiments/alpha 的 analysis、weight_roles、nonzero_targets、small_shifts。三組種子 20000–20029、21000–21029、22000–22029。附錄 E 用 100–129，P2 原版無法唯一確證。
- RQ3 與附錄 C/D 使用 whole_task_roles、round3_delivery、round4_evaluation 及歷史診斷。E3 使用 2026101610–2026101619 的兩類團隊，各目標 15 起點。表 D.3 部分衍生亂數未確證。表 C.18、C.20 部分上游僅能追溯保存識別。
- 核心 R4-C 種子 30000、30002、30003、30004、30007、30009、30013、30014、30016、30026。D=2、10，目標 0、+0.5，不相容比例 0、0.3。40 案、200 次交付、400 個案內配對。以凍結名冊及權重為準。起點的 PCG64 種子來自 R4-C-start-v1|D|rho|seed 的 UTF-8 SHA-256 前 128 位，rho 一位小數。配對重抽按不相容比例分層，以種子為單位共用 10,000 次抽樣，種子 20261211。
- 分配要求有號分數嚴格大於 1e-10，無正分全額 reserve，缺臂中止。TV 含 reserve，雙池聯合一致率使用各池 20% 容忍度，達成尺度 0.05。指標用於保存結果核對，不能單獨證明付款可靠性。
- 以附件所列各項種子、設定與來源鍵為準，不用新生成樣本替換。未提供模型、完整原始陣列、部分受限快照及原環境，不涵蓋 Level 3 完整重訓、搜尋、推論、論文編譯或跨平台保證。

## 驗收邊界與歷史程式

離線重建使用單一資料包。勿直接執行歷史搜尋腳本。使用全新工作目錄，避免含有舊資料的路徑或名稱含 Documents/GitHub 的目錄。下載後先比對獨立提供的整包摘要。內部 manifest.sha256 可逐項核對資料。操作順序與圖表對照見本頁及資料包 figure-table-index-v6.tsv，歷史欄不作操作指令。

歷史程式以原始雜湊命名的純文字保留。由 full 還原成原檔名，供追溯，無須手動執行。唯讀副本不取代既有可攜版本。下列路徑相對還原樹的 fl_thesis/revision。

|歷史位置|用途|歷史版本|
|---|---|---|
|round-3/scripts/i2h_archived_reassessment.py|歷史局部角色與末輪重評，仰賴指定舊紀錄|[6f32de6e9d1b](historical/6f32de6e9d1bfd92e9558a64d806a58fc8e43b89013cced5742fc5f3af12aacc.txt)|
|round-3/scripts/i2h_common_cases.py|跨方法配對與估計對象，需 M57822|[d109a20d2a6e](historical/d109a20d2a6ebed0ab4e2959505dfa3dde4dd31eb885a7cebdc3cc07c5c43359.txt)|
|round-3/scripts/i2h_figures.py|歷史方法比較圖，不取代論文製圖入口|[bdd668aa332f](historical/bdd668aa332f4af6e859df0e2da2102a0cf56e75bec023b75f1268c2333f22a6.txt)|
|round-3/scripts/i2h_frozen_projection.py|累積路徑與投影，部分路線需模型及 forward|[44bea982e34b](historical/44bea982e34bb661fad209891263aab7bb41362d374cbd004580d1791f07164e.txt)|
|round-3/scripts/i2h_matched_stability.py|同案跨起點，需 M57822|[ec15a3565e0e](historical/ec15a3565e0e5c66b8c472a48303fc1963160a18d7f4acff1bdc72b8297b4ef7.txt)|
|round-3/scripts/r2_anchor_external_figures.py|外部錨點比較圖|[73308423ae76](historical/73308423ae766103d3edfa9d0e39ab6d6080c27e2951f7d191bb59e8e0130236.txt)|
|round-3/scripts/r2_anchor_frozen_scores.py|錨點端點評分，依賴未附模型與 forward|[196835a4582f](historical/196835a4582f9bfe3ccc700dc34df86950b07ad3f3c1134ded87477d99bef8fb.txt)|
|round-3/scripts/r3_settlement_mixed.py|角色混合歷史研究，依賴 M57833|[e9bc4534843a](historical/e9bc4534843af7a499e75e9ad78b2f06983c332d07c206e777d957f1589fc05f.txt)|
|round-3/scripts/r3_settlement_screens.py|C.17 規約篩選及成本|[f52eb8103073](historical/f52eb81030730f84a1e09543865e3b4798699c77f0467c65ebf24aabbeef7b92.txt)|
|round-3/scripts/r3_settlement_stability.py|E3 配置與起點，歷史版本|[64e988284ca3](historical/64e988284ca3d4573aa9e56f753cb523a200916f66976bb9f3ad45fc2d581c9e.txt)|
|round-4/scripts/r4_c_run.py|原 R4-C 搜尋與回放版本。agent_node.py 只屬條件指紋，完整搜尋需要另備模型與設計驗證檔|[b58e598b2acf](historical/b58e598b2acf87a5975263c23e48e8dfcc0804e7ebbc6e89623738d88dc083eb.txt)|

R4-C 原檔按設計驗證紀錄中的原鍵核對，可攜版本用 archived_paths.py 解析保存鍵。原檔使用 paired_benchmark.run.Node，core/agent_node.py 只在存在時記錄指紋。資料包不含該批 20 個模型檔與 C-design-review/verification.json，因此不支援重做搜尋。端點分析使用已保存結果，不要求上述檔案。完整實驗另需歷史程式版本、模型和輸入授權，不能以通過離線驗證推定。
