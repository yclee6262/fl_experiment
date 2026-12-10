# I3｜錨點品質及整任務貢獻

I3 分開保存靜態錨點品質、錨點幾何，以及固定原勝出求解器的完整任務錨點移除效果。本補充入口只使用正式 E1/E2/E3 保存資料。External-U 小稽核固定兩個目標使用同一批選定 seed，在每個維度×名冊條件預先取兩個最小合格 seed，共 24 案。新增前向評分只用既有模型及錨點，批次執行仍以模型×點計成本。

~~~sh
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
base=outputs/anchor_quality_integration
revision=materials/round-3
python -m experiments.contribution.anchor_quality_integration.collect --revision "$revision" --output-dir "$base/NEW-preflight"
python -m experiments.contribution.anchor_quality_integration.external --preflight "$base/NEW-preflight" --output-dir "$base/NEW-external"
python -m experiments.contribution.anchor_quality_integration.analyze --preflight "$base/NEW-preflight" --external "$base/NEW-external" --output-dir "$base/NEW-analysis"
python -m experiments.contribution.anchor_quality_integration.costs --preflight "$base/NEW-preflight" --analysis "$base/NEW-analysis" --output-dir "$base/NEW-costs"
python -m experiments.contribution.anchor_quality_integration.figures --analysis "$base/NEW-analysis" --output-dir "$base/NEW-figures"
~~~

執行第一步即生成來源雜湊、計畫及重用計數。第二步只讀該計畫中的 24 案，不補轉到全量 356 案。若需讀取已有結果，直接使用現場 20261208 同名分類；只有第二步會執行模型前向。一般報告優先使用第三步已保存的結果。各入口要求新目錄。本階段不更動任何搜尋入口及付款實作。

- **preflight** 保存 960 案、4,068 組提供者×任務、完整方向掃描預測重用、外部全量的覆蓋及已凍結的子樣本。距離殘差採固定交付分支，係數用線性張成，方向用仿射張成。
- **external-audit** 保存逐點新增查詢帳本、重用來源、外部品質及設定。表中模型×點與程式提供的 GPU/CPU 批次次數分列。
- **analysis** 保存 Pearson、Spearman、任務內排序、經驗分布與交叉分組、R2 同域／縮域分層、描述性內樣本擬合、例案與可用樣本。上／下品質以隊內中位數及數值並列處理。排名比較時，高品質為低損失。缺少反事實的分數不補零。
- **costs** 分開列出假設無快取的數值傳輸和模型呼叫、與原案整任務錨點重解成本。這些是計算及服務需求，沒有換算實際網路延遲或金額。

External-U 固定所有未入選但合格的模型，與既有招募聯盟無交集，可在服務可取得時作研究候選。聯盟完整面板含本人，排除本人版本會換評分者。盲測 MSE 衡量模型預測品質。合成真值與 pooled 限研究；幾何資訊描述可行域和搜尋程序，不能直接用來取代任務品質或貢獻。
