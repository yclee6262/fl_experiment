# 聯邦式決策變數反推與貢獻度分潤系統：錨點引導搜尋與角色貢獻評估

[論文 v6 核心與全篇結果重現（Git 程式＋單一資料包）](experiments/contribution/round5_reproduction/README.md) · `python run.py round5 --help`

[論文 v5（190 頁）第四輪 RQ3 實驗及重現指南](experiments/contribution/round4_evaluation/README.md) ｜ `python run.py round4 --help`。C 批請使用專屬環境。

*A Federated Decision-Variable Inversion and Contribution-Based Profit-Sharing System: Anchor-Guided Search and Role Contribution Assessment*

本專案為上述論文的研究程式與實驗重現入口，包含分散式模型服務、提供者資格審查與招募、錨點引導決策搜尋、模型權重初始化、整任務角色貢獻評估及條件式分潤。

- **RQ1**　錨點引導決策搜尋的品質與資源效益。
- **RQ2**　模型權重初始化策略與適用條件。
- **RQ3**　整任務角色貢獻、配置可靠性及條件式結算。

論文 v6（202 頁）請使用 [thesis-v6 固定版本](https://github.com/yclee6262/fl_experiment/tree/thesis-v6) 與具名審查資料包，無須套用補丁。取得方式以附註標籤及第五輪回覆第 7 頁為準。資料包根目錄的 `figure-table-index-v6.tsv` 對應 88 項圖表，另見[附錄 D 的段落來源](experiments/contribution/round5_reproduction/README.md#appendix-d)。[研究重現指引](REPRODUCIBILITY.md)另列各研究批次，根目錄的[舊圖表索引](THESIS-FIGURE-TABLE-INDEX.tsv)僅對應 184 頁歷史稿。

## 目錄

| 資料夾 | 內容與操作說明 |
|---|---|
| [core](core/README.md) | 節點、模型、資格審查、反推、協作搜尋與原始結算 |
| [experiments](experiments/README.md) | 各實驗的執行入口 |
| [alpha 校正](experiments/alpha_calibration/README.md) | 固定／自適應步長及 guarded alpha 校正研究 |
| [contribution_analysis](contribution_analysis/README.md) | 角色與成本重播必需的歷史實作及凍結求解器 |
| [project_support](project_support/README.md) | 歷史匯入名稱的相容支援 |
| [tests](tests/README.md) | 保留方法的測試 |

## 開始使用

使用 Python 3.11，安裝 `requirements.txt` 中的依賴，從專案根目錄執行：

```sh
python run.py list
python run.py stages --help
python run.py initialization --help
python -m pytest -q
```

新實驗必須指定不存在的輸出資料夾。各類實驗的資料需求、完整命令與輸出格式見各資料夾 README。

模型、原始逐案紀錄與輸出不納入 Git。歷史重播需另外提供來源資料；只有程式 checkout 不含訓練好的模型。過去探索程式與工作紀錄集中於忽略的 `.local_archive/`，Git 歷史也保留整理前版本。請勿將本機封存區一起分享。
