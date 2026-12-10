# 第三輪審查補充統計

本目錄的 rebuild.py 由保存的共同有效端點分數重建模型角色符號分布與評分器成對一致率，另依保存秩及可行域分類重建錨點角色符號與有號平均。輸入及輸出見 [研究重現指引](../../../REPRODUCIBILITY.md)。

    python experiments/contribution/reviewer_refinement/rebuild.py --help

## 保存圖的重製

從實驗 repo 根使用新的輸出資料夾。原始配對案例和小型 CSV 的來源見 [圖表索引](../../../THESIS-FIGURE-TABLE-INDEX.tsv)。這些繪圖入口只讀保存端點或統計。

~~~sh
python experiments/contribution/reviewer_refinement/render_v3_decision_paths.py . outputs/new-decision-plots
python experiments/contribution/reviewer_refinement/render_v3_labelled_figures.py . outputs/new-labelled-plots
~~~

Figure 6.4 使用 [十法三元圖入口](../../alpha/analysis/README.md)。前三張 FTR 新表仍使用本頁的 rebuild.py。
