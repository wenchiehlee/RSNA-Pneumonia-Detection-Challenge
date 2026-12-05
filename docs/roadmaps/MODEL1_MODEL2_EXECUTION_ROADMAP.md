# RSNA Model 1 + Model 2 重現與 Benchmark 執行 Roadmap

> 文件狀態：**Proposed / Ready for Agent execution**（2026-12-05）；本文件為工作清單，**不是已完成的測試結果**。
> 目標：先建立 2018 Kaggle RSNA 冠軍可驗證的 Golden Baseline，再於**相同資料與評分條件**下測試改進。完整 Training 一次約 24 小時，先重用封存 Checkpoints。
> **現有證據**：[Dataset / Evaluation 稽核](../audits/RSNA_DATASET_EVALUATION_AUDIT.md)。TODO 不代表已完成。

## 0. 名詞與系統邊界

- **Model 1（Classification）**：判斷是否有目標 Lung Opacity；冠軍完整版是 **10 個 classifier 的 Ensemble**（Fold 0–4 binary、5–9 multiclass；InceptionResNetV2 / Xception / DenseNet169 等），不是單一網路。我們的封存版本主要有 InceptionResNetV2 classifier。
- **Model 2（Detection）**：輸出疑似病灶的 Bounding Boxes 與 confidence；現有 FPN v2、ResNet-101 是兩種 **Model 2 架構**，不是模型一和模型二的區別。
- **End-to-End（不是 Model 3）**：Model 1 分數與 Model 2 boxes 經融合／篩選／NMS 產生提交；必須分別衡量 M1、M2、整套系統。
- **Stage 1 / Stage 2 是資料版本**，不是 Model 1 / Model 2。冠軍原始方法使用 Stage 1 訓練集合，封存自訂 Detector scripts 指向 Stage 2 的 Positive-only Validation。
- **現況**：Stage 1 25,684 IDs；Stage 2 26,684 IDs；FPN 本地 `Kaggle≈ 0.4083` 為 best positive-only fold / pooled PR-area AP；R101 `0.2452` 是 pooled F1 且僅 rank 0 的 151 筆；冠軍 `0.25475` 是 Stage 2 Private LB。**不可直接比較**。歷史 run-to-source/data linkage 仍是 Inferred。

## 1. Top 3：立即執行的優先任務

> **2026-12-05 決議：先統一 Evaluation。** 逐項嚴重度排序、實作工作與驗收標準見 [Evaluation Agent Action Items](../evaluation/EVALUATION_AGENT_ACTION_ITEMS.md)。EVAL-01～05 為 RSNA-P0-01 的可驗收子項；既有 Checkpoints 不重訓。Positive-only Validation 不再作為 P0 哲學爭論。

| ID | 工作 | 狀態 | 依賴 | 必須交付 |
| --- | --- | --- | --- | --- |
| **RSNA-P0-01** | **修正 Evaluation Pipeline + 建立無洩漏 Benchmark** | IN_PROGRESS（Scorer 雛形；Golden Parity 待驗） | 現有 scripts / labels / logs 可讀 | 官方等價 Scorer + 驗證資料 Manifest + Regression Tests |
| **RSNA-P0-02** | **重現冠軍 Model 1 並比較我們的 Model 1** | TODO | P0-01 達標；有權取得原版 weights | 參考推論、相同資料 AUC / F1 / Sensitivity / Specificity、完整溯源 |
| **RSNA-P0-03** | **固定 Model 1，比較不同的 Model 2** | TODO | P0-01 達標；P0-02 鎖定 M1 | FPN v2 / R101 / 可取得冠軍 Detector 的同條件 Detection Scores |

### RSNA-P0-01 — 官方等價 Evaluator 與安全的測試集

**Agent 工作：**
1. 依官方定義實作 **per-image、per-IoU** 分數（`TP/(TP+FP+FN)`；IoU 0.40–0.75、間隔 0.05），正確處理 empty GT、FP、no predictions、IoU 邊界、重複 boxes；不可把 pooled AP 或 pooled F1 冒充官方指標。
2. 修正 DDP Validation：每張影像只被評分一次；8-rank sampler padding 去重；所有 rank 資料被完整聚合，不能只算 rank 0；納入 Positive、Negative、No Bounding Box 影像。
3. 建立 **Benchmark Manifest**：patient IDs / image IDs、label counts、positive/negative/empty-GT counts、Fold、Seed、CSV/DICOM/hash、scorer Commit、post-processing config。
4. **先做資料洩漏檢查，再決定共同測試集**：不同舊 checkpoint 可能各自在其他模型的 Validation IDs 上受過訓練。對每個 checkpoint 比較 `Train IDs ∩ Eval IDs`；沒有所有模型共同未見的獨立影像，就採合法 OOF 預測、另有證據的獨立測試集，或明確標 `Diagnostic Only / Not Comparable`，不得直接混合各 Fold 當公平 Benchmark。
5. 建立 deterministic mini-tests（TP、FN、FP、empty GT、duplicate、IoU boundary）與可重算的逐影像分數；與官方規則／可信獨立實作對照。

**驗收 Gate**：公式與邊界案例一致；Positive/Negative 齊全；無重複、無漏評、無 train/test overlap；相同輸入重算分數一致。若無安全 Holdout，回報 `BLOCKED`，不得假裝公平比較。

**執行限制**：允許測試、輕量重算／小批推論；**禁止完整 Training**。

### RSNA-P0-02 — 冠軍 Model 1 與我們 Model 1 比較

**Agent 工作：**
1. 固定冠軍 Git Commit `2db498fe99615d935aa676f04847d0c562fd8e46`；查核 `TrainClassifierEnsemble.py`、`TrainOneClassifier.py`、`2_AssignCVFolds.py`、`predict.sh`，列出 10 個 classifier 的架構、輸入解析度、Binary / Multiclass、NIH15、TTA、融合方式。
2. 釐清原始 `stratified_folds_df.csv` 和 `stage_1_stratified_folds_df.csv` 的來源差異；確認各 Fold 的實際 Patient ID，而非僅依 Seed 假定一致。
3. 經授權取得作者已公開的 **Final Model 1 Checkpoints**（[上游說明](https://github.com/i-pan/kaggle-rsna18) / [Kaggle 權重](https://www.kaggle.com/datasets/vaillant/rsna18-pna-checkpoints)），記錄 SHA256、layer load report、軟體版本與相容性；缺少則回報 `BLOCKED: reference weights unavailable`。
4. **不改權重**，先完成 reference inference parity：相同 preprocessing、TTA、output classes 與 ensemble；保留逐張 Predictions、容許誤差與差異報告。
5. 在共同合法 Eval IDs 上和封存 InceptionResNetV2 比較 AUC、F1、Sensitivity、Specificity、Precision 與 Calibration。若無共同未見資料，僅可報各自 OOF / Diagnostic，**不能直接排名**。
6. 冠軍完整版 10-classifier Ensemble 和 Simple（單 classifier）是不同 baseline，不可混用。

**驗收 Gate**：Reference 10-classifier architecture/weights（或明確 Blocker）、逐張可重算 Predictions、資料與權重 hash、相同 eval protocol 的分類比較表。**此任務不重訓**。

### RSNA-P0-03 — 固定 Model 1 比較 Model 2

**Agent 工作：**
1. 固定 P0-02 選定的 **同一 Model 1、predictions、threshold 及融合規則**；切換 Detector 時不得同時改動分類器。
2. 在 P0-01 核可且各 Checkpoint 未見過的評估資料上，依相同 Resize、Boxes 坐標、NMS、Confidence 與官方等價 scorer，比較 FPN v2、ResNet-101 和確實可載入的冠軍 Detector。
3. 分別輸出 **Model 2 standalone** 定位誤差（TP/FP/FN、IoU、Negative FP）及 **End-to-End** Detection Score；分類器壓掉真病灶的情況要單獨計數。
4. 若 checkpoints 的 Train IDs 或 shared Holdout 不明，先補溯源或只作 OOF Diagnostic，不能用 `0.4083` 或 `0.2452` 宣稱超越冠軍。

**驗收 Gate**：模型一和融合政策保持固定；只變動 Model 2；具相同可比較資料、完整 predictions 與 per-image Error Analysis。

## 2. 後續工作：三件完成後接續執行

| ID | 任務 | 前置 Gate | 交付成果 | 狀態 |
| --- | --- | --- | --- | --- |
| **RSNA-P0-04** | **2×2 Factorial Ablation**：舊 M1+舊 M2、新 M1+舊 M2、舊 M1+新 M2、新 M1+新 M2。先固定融合規則，再另做 threshold sweep | P0-01～03 | 四組同條件最終 Detection Score、交互作用及 FP/FN 差異 | TODO |
| **RSNA-P1-05** | **冠軍 End-to-End Golden Baseline**：原始 M1 + 多模型 M2 + TTA/融合/後處理 | P0 + 冠軍參考權重 | Reference Predictions、完整 Run Manifest、本地可重算分數 | TODO |
| **RSNA-P1-06** | **Kaggle Submission Provenance**：既有 CSV ↔ Checkpoint ↔ Inference Log ↔ My Submissions（Stage 2 Private/Public） | Kaggle 授權 | Submission ID、CSV hash、官方 Score receipt；無則 UNKNOWN | TODO |
| **RSNA-P1-07** | **忠實重現 Training**：Stage 1 / NIH15 / Fold / 初始化 / 原版超參數；先 M1 再 M2 | Reference inference parity + 使用者核准成本 | 原版訓練結果與重現證據；估計隨機波動 | TODO |
| **RSNA-P2-08** | **超越冠軍**：改進 M1、M2、fusion、calibration、pretraining，控制單一變數 | Golden Baseline 已確認 | 獨立、同條件 Score 提升與成本／穩定性報告 | TODO |

## 3. 研究決策與防止錯誤比較

1. **較好 Model 1 不保證更好最終 Score；較好 Model 2 也不保證。** 必須固定另一模型和融合規則，才知道單一改動帶來的增益。
2. AUC、F1、pooled PR-area AP、official per-image Detection Score **彼此不同**；每筆分數需列 `model_id、dataset_id、split_id、metric_id、checkpoint_sha、scorer_commit`。
3. 對歷史 Run 缺 source commit / input hash 的事項，標 `Inferred`；不憑現在 Script 推定歷史程式一定相同。
4. **任何新的完整 Training、大規模下載或覆寫 Dataset/Checkpoint**，須先提供成本、風險及實驗計畫給使用者核准；目前 P0 禁止啟動，也不要建立 ChatGPT 工程排程。
5. 官方 0.25475 是 Stage 2 **Private LB**：只能與相同官方評估條件／官方有效提交分數比較；本地共同 Holdout 僅能比較同樣在該 Holdout 評估的模型。
6. 用現有 checkpoints 做共同 Holdout 評估時，**每個 checkpoint 都必須沒有見過 Holdout 的訓練資料**；不同 Fold 的 checkpoint 不可天真合併而隱藏 leakage。

## 4. 與另一個 Agent 對話／交接規範

**角色**：執行 Agent 提交 Evidence + Code + Tests；ChatGPT 負責 Review、指出缺口及驗收 Gate；使用者批准高成本 Training 或研究方向重大變更。

**狀態**：`TODO → IN_PROGRESS → REVIEW_READY → VERIFIED`；存取／資料不足標 `BLOCKED` 並列出具體阻礙。只有經 Review 且通過 Gate 才設為 VERIFIED。

**每次 Agent 回報固定內容：**
- **Task ID / Status / Run environment / Git commit / 日期**。
- **Findings**：新結論、數字、Verified/Inferred/Unknown/Blocked 強度，附 `file:line` / log / manifest hash。
- **Changes**：實際修改哪些程式與測試，不要只給計畫。
- **Validation**：測試命令、結果、資料計數、score、可重現方法。
- **Blockers**：缺資料、權重、環境、Train/Eval overlap、殘存風險。
- **Review question + Next action**：提出一個可判定的問題，與不需完整 Training 的下一步。

**協作規則**：先 `git fetch` 並檢查 `origin/main`，不能覆寫其他 Agent 變更；程式修改與大量結果優先用獨立 Branch／PR，推送前再檢查新 Commit，禁止 force push。不得提交 Kaggle 憑證、DICOM、病人資料、巨大模型權重。報告提供 Commit SHA 與 File Paths。

**交給 Agent 的第一句任務指令：**
> 請執行 [Evaluation Action Items](../evaluation/EVALUATION_AGENT_ACTION_ITEMS.md) 的 EVAL-01～05：先將 src/rsna_metric.py 做 Golden Parity 驗證，再接 Predictions Adapter、修正 DDP 去重／漏評、建立無洩漏 Benchmark，最後對現有 FPN v2 / R101 Checkpoints 重新計分。保留原 Legacy scores；不重新 Training。提交程式、測試、數據證據、Commit SHA，並等待 Reviewer 驗收。

## 5. 執行進度（Agent 後續追加，不覆蓋先前證據）

| 日期 | Task ID | Agent / Commit | Status | Evidence / Tests | Reviewer |
| --- | --- | --- | --- | --- | --- |
| 2026-12-05 | RSNA-P0-01～03 | 本 Roadmap 建立 | TODO | 等待 Agent 實作 | 尚未驗收 |
| 2026-12-05 | RSNA-P0-01 / EVAL-01 | Scorer 雛形與 14 個 CPU 合成測試 | IN_PROGRESS | src/rsna_metric.py、tests/test_rsna_metric.py；尚缺 Golden Parity 和真實 Predictions | 尚未驗收 |

### 參考

- [冠軍上游原始碼（固定 Commit）](https://github.com/i-pan/kaggle-rsna18/tree/2db498fe99615d935aa676f04847d0c562fd8e46)
- [冠軍 Model 1 完整 Ensemble](https://github.com/i-pan/kaggle-rsna18/blob/2db498fe99615d935aa676f04847d0c562fd8e46/src/train/TrainClassifierEnsemble.py)
- [冠軍 10-Fold 分組程式](https://github.com/i-pan/kaggle-rsna18/blob/2db498fe99615d935aa676f04847d0c562fd8e46/src/etl/2_AssignCVFolds.py)
- [Kaggle 官方 Evaluation](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/overview/evaluation)
- [本專案 Dataset / Evaluation Audit](../audits/RSNA_DATASET_EVALUATION_AUDIT.md)
