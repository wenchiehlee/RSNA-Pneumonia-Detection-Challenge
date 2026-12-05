# RSNA Dataset & Evaluation Consistency Audit（Agent 任務）

> 狀態：**待稽核（Open）**；建立日期：2026-12-05。這是任務規格，不代表已驗證任何結論。
> 目標：先重現 2018 Kaggle RSNA 冠軍，再在**可公平比較**的條件下尋求超越。此任務禁止啟動完整 Training。
>
> **Reviewer Feedback（2026-12-05）：見第 9 節。** 本次審查基準 Commit 為 `a1e3bd1`，其後尚未取得 Agent 稽核成果；Review 為待處理意見，不是稽核完成證據。

## 1. 背景與待釐清問題

- Kaggle 2018 Stage 2 **Private Leaderboard** 冠軍：**0.25475**（官方隱藏測試集）。
- 自訂 Faster R-CNN ResNet-50 FPN v2：本地 5-Fold 中單一 Fold 最佳 `Kaggle≈` **0.4083**；各 Fold 最佳分數平均約 **0.3943**。
- 自訂 ResNet-101 Detector：單一 Fold 最高本地 mAP **0.2452**；InceptionResNetV2 Classifier 最佳 AUC **0.8822**。
- 前述數字目前**不具直接可比性**：資料版本、Train/Validation IDs、Negative Image 處理、Metric 實作及測試集皆待核實。各 Fold 最佳值平均並非 Ensemble 的 OOF／Private LB 分數。
- 要回答的核心問題：**0.4083 為何高於 0.25475？究竟是 Dataset、Split、Metric、Selection Bias 或模型差異？** 未經實證不可認定其中任一因素是原因。

## 2. 稽核範圍與證據來源

- 優先讀取本機封存實驗 **`/Users/computer_vis`** 的 Training Scripts、Logs、Data Manifests、Checkpoint metadata、推論及 submission 檔；**此路徑位於原 Mac，不一定能在 NAS Docker 直接讀取**。
- 對照遠端訓練目錄 **`/home/rstudio/CV-proj`** 的 scripts／logs；一次 `mega_autorun.sh` 曾遇 Kaggle 401，**不得推論所有封存實驗皆未訓練**。
- 對照 [第一名上游程式](https://github.com/i-pan/kaggle-rsna18)（目前固定 commit `2db498fe99615d935aa676f04847d0c562fd8e46`）、`src/etl/stage_1_patientIds.txt`、`0_Stage1Filter.py` 及 [Kaggle 評分規則](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/overview/evaluation)。
- 重點檢查：`train_cls_5fold.py`、`train_det_5fold_posonly.py`、`train_det_r101_5fold.py`、`train_cls_10fold_extra.py`、`pretrain_nih.py`、NIH fine-tuning scripts、相關 Data Loader、split builder、inference scripts。
- 優先重用 `log_cls5fold.txt`、`log_det5fold.txt`、`log_autorun_v2.txt`、`log_watchdog.txt` 與 `submission_*.csv`；**不要**把只有 Script 設定的項目當作實際執行證據。

## 3. P0-A：Dataset Lineage（最高優先）

對每一組 **model × seed × fold** 確認，不能只從檔名 `stage_1`、`stage_2`、`posonly` 推測：

- [ ] 實際執行使用哪一份 RSNA 原始資料（Stage 1 或 Stage 2）？確認 CSV header、實際 Patient IDs、DICOM／PNG 路徑、資料集版本／SHA256。
- [ ] Train、Validation、Test 各有多少張影像、多少個 unique Patient IDs？各 Label／Class（含無病灶影像）有多少筆？
- [ ] 與上游 **25,684 unique Stage 1 Patient IDs** 清單比較：intersection、missing、extra；如有 Stage 2 新增資料，分開計數。
- [ ] 有無跨 Train/Validation/Test 的 Patient ID 重疊、重複影像、同一影像經轉換後重複計數？
- [ ] 是否曾使用 Stage 2 測試影像或標籤調參／訓練？有無資料洩漏或不適當的 Validation 設計？
- [ ] NIH Chest X-ray 預訓練與 RSNA fine-tuning 是不同資料來源；分開記錄資料路徑、版本與各自 Split。

## 4. P0-B：Split、Sampling 與 Selection Bias

- [ ] 原作者 10-Fold 與目前自訂 5-Fold / 額外 5-Fold 的分法、Seed、Stratification 與 Patient IDs 分別是什麼？
- [ ] 每 Fold 使用的是同一個 Dataset 母集合嗎？Fold 之間有沒有重複 Validation IDs？有沒有 Group-aware Split？
- [ ] 訓練 DataLoader 是否只取 Positive Images？**Validation DataLoader 是否也只取 Positive Images？** 兩者分開檢驗。
- [ ] `train_det_5fold_posonly.py` 中的 `posonly` 在程式碼上實際影響哪個資料階段？不可只根據名稱下結論。
- [ ] 是否同時包含 **Normal、No Lung Opacity / Not Normal**、沒有 Ground-Truth Bounding Box 的影像？統計每個 Split 的 Negative Images。
- [ ] `0.4083` 是否是從多個 Fold、Epoch、Checkpoint 挑選出來的最高值？說明 selection bias；不得將最佳單 Fold 當成整體 OOF。

## 5. P0-C：Evaluation Algorithm 等價性

- [ ] 追到 `Kaggle≈` 計算函式的**原始碼行號與呼叫鏈**；確認其實作，不能僅依函式命名判斷。
- [ ] 核對官方 IoU 門檻 **0.40–0.75（間距 0.05）**、Threshold 比較條件、Prediction 排序、One-to-One Matching 與 AP 彙整方法。
- [ ] 沒有 GT Box 但有 FP Prediction 的 Negative Image 如何計分？沒有 GT 且沒有 Prediction 的影像如何處理？是否被過濾？
- [ ] AP 是 per-image 後取平均，還是全 Dataset pooled boxes？是否排除某些 classes／image groups？
- [ ] Confidence Threshold、NMS、Box Shrink、坐標順序、Resize/Rescale、原圖像素空間與 post-processing 參數有何不同？
- [ ] 以少量人工構造的小型案例做 **unit tests**：完美匹配、全漏檢、僅假陽性、空 GT、重複 Box、IoU 邊界；對照官方或已驗證等價評分器。
- [ ] 確認 ResNet-101 的 `mAP` 與 FPN v2 的 `Kaggle≈` 是否為**同一段計算程式／同一 Protocol**；Classifier AUC 不能混入 Detection Leaderboard 比較。

## 6. P0-D：官方 Submission 與可比較分數

- [ ] 蒐集已存在的 `submission_*.csv`、對應推論 Log、Checkpoint / Ensemble Manifest；核對 row count、Patient IDs、提交日期（若有）。
- [ ] 若**已授權且可存取** Kaggle My Submissions，取得 Stage 1 / Stage 2、Public / Private LB 分數、Submission ID 和 CSV 對應證據；不得繞過登入或揭露 Token。
- [ ] 沒有官方評分證據者明確標示 **Not Verified**，不可把本地 `Kaggle≈` 標成 Private LB。
- [ ] 只有**相同隱藏測試集 + 相同官方 Metric**，或**同一固定 Holdout + 完全相同的 Metric / Protocol**，才可宣稱模型 A 優於 B。

## 7. Agent 必交成果（報告格式）

### 7.1 Dataset / Split Matrix

| Model / Run | Raw Dataset / Hash | Train unique IDs | Val unique IDs | Negative Val Images | Split / Seed | Evidence | Status |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| FPN v2 5-fold | TBD | TBD | TBD | TBD | TBD | file:line / log | Unverified |
| ResNet-101 seed 42 / 123 | TBD | TBD | TBD | TBD | TBD | file:line / log | Unverified |
| InceptionResNetV2 | TBD | TBD | TBD | TBD | TBD | file:line / log | Unverified |
| NIH Pretraining / Fine-tuning | TBD | TBD | TBD | TBD | TBD | file:line / log | Unverified |

### 7.2 Score Comparability Matrix

| Model | Dataset / Eval Population | Metric Definition | Score | Official Kaggle? | Comparable to champion? | Evidence |
| --- | --- | --- | ---: | --- | --- | --- |
| Kaggle champion | Stage 2 Private Test | Official Detection AP | 0.25475 | Yes | Baseline | official leaderboard |
| FPN v2 best fold | Local Validation (TBD IDs) | `Kaggle≈` (TBD code) | 0.4083 | No | **No, pending audit** | source / log TBD |
| ResNet-101 best fold | Local Validation (TBD IDs) | mAP (TBD code) | 0.2452 | No | **No, pending audit** | source / log TBD |
| InceptionResNetV2 best fold | Local Validation | Classifier AUC | 0.8822 | No | **No, different metric** | source / log TBD |

### 7.3 必須明確回答

1. **0.4083 與 0.25475 差距的原因，哪些有證據、哪些仍是推測？** 證據不足時直接寫 `Undetermined`。
2. 是否能證實 Stage 1 與 Stage 2 混用／不同？請提供 ID 集合交集與差集。
3. Validation 是否排除無病灶影像？若有，具體多少張、在哪一段程式發生？
4. 評分器是否與 Kaggle 官方相符？有無可重現的反例（含空 GT）？
5. 既有 Checkpoints 能否在**同一固定 Holdout** 零訓練重新評估？若缺資料，缺的是什麼？
6. 是否能找回官方 Stage 2 Private LB 成績？若不能，指出存取障礙與下一步。

## 8. 驗收標準與執行限制

- [ ] 每一個數字附**實際檔案路徑、行號／Log 時戳、實際 ID 計數或 SHA256**；註明 `Verified`／`Inferred`／`Unknown`。
- [ ] 產出 train/val/test 的 ID set difference 和 Negative Image counts；不公布可識別病人的原始資料。
- [ ] 提供 Metric 差異表及小型測試案例；只使用必要且低成本的推論／評分重算。
- [ ] 在 README 回填稽核結論，保留**本文件作為完整證據入口**；補上結論所依據的 Commit SHA。
- [ ] 任何仍無法證實的事項，保留為未完成，不得宣稱超越 Kaggle 冠軍。
- 禁止重新訓練、重新下載完整資料集、覆寫原始 Dataset 或 Checkpoints；不得將 Kaggle Credentials、DICOM、病人資訊或大型權重提交到 Git。

**結論門檻：** 在這份稽核完成前，`0.4083 > 0.25475` 只是一個**跨資料集／評分情境的數字比較**，不構成模型優於冠軍的證據。

## 9. Reviewer Feedback（2026-12-05；審查基準 `a1e3bd1`）

**Review 結論：Needs Evidence / Changes Requested。** 截至本次檢查，遠端 `main` 尚無後續 Agent 稽核 Commit；本節評的是**任務設計與證據缺口**，不是對尚未提交的 Agent 結論背書。不得把以下事項標為 `Verified`。

### 9.1 必須先處理的 P0 問題（依順序）

| 優先 | Review 意見 | Agent 具體交付物 | 判定條件 |
| --- | --- | --- | --- |
| **P0-1** | `posonly` 可能只影響 Training，也可能影響 Validation；不可由檔名下結論 | `train_det_5fold_posonly.py` 到 Dataset / sampler / evaluator 的完整呼叫鏈；各 Fold 的 Train / Val positive、negative、empty-GT 影像計數 | 有 source line + 真實 Dataset Manifest；明確說明 0.4083 分母有哪些影像 |
| **P0-2** | Stage 1 vs Stage 2 來源不能靠 Script 名稱猜測 | 每一組 run 的 CSV / DICOM 根路徑、原始 file hash、Patient ID unique count、與上游 Stage 1 25,684 IDs 的 intersection / missing / extra | 實際輸入可追溯，並區分 Stage 2 擴充資料與 Stage 2 隱藏測試集 |
| **P0-3** | `Kaggle≈` 必須證明與官方評分器等價 | evaluator 函式碼 line reference、空 GT / 假陽性 / IoU 邊界 mini-tests、逐張差異表 | 未通過等價檢驗前，維持 `Local Approximation — Not Official` |
| **P0-4** | FPN v2 最佳 Fold 0.4083 是選擇後的峰值，不等同於 Ensemble / OOF | Fold × Epoch × checkpoint 成績來源、選模規則、OOF 預測是否存在 | 清楚區分 Best Fold、Mean of Best Folds、OOF 與 Private LB |
| **P0-5** | 必須確認官方 Submit 真正存在且對應哪個權重 | Submission ID / 時間 / CSV hash / inference log / checkpoint manifest / Public-Private Score 對照 | 無法取得記錄時填 `Not Verified`，不把 `submission_*.csv` 視為已評分證據 |

### 9.2 阻礙執行與需補強的地方

1. **封存資料存取 Gate：** `/Users/computer_vis` 是 Mac 上的位置，非目前 NAS Docker 的已驗證路徑。Agent 先回報「可否讀取、透過何種已授權環境、確切根目錄」，不可因無法存取便把 `TBD` 當作零筆。若無存取權，明確標記 `Blocked: archive unavailable`。
2. **實際 Run 與程式版本綁定：** 不能拿現存 Script 自動當作歷史執行版本。優先從 log 命令、配置、日期、git SHA、checkpoint metadata 證明 run 用的是哪份 source；無法核實者列為 `Inferred`。
3. **Split Manifest 要可重算：** 輸出 Fold ID / Seed / patient ID 集合 hash / 每類樣本量。只提供整體影像張數不夠，也需處理 duplicate、patient-level leakage、正常影像與無 Box 影像。
4. **Metric 要包含 Negative Case：** 比較 AP 聚合單位（per-image vs pooled）、沒有 GT 的處理、FP 影響、IoU 門檻、空 Submission、NMS / Confidence / Box Resize。寫明「差異出在哪行程式」，不能只附兩個分數。
5. **同資料公平評估 Gate：** 有條件時先讓既有 FPN v2、ResNet-101 及冠軍參考權重使用*完全相同*的固定 Holdout 與 metric 重算；若無冠軍權重或無相同測試集，就不能宣稱 0.4083 超越 0.25475。
6. **歷史跑次與 Kaggle 401 要分開：** `/home/rstudio/CV-proj` 的一筆 401 failed run，不能推翻 `/Users/computer_vis` 封存已完成 Training；也不能把兩組的 checkpoint / logs 誤配。

### 9.3 建議 Agent 第一輪只交付的最小成果（無需 Training）

- [ ] **A. Source Trace**：找出 `Kaggle≈` 真正的程式行號及 `posonly` 所在 filter；說明 Train / Val 是否各自排除 Negative，附一小段呼叫鏈。
- [ ] **B. Dataset Counts**：至少對 0.4083 所在 Fold 列出 Train / Val unique IDs、Positive / Negative / Empty-GT 數量、資料來源及 manifest checksum。
- [ ] **C. Metric Probe**：至少 5 類手工測試（TP、FN、FP、empty GT、duplicate box），提出官方等價或不等價的可驗證結論。
- [ ] **D. Score Provenance**：從原始 Log 證實 0.4083 對應的 Fold、Epoch、Checkpoint 與計分資料；標示 `Best Fold Only`。
- [ ] **E. Evidence Ledger**：上述每項皆寫 `Verified / Inferred / Unknown / Blocked`、來源路徑與行號、阻礙及下一步，不得補推測值。

### 9.4 Reviewer 的完成門檻

第一輪**只要先確認** 0.4083 的 Validation Population（尤其無病灶影像）與 Metric 實作，就能大幅縮小分數落差原因；其餘 Stage 1 / Stage 2 和官方 Submission 的稽核可接續完成。**不得在第一輪結果尚未產出前直接啟動全天 Training。**

**目前狀態：Review Feedback 已寫入；Agent Audit 尚未完成。** 在獲得可追溯的實際證據前，不修正 0.4083 / 0.25475 這兩個已報告數字，但保留「不同評分情境、不可比較」標示。
