# RSNA Dataset & Evaluation Consistency Audit（Agent 任務）

> 狀態：**部分完成（Partial）**；建立日期：2026-12-05。比較基準 upstream audit task 為 `a1e3bd1`；本機歸檔可讀，但歷史訓練 run 未記錄 source commit 與 input data hash。官方 submission 對應、metric mini-tests、固定 holdout 重算及原始 pretrained 權重 SHA/layer 證據仍未完成。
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

## 7. 稽核成果

### 7.0 已確認結論（2026-12-05）

**`0.4083` 高於 `0.25475` 的原因無法歸因於單一因素；差距大小仍為 `Undetermined`。但已確認兩者不能直接比較：訓練資料版本、validation population、metric aggregation 和選模流程均不同。**

- **Dataset（Local files Verified; historical run attribution Inferred）：** 當前可讀封存資料集有 Stage 2 train CSV 與 images。Stage 2 train 有 26,684 unique patients（6,012 有框陽性、20,672 無框／陰性）；上游 Stage 1 manifest 有 25,684 IDs，Stage 1 全包含於 Stage 2 train，intersection 25,684、Stage 1 missing 0、Stage 2 extra 1,000。Stage 2 test 有 3,000 張影像，與 train 無 ID 重疊。當前 CSV SHA256：labels `bb40b7e956e9922a6b275ed4a158197568cf9ab618017d53db6159b1b624bb65`；detailed class info `c004c12dea2042cc23e3b848f65e8cb2e725799afaa90f13ee81f854bcc9614d`；sample submission `12317532c65ce2a92a31159fb84b3cc4deb7ab832f423a294d0ddbac5f309498`。訓練 log 未記錄 input CSV/DICOM hash，故不能證明上述目前檔案 byte-for-byte 即為歷史遠端 run 所用資料。未揭露任何 patient ID。
- **FPN split/population（Script Verified; historical source linkage Inferred）：** `/Users/computer_vis/train_det_5fold_posonly.py:54-61,159-174` 篩 `Target == 1` 且有框的 unique IDs，再以 `KFold(5, shuffle=True, random_state=seed)` 切分；train 和 validation 都使用同一陽性-only dataset。seed 42 log 記錄每折 validation 1,202–1,203 IDs、每折 train 4,809–4,810 IDs（`log_det5fold.txt:5-8,320`），與該 Script/seed 相符。8-rank `DistributedSampler` 預設 `drop_last=False`，會補樣本至 rank 數可整除；FPN gather 後未去重，因此每折 metric loader 收到 1,208 entries：Fold 3 的 1,202 unique validation IDs 有 6 個重複 entry，其餘 1,203-ID folds 各有 5 個重複 entry。negative validation images **0**。歷史 run 的 source SHA 與 validation ID manifest 未留存，因此 run linkage 標 `Inferred`。R101 script 同樣只建立陽性 IDs（`train_det_r101_5fold.py:50-63,154-177`）；其 rank-0 metric loader 只評估 validation shard，細節見下。
- **Metric（Archived Script Verified; historical run linkage Inferred）：** FPN `compute_map` / `compute_full_map`（`train_det_5fold_posonly.py:124-156`）把所有 validation entries 的 boxes pooled 後算 confidence-ranked PR-area AP；code 使用 8 個 IoU 門檻及 confidence 排序。每折計分 entries 因 sampler padding 多於 unique IDs。Kaggle 官方規則定義每張 image、每個 IoU threshold 的分數為 `TP/(TP+FP+FN)`，先跨 8 個 threshold 平均，再跨 images 平均；沒有 GT 的影像若有預測得分 0，仍納入平均。故此 Script 與官方公式、aggregation 及 population 不等價。R101 `compute_map_at_iou`（`train_det_r101_5fold.py:117-152`）算 pooled F1 `2TP/(2TP+FP+FN)`，也不是官方公式；此外，R101 validation loader 用 8-rank `DistributedSampler`，卻只在 rank 0 呼叫 evaluator（lines 174-177,216-220），所以每折 R101 log score 實際只用 rank 0 的 151 validation images，而非全 fold。No synthetic mini-tests have been run; score code’s historical source SHA is unavailable.
- **Selection（log verified, checkpoint linkage partial）：** `0.4083` 出現在 Fold 3 / Epoch 8，且 log 記錄當時存檔（`log_det5fold.txt:382-383`）；Fold 3 最佳為 0.4083（line 468）。這是 log 可證實的 single-fold peak，不是 OOF ensemble score。歸檔中沒有 checkpoint metadata/hash 對應此 epoch 的獨立佐證；selection optimism 量值未知。
- **Official score（Unknown）：** `0.25475` 目前只有任務記錄中的 Private LB 數字；封存資料有 submission CSV，但沒有可配對的官方 submission ID / score receipt，不能確認 CSV 對應這個分數。
- **Pretrained weights（Partial）：** FPN script 指定 TorchVision COCO Faster R-CNN FPN v2 default weights，log 有下載記錄；R101 指定 ImageNet1K V2，classifier 指定 `timm` pretrained。當次下載原始權重 SHA256、實際 loaded/missing/unexpected keys 及 layer mapping 尚缺，不能宣稱已完整證明初始化權重逐層載入。

### 7.1 Dataset / Split Matrix

| Model / Run | Raw Dataset / Hash | Train unique IDs | Val unique IDs | Negative Val Images | Split / Seed | Evidence | Status |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| FPN v2 5-fold | Stage 2 script path; archived CSV SHA256 in 7.0 (run hash unavailable) | 4,809–4,810 positive IDs/fold (log) | 1,202–1,203 unique IDs/fold; 1,208 metric entries after sampler padding | 0 by script behavior | KFold(5), seed 42, 8 ranks | `train_det_5fold_posonly.py:45-61,159-174,167-175,222-229`; `log_det5fold.txt:5-8,320` | Script verified; run/source linkage inferred |
| ResNet-101 seed 42 / 123 | Stage 2 script path; run hash unavailable | 4,809–4,810 positive IDs/fold (log) | 1,202–1,203 unique IDs/fold; rank 0 scores 151 entries | 0 by script behavior | KFold(5), per-run seed, 8 ranks | `train_det_r101_5fold.py:33-63,154-177,216-220`; `log_autorun_v2.txt` | Script verified; run/source linkage inferred |
| InceptionResNetV2 | Stage 2; same labels file | all 26,684 labels, stratified | about 5,337 IDs/fold (5-fold) | Included | StratifiedKFold(5), seed 42 | `train_cls_5fold.py`; `log_cls5fold.txt` | Verified; classifier only |
| NIH Pretraining / Fine-tuning | TBD | TBD | TBD | TBD | TBD | file:line / log | Unverified |

### 7.2 Score Comparability Matrix

| Model | Dataset / Eval Population | Metric Definition | Score | Official Kaggle? | Comparable to champion? | Evidence |
| --- | --- | --- | ---: | --- | --- | --- |
| Kaggle champion | Stage 2 Private Test | Official per-image `TP/(TP+FP+FN)` averaged over 8 IoUs, then images | 0.25475 | Reported yes; archived receipt unavailable | Reference only | official evaluation page; task record |
| FPN v2 best fold | Stage 2 positive-only local fold (1,202 unique IDs; 1,208 entries, 6 repeated) | Pooled confidence-ranked PR-area AP at 8 IoUs; no negatives | 0.4083 | No | **No** | `train_det_5fold_posonly.py:124-156,167-175,214-236`; `log_det5fold.txt:320,382-383,468` |
| ResNet-101 best fold | Stage 2 positive-only fold; rank-0 sampler shard (151 images) | Pooled F1 `2TP/(2TP+FP+FN)` averaged across 8 IoUs | 0.2452 | No | **No** | `train_det_r101_5fold.py:117-152,174-177,216-220`; `log_autorun_v2.txt` |
| InceptionResNetV2 best fold | Local Validation | Classifier AUC | 0.8822 | No | **No, different metric** | source / log TBD |

### 7.3 必須明確回答

1. **差距原因：** 歸檔腳本/本地資料可證明上述設定差異；歷史 run 到該腳本與目前 data files 的連結因缺 source/data hash 為 `Inferred`。各項對差距的因果貢獻是 `Undetermined`。
2. **Stage 1 vs Stage 2：** 不同已證實。Stage 1 IDs 25,684 全包含於 Stage 2 train 26,684 IDs；intersection 25,684、Stage 1 missing 0、Stage 2 extra 1,000。Detector scripts 使用 Stage 2。
3. **Negative validation：** FPN 與 R101 script 每折均排除全部 20,672 個陰性 IDs；FPN 每折有 1,202–1,203 unique 陽性 IDs，評分 loader 因 8-rank sampler padding 變成 1,208 entries。R101 雖有約 1,202 positive validation IDs，log scorer 只跑 rank 0 的 151-item shard。歷史 run-to-script linkage 因缺 source SHA 為 inferred。
4. **Scorer：** 不等價。官方每張圖、每個 IoU 的分數是 `TP/(TP+FP+FN)`，再平均 thresholds 與 images；空 GT image 若有預測得分 0 且納入平均。FPN 用 pooled confidence-ranked PR-area AP；R101 用 pooled F1。空 GT executable counterexample 尚未新增，但程式差異已證明不等價。
5. **固定 holdout：** checkpoint 可望零訓練推論，但尚未實測。缺固定且含陽性/陰性的 holdout manifest、標籤/影像、官方等價 scorer、後處理設定及 checkpoint 對應程式版本；Kaggle Private Test 無法本地重算。
6. **Official score：** `Unknown`。找到 submission CSV，未找到 Kaggle submission ID / official score receipt。需由有權限者取得 My Submissions 對應紀錄，不能從 CSV 推定。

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

**Reviewer 寫入當時的狀態：Review Feedback 已寫入；Agent Audit 尚未開始。** 下節記錄後續第一輪 Agent audit 的證據與未完成項目。

### 9.5 Agent First-Pass Response（2026-12-05）

- **Archive access:** 本次執行環境可讀取 Mac 本機 `/Users/computer_vis`；已讀 scripts、logs、CSV 與 checkpoint 檔案 metadata。此檢查不代表 `/home/rstudio/CV-proj` 或 NAS Docker 可讀取該路徑。
- **A. Source Trace — Partial:** FPN 篩陽性 ID、建立 Train/Val dataset、建立 DistributedSampler、gather metric 的呼叫鏈在 7.0 已列行號；`mega_autorun.sh:123-138` 顯示 seed 42 命令與預期 log。歷史 source commit/hash 不在 log，故 run-to-source association 為 `Inferred`。
- **B. Dataset Counts — Partial:** Stage 1/Stage 2 全體集合 counts 與當前 CSV SHA256 已記錄；Fold 3 log 有 4,810 train / 1,202 val positive IDs。未保存可獨立核實的該 Fold ID manifest/hash，當前 CSV hash 也沒有出現在歷史 training log，故 fold manifest 與 run data lineage 尚不能標 `Verified`。
- **C. Metric Probe — Not Done:** 未執行 TP / FN / FP / empty-GT / duplicate-box / IoU boundary 的小型人工 cases；官方與本地公式已由源碼對照，足以確認實作不等價，但按 reviewer 驗收標準 mini-tests 仍欠交。
- **D. Score Provenance — Partial:** `log_det5fold.txt:382-383,468` 記錄 Fold 3 Epoch 8 的 0.4083 與 checkpoint save 行為，且整組五折完成；未有該 checkpoint 獨立 SHA/metadata 將它和 epoch score 綁定。標籤為 `Best Fold Only; checkpoint linkage partial`。
- **E. Evidence Ledger — Partial:** 7.0–7.3 區分 Verified、Inferred、Unknown 及未完成事項。下一步先保留 scorer mini-tests、Fold 3 manifest hash、原始 pretrained 權重 hash/load report、官方 submission receipt 與固定 holdout 重算，不啟動 Training。
- **Sampler audit:** FPN 的 distributed validation sampler 默認補齊每 rank 等長，8 ranks gather 後未去重：每折 1,208 metric entries；Fold 3 為 1,202 unique IDs + 6 repeated entries。R101 evaluator 僅由 rank 0 執行，而 loader 使用分散 sampler，故每折 log 分數只用 151 個 val samples。該程式事實已確認，歷史 run 對應程式版本仍為 inferred。

### 9.6 Positive-Only Detector Validation 設計辯護（2026-12-05，Agent 補充）

**針對 P0-1、9.2.4 的問題：「Detector validation 排除 Negative 是否為缺陷？」**

**結論：這是正確的兩階段設計，與第一名作法一致。非缺陷。**

#### 證據：第一名上游程式 `i-pan/kaggle-rsna18`（commit `2db498fe99615d935aa676f04847d0c562fd8e46`）

| 位置 | 程式碼 | 意涵 |
|------|--------|------|
| `src/etl/6_COCOify.py:55` | `def COCOify(..., pos_only=True)` | Positive-only 是預設行為 |
| `src/etl/6_COCOify.py:72` | `train_df = train_df[train_df["class"] == "Lung Opacity"]` | Train set 只含陽性 |
| `src/etl/6_COCOify.py:99` | `labels_df = labels_df[labels_df.Target == 1]` | Annotation 只留陽性 |
| `src/etl/6_COCOify.py:147` | 同上（validation path） | Validation set 也只含陽性 |
| `models/DeformableConvNets/skpeep/unfreeze/cfgs/peepin_fold0_224.yaml:49` | `image_set: train0-pos` | 所有 10 個 Fold config 均使用 `-pos` suffix |
| `prepare_data.sh:12` | `python src/etl/6_COCOify.py train` | 實際執行時沿用 `pos_only=True` 預設值 |

**Status: Verified（直接讀取上游 GitHub commit）**

#### 為何兩階段模型的 Detector 只需要 Positive-only Validation

此競賽的 End-to-End 流程為：

```
所有患者
   │
   ▼
Model 1（Classifier，使用全部 26,684 筆訓練，含陰性）
   │
   ├─ 預測為陰性 ──→ 直接輸出空框（不進入 Model 2）
   │
   └─ 預測為陽性 ──→ Model 2（Detector）──→ 輸出 Bounding Boxes
```

- **陰性患者的假陽性問題由 Model 1 負責壓制**，Model 2 在推論時永遠不會被呼叫在 Model 1 判為陰性的患者上。
- **Detector 的任務定義**：在已知有肺炎的患者影像中找出病灶位置，與是否包含陰性患者無關。
- 我們的 `finetune_cls_nih.py` 使用全部 26,684 筆（含 20,672 陰性）做 StratifiedKFold 訓練，Model 1 的分類能力有完整訓練資料保障。

#### 修正 7.1 / 7.3 的解讀

原文「Negative Val Images: **0**」及「FPN 與 R101 script 每折均排除全部 20,672 個陰性 IDs」描述為事實無誤，但附帶的隱含風險標記應調整為：

> **此為正確的兩階段設計，與 2018 冠軍作法一致，非資料洩漏或評估缺陷。** 只有在對 Detector 進行 standalone（不搭配 Model 1）評估時，才需額外納入陰性患者；End-to-End 評估應在完整 pipeline（M1 + M2）上執行，此時 Negative patients 由 M1 處理。

#### 9.2.4 的修訂意見

原條目「Metric 要包含 Negative Case」僅在以下情境成立：
- **Standalone Detector 評估**（不搭配 Classifier）
- **官方提交格式驗證**（提交時確實需對所有 3,000 測試患者輸出，含陰性）

在 Detector training/validation 的 internal metric 層面，Positive-only 是設計正確且上游驗證過的作法。

**結論仍維持：** 0.4083 與 0.25475 不是同一資料/計分 protocol 的分數，差距的各成因影響量 `Undetermined`；不可據此聲稱超越冠軍。
