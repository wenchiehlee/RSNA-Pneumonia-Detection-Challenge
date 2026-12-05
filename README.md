# RSNA 肺炎偵測競賽：重現冠軍並超越第一名的研究計畫

本專案的**最終研究目標是超越 RSNA Pneumonia Detection Challenge 2018 第一名的競賽結果**。目前的第一步不是直接追分，而是**忠實重現第一名的訓練與評估結果**，建立可信、可比較的 Golden Baseline，再透過受控實驗驗證改進方法。訓練結果差異診斷、模型可重現性（Reproducibility）及 GPU 成本控制，都是達成最終目標的手段。

> **文件狀態（2026-12-05）**：本 README 記錄討論結論與實驗計畫。本次文件更新**沒有**執行訓練、推論、Checkpoint 稽核或分數驗證。

### Model 1 + Model 2：Agent 協作 Roadmap（最新執行入口）

**[Model 1 / Model 2 重現、統一 Benchmark 與 Agent 協作 Roadmap](docs/roadmaps/MODEL1_MODEL2_EXECUTION_ROADMAP.md)** — 含任務 ID、前三項 P0 優先工作、後續 Golden Baseline／2×2 消融、完成 Gate、跨 Agent 回報格式與 Git 協作規則。

**前三項依序**：① 修正官方等價 Evaluation 與無資料洩漏的評估集；② 重現冠軍 Model 1 並與我們的 Model 1 比較；③ 固定 Model 1，公平比較 FPN v2、ResNet-101 與冠軍 Model 2。**禁止直接啟動完整 Training**；請執行 Agent 先從 `RSNA-P0-01` 開始，回報證據／測試，交給 Reviewer 驗收。

### Agent Action Items：先修正評分方法（P0）

**[依嚴重程度排序的 Evaluation Action Items](docs/evaluation/EVALUATION_AGENT_ACTION_ITEMS.md)** — 優先統一逐影像 IoU 計分、修正 DDP 重複／漏評、建立無洩漏 Benchmark，再用既有 FPN v2 / R101 Checkpoints 重新算分。現有 scorer 雛形有 14 個 CPU 合成測試，但尚未 Golden Parity／實際重新評分，**不能宣稱官方等價完成，也不需要重新 Training**。

### Agent 待辦：Dataset 與 Evaluation 一致性稽核（P0）

**[RSNA Dataset & Evaluation Consistency Audit：完整檢查問題、證據要求、交付表格與驗收條件](docs/audits/RSNA_DATASET_EVALUATION_AUDIT.md)**

先確認自訂 FPN v2 本地 `Kaggle≈ 0.4083` 與第一名 Stage 2 Private Leaderboard `0.25475` 之間的 **Dataset、Positive/Negative Validation Population、5-Fold／10-Fold Split、Metric 與 Submission** 差異；兩者目前不可直接比較。此任務優先重用 `/Users/computer_vis` 封存 Training 結果，**不重新 Training**，Agent 應逐項提供程式行號、Logs、實際 Patient IDs 計數及可查證的結論。

## 1. 研究目標與目前問題

**最終目標（Phase 2）：** 在與 2018 第一名**相同且可比較的資料版本、評分方法及測試條件**下，開發成績優於冠軍的偵測模型／Ensemble，並以可稽核的實驗結果證實改進。

**當前目標（Phase 1）：** 先完整重現第一名的原始方法與結果，查清之前訓練分數不一致的原因，建立可重複執行、可稽核、可追蹤的 **First-place Golden Baseline**。**Phase 1 是必要里程碑，而不是研究終點。**

### 已知現況

- 曾使用公開的**第一名訓練腳本**進行 Training，但結果**未能重現**作者公布的分數。目前尚未在此工作區核對那次實驗的完整 Logs、Config、Checkpoints 與實際成績。
- 以目前的運算環境，完整訓練一次約需 **24 小時**。不應只因懷疑某個參數有問題就直接重跑。
- 主要待查假設之一為**預訓練權重（Pretrained Weights）或訓練設定不一致**；目前**尚未證實**。
- 「Leaderboard 高分」、「程式碼公開」與「第三方可從頭重現訓練結果」是三件不同的事。
- 必須保留過去訓練的 Logs 與 Checkpoints，優先確認差異發生在 Training、Inference、Evaluation Metric，還是資料及 Fold 分割。

### 階段驗收標準

**Phase 1：重現第一名（目前優先）**

1. 固定 Dataset、Split、Evaluation 程式及 Checkpoint 後，同一模型重複評分可得到一致的結果。
2. 以作者提供的 Final Checkpoints 驗證相同推論流程；若官方測試標籤／Leaderboard 可用，再對照原作者的競賽分數。
3. 以第一名的原始環境、Pretrained Weights、Training Steps、Checkpoint 選取和 Ensemble 設定從頭訓練，得到與作者結果**在合理隨機波動範圍內接近**的結果，並留下完整證據。
4. 透過不同 Seed 的實驗估計結果波動；不要求 GPU 權重逐位元相同，也不混用 Validation 與 Private Leaderboard 分數。若原始競賽測試無法重跑，需明確標示重現證據的限制，不能宣稱已重現官方成績。

**Phase 2：超越第一名（Phase 1 通過後）**

1. 在固定的第一名 Golden Baseline 上，逐項提出並驗證 Pretraining、Architecture、Augmentation、Loss、Post-processing 或 Ensemble 的改善假設。
2. 僅使用**同一 Dataset、同一評估規則、同一獨立測試集**比較改進模型與第一名；不能拿不同 Split 的高分宣稱超越冠軍。
3. 以獨立測試結果及多 Seed 的重複實驗支持優勢；除分數外，同步記錄推論／訓練成本與穩定性。

## 2. 參考實作與證據強度

| 參考專案 | 用途 | 已公開的內容 | 限制 |
| --- | --- | --- | --- |
| [i-pan/kaggle-rsna18](https://github.com/i-pan/kaggle-rsna18) | **2018 第一名：主要重現目標** | `train.sh`、`prepare_data.sh`、`predict.sh`、`train_simple.sh`、預訓練與最終權重的取得方式 | 多種模型架構、舊版 Python/CUDA、需要手動選 Checkpoint |
| [alessonscap/rsna-challenge-2018](https://github.com/alessonscap/rsna-challenge-2018) | **較簡單的參考 Baseline（第十名）** | Docker／虛擬環境、RetinaNet／ResNet101、資料處理、訓練與評估指令 | 文件較容易稽核，**不代表**已獲獨立驗證可重現其分數 |
| [Tatiana Gabruseva 的 RSNA 專案](https://github.com/tatigabru/kaggle-rsna) | 其他研究 Baseline | 公開的模型程式及研究資料 | 比較前仍須查核 Dataset Split、Weights、Metric、Environment |

**證據原則：** 本專案尚未驗證有獨立第三方成功「從原始權重與資料重新訓練完整第一名模型、且重現第一名最終分數」的完整紀錄。也不能在缺乏實際重跑證據時，宣稱第十名一定可以重現。

### 原始參考連結

- [Kaggle RSNA 競賽](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge)
- [Kaggle 官方評分規則](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/overview/evaluation)
- [第一名技術說明](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/writeups/ian-pan-alexandre-cadrin-1st-place-solution-overvi)
- [第一名 Checkpoint 資料集](https://www.kaggle.com/datasets/vaillant/rsna18-pna-checkpoints)
- [第十名文件](https://rsna-challenge-2018.readthedocs.io/en/latest/)

## 3. 第一名重現流程的關鍵陷阱

以下整理自原作者 README 與公開流程，執行前仍應將所使用的上游 Git Commit 固定下來：

- **訓練使用 Stage 1，而不是直接將新增的 Stage 2 資料全數用來訓練。** 原作者的順序是下載競賽資料，執行 `python src/etl/0_Stage1Filter.py`，再執行 `sh prepare_data.sh`。
- 歷史軟體環境包括 Python 2.7、Keras 2.2.0、CUDA 8.0、cuDNN 6.0，以及用於 Deformable Networks 的 MXNet `mxnet-cu80==1.3.0`。改用現代套件是**另一個實驗條件**，不能直接視為完全照原始方法重現。
- `SETTINGS.json` 會影響資料路徑；灰階影像模型設定與 `.keras/keras.json` 也可能影響執行行為。
- 作者提供約 **22 GB** 的套件，包含**最終訓練權重與預訓練權重**。檔案存在不代表模型真正成功載入；需要檢查載入紀錄與 Layer 對應。
- Classifier 必須按照**每個 Fold 最高 AUC+F1** 選取一個 Checkpoint，移動並改名至推論預期的位置。RetinaNet 另有明確的 Checkpoint 選擇方式，Deformable Networks 則使用最後的 Checkpoints。
- `CUDA_VISIBLE_DEVICES` 及每個 Fold 的 YAML GPU 設定可能不一致，導致執行行為偏離預期。
- 原作者的 `train_simple.sh` 使用一個 InceptionResNetV2 分類器及五個 Deformable Relation Networks；其 README 記載 Stage 2 Private Leaderboard 約為 **0.253**。它是較簡化的重現目標，**不保證**重新訓練後會得到相同分數。
- 若懷疑舊版 Script 有 Bug 或套件不相容，必須先對照**固定的上游 Commit** 驗證，再將修補以獨立 Patch 記錄；不可默默更改原始條件。

### 優先調查：Pretrained Weights

必須區分以下三類權重：

1. **NIH15**：胸部 X 光資料預訓練的 Classifier 初始權重。
2. **Detector Backbone 初始權重**：例如 ResNet-101。
3. **Final RSNA Checkpoints**：作者完成 RSNA 訓練後提供的權重。

應核對實際檔名、完整路徑、SHA256、框架的 Weight Loading Log、Layer 是否吻合，以及 Script 所指定的檔案版本。**不可在未記錄情況下，以一般 ImageNet 權重代替 NIH15。**

「預訓練權重造成分數差異」目前仍是**假設**。NIH15、ImageNet 與 Random Initialization 的比較，必須固定**相同 Classifier Architecture、同一 Fold、相同訓練程序**；不可直接拿分類 AUC 與偵測 mAP 互相比較。

## 4. 評分方法與資料完整性

- **競賽主要指標：** RSNA 競賽針對偵測 Bounding Boxes 定義的 Average Precision，並以指定的多個 IoU 門檻計算；應使用官方定義或經驗證等價的實作。
- **Classifier 診斷指標：** ROC AUC、F1 和正負樣本比例。這些**不是**競賽 Detection Score。
- **不可混用：** 本地 Validation、Out-of-Fold（OOF）、Stage 1 Leaderboard、Stage 2 Private Leaderboard。
- **固定 Dataset Lineage：** 原始資料版本、影像數與標註數、Stage 1 篩選、DICOM 轉換、灰階及 Channel 順序、Normalization、Resize、Augmentation、Patient／ID 分組、所有訓練／驗證／測試 Split。
- 保存 Split Manifest 與 Hash，避免同一病人的資料跨越訓練及驗證區而造成 Data Leakage；不可使用最終測試集調整模型或 Threshold。
- 記錄 Confidence Threshold、NMS、IoU 門檻、Box Format、Box Resize／Shrink、Ensemble Weights。Post-processing 不一致可能比 Training 改動更影響分數。

## 5. 分階段實驗計畫（每次完整訓練約 24 小時）

**執行原則：未完成免訓練稽核及小規模診斷之前，不啟動新的全天完整 Training。**

| 實驗 | 成本 | 操作內容 | 必須保留的證據 | 通過條件 |
| --- | --- | --- | --- | --- |
| **E0** | 無須訓練 | 以固定的 Evaluation Script 重新評分現有模型 | Predictions、Metric 實作、Evaluation Commit、Split Hash | 同一 Checkpoint 可重複得到一致分數 |
| **E1** | 無須訓練 | 使用作者的**最終 Checkpoints** 執行相容的推論及評估 | Reference Predictions、逐張差異 | 若不符，先查資料／推論／Metric |
| **E2** | 無須訓練 | 稽核 Stage 1 篩選、Fold、初始權重來源、SHA256、環境及原始 Scripts | Manifest、差異報告 | 無未解釋的設定不一致 |
| **E3** | 極小規模訓練 | 固定少量影像（例如 16–32 張），關閉隨機 Augmentation，執行 Overfit Test | Loss、Gradients、Predictions | 確認模型能學習；否則檢查 Labels／Loss／Optimizer |
| **E4** | 短程訓練 | 只訓練一個 Model、一個 Fold、固定少量 Optimizer Steps | Loss Curves、AUC／F1 或 AP、GPU 吞吐量 | Loss、Metric 和 Checkpoints 行為合理 |
| **E5** | 約 24 小時 | 完整訓練**一個固定且未修改的 Baseline** | Run Manifest、最佳 Checkpoint、Validation Predictions | 建立可信且可比較的 Baseline |
| **E6** | 約 24 小時 | 在 E5 的基礎上**只改一個變因**，如 Pretrained Initialization | 成對分數與曲線、完整 Config Diff | 能支持或否定指定假設 |
| **E7** | 後續完整訓練 | 對有希望的設定使用其他受控 Seed 重複實驗 | 分數分布與波動 | 量化 Run-to-Run Variance |

### Phase 1 完成後：超越第一名的改善研究

E0–E7 主要用來**建立、驗證及重現冠軍 Baseline**，不是最終研究的全部。當 Phase 1 有可信的基準結果後，才開始 Phase 2 的改善實驗：

1. 以同一 Evaluation Pipeline 比較 Pretraining、Backbone／Detector、資料增強、Loss、Post-processing 與 Ensemble 的候選方法。
2. 每輪先提出一個明確假設，使用小規模實驗篩選，再將 GPU 預算投入有價值的完整 Training。
3. 比較候選方法與**真正重現的第一名 Baseline**，以相同獨立測試集驗證是否超越；若 Stage 2 Private Leaderboard 已無法評估，須明確將結論限定為可取得的固定測試集。
4. 保存改進幅度、不同 Seed 變異、執行成本與模型版本，確認成果不是偶然的單次最高分。

**GPU 成本管理：** E0–E2 不耗 Training 時間；E3–E4 僅使用少量且預先設上限的 GPU 預算，實際時間依硬體測量。E5–E7 每次都要有明確的研究問題與啟動理由。**早期 Loss 較低，不代表最終 mAP 較高。**

### 依 Checkpoint 結果判斷排查方向

1. **作者 Final Checkpoints + 原始 Evaluation 無法吻合：** 優先查 Dataset Version、Preprocessing、Inference、Threshold／NMS、Bounding Box 轉換與 Metric。
2. **作者 Checkpoints 可以吻合，但自己 Training 的模型不行：** 優先查 Pretrained Initialization、Split、實際訓練 Steps、Optimizer／LR、Seed、Augmentation、失敗的 Folds 及 Checkpoint 選擇。
3. **自己的 Validation 分數吻合，但 Private Leaderboard 不吻合：** 檢查 Dataset Shift、Metric 實作差異、標註政策及 Post-processing；不能假設知道未公開測試集的真值。

## 6. 控制變因實驗（E0–E4 通過後執行）

**假設 H1：Pretrained Initialization 是第一名模型無法重現的關鍵原因。**

| 組別 | 模型 | 初始化方式 | 其餘固定條件 |
| --- | --- | --- | --- |
| **A（原始 Baseline）** | 選定的第一名 Classifier | 原作者 NIH15 Checkpoint | Split、Architecture、Preprocessing、Training Steps、Batch Size、Optimizer、LR Schedule、Augmentation、Seed、Evaluation |
| **B（比較組）** | 與 A 完全相同 | ImageNet Initialization | 除初始權重外，其餘全部與 A 相同 |
| **C（選用）** | 與 A 完全相同 | Random Initialization | 除初始權重外，其餘全部與 A 相同 |

先在相同 Training Steps 下執行短程測試，確認權重成功載入、Gradient 正常，再視必要性進行完整 Training。儘量使用**相同 Split 與配對 Seed（Paired Seed）**隔離權重差異；可信 Baseline 成立後，再增加不同 Seed 估計波動。

**禁止** B 或 C 不小心從 A 的 Checkpoint Resume，否則變因控制失效。

## 7. 每次實驗必須保存的紀錄與產物

每個 Run 都應保存：

- `run_id`、UTC 開始／結束時間、負責人、實驗目的、假設與預期決策。
- Repository URL、Git Commit、未提交的 Diff／Patch、Container Image Digest、Python／Framework／CUDA／cuDNN／Driver／GPU 版本。
- Dataset 版本與 Annotation Checksum、Patient IDs、Fold／Split Manifest Checksum。
- Model Architecture、初始化權重完整路徑及 SHA256、載入 Log，以及 Missing／Unexpected Weight Keys。
- Seed、Reproducibility Flags、Batch Size、Gradient Accumulation、Optimizer、LR Schedule、總 Optimizer Steps、Image Size、Augmentation、Precision。
- Loss Curves、**各個 Checkpoint 的 Validation Metrics**、Checkpoint Selection Rule、所選 Checkpoint Hash、Inference Predictions。
- Inference／Evaluation 的 Commit、Score、NMS／Threshold／Bounding Box 設定。
- Wall-clock Time、GPU 利用率、失敗及提前終止資訊；不能只因 Shell Script 執行完畢就認定所有模型成功訓練。

以下為**建議的未來目錄結構**，本次文件更新不建立這些實驗檔案：

```text
experiments/
  E0-existing-baseline/
    manifest.yaml
    metrics.json
    predictions.csv
    logs/
  E5-canonical/
    manifest.yaml
    metrics.json
    checkpoints/       # 大型權重放外部儲存，不直接提交一般 Git
    logs/
```

**資料安全：** 不要將 Kaggle DICOM 原始資料、大型模型權重、憑證或可識別病人的中繼資料提交到本文件 Repository；使用 Checksum 與外部儲存位置參照即可。

## 8. 立即可執行的下一步與驗收清單

- [ ] **P0：完成 Kaggle 存取與資料下載修復**，按第 10 節驗證競賽存取、檔案完整性與 Stage 1 IDs；修復前不可啟動正式 Training。
- [x] 找到封存的 Training Logs、Checkpoints 與部分執行 Commands（`/Users/computer_vis`）。
- [x] 將可辨認的訓練設定按 model／seed 計數，並記錄 NIH classifier partial run 的停滯診斷限制。
- [ ] 找到官方 Kaggle Leaderboard Score 並確認其對應 Submission；現有資料只有本地 Validation 指標與 Submission CSV。
- [x] 固定第一名上游 Git Commit：`i-pan/kaggle-rsna18` 的 `master` 在本次稽核時指向 `2db498fe99615d935aa676f04847d0c562fd8e46`。另核對遠端上次使用的自訂 Script 與實際停在哪個步驟。
- [x] 確認遠端 GPU、Driver 與 Runtime；結果記錄於第 9 節。
- [ ] 取得原始 Pretrained Weight 檔後，記錄其 SHA256、Weight Loading Log，並核對 Layer 對應。封存資料已有訓練 Checkpoint 與部分初始化證據，但原始 ImageNet／COCO 權重的完整 SHA256 及 missing／unexpected Layer 記錄仍缺。
- [ ] 建立 Stage 1／Split／Annotation Manifest，完成無須 Training 的 Evaluation Smoke Test。
- [ ] 執行 E0；若作者權重及資料可用，再執行 E1。記錄比較的究竟是哪一種 Metric。
- [ ] 前述驗證通過後，再執行 E3／E4；先專注一個 Fold 與一個 Model。
- [ ] 只有具備完整 Manifest 與明確判斷目標，才核准約 24 小時的 E5 Training。

## 9. 目前證據與執行狀態

### 遠端訓練環境稽核（2026-12-05）

以下資訊來自本次對遠端訓練主機的唯讀檢查；連線憑證不記錄於此 Repository：

- **GPU：** 8 張 NVIDIA Tesla V100-SXM2-16GB。
- **Driver：** NVIDIA Driver 550.163.01；`nvidia-smi` 顯示 CUDA 12.4。這是 Driver 支援的 CUDA 版本資訊，不等同於 PyTorch 使用的 Runtime 版本。
- **Runtime：** Python 3.8.10、PyTorch 2.0.1+cu118，PyTorch CUDA Runtime 11.8；`torch.cuda.is_available()` 為 `True`，可見 8 張 GPU。未安裝 `nvcc`。
- **稽核目錄：** `/home/rstudio/CV-proj`，含 `mega_autorun.sh`、`log_mega.txt`、NIH pretraining、classifier fine-tuning、FPN v2 detector、ResNet-101 detector 與 inference 程式。

### 上次執行判定

封存資料位於本機 `/Users/computer_vis`，未複製大型 Dataset 或 Checkpoints 到本 Repository。證據顯示有多次**自訂 PyTorch 實驗**，不是第一名上游的完整 `train.sh` 或 `train_simple.sh`：

- `log_cls5fold.txt` 對應 `train_cls_5fold.py`：InceptionResNetV2、5-fold classifier。各 Fold 最佳 Validation AUC 為 **0.8822、0.8745、0.8756、0.8787、0.8779**；每 Fold 的最佳模型已儲存為 `cls_irv2_fold{0..4}_best.pth`。
- `log_det5fold.txt` 對應 `train_det_5fold_posonly.py`：Faster R-CNN ResNet-50 FPN v2、5-fold detector。各 Fold log 中最高的 `Kaggle≈` 值為 **0.4025、0.3714、0.4083、0.3986、0.3905**，並產生 `det_fpnv2_fold{0..4}_best.pth`。
- `server_autorun_extended.sh` 記錄額外的 FPN detector seeds 123／456 與後續 10-classifier／15-detector ensemble 流程；`server_autorun_v2.sh` 則明確執行 ResNet-101 5-fold seed 42、seed 123，再執行 v3 inference。
- `train_cls_10fold_extra.py`、fold 5–9 的 classifier Checkpoints，以及 inference 對 10 個 classifier 的載入紀錄，支持額外 5-fold classifier 訓練已完成；此組沒有獨立保留的 training log。
- `log_autorun_v2.txt` 記錄兩組 ResNet-101 5-fold 訓練完成，各 Fold 最佳 Validation 分數分別為 **0.2335、0.2330、0.2403、0.2358、0.2384**（seed 42），以及 **0.2422、0.2413、0.2173、0.2452、0.2370**（seed 123）。後續源碼稽核發現這些並非全 fold 分數：validation loader 使用 8-rank `DistributedSampler`，但 evaluator 只在 rank 0 執行，實際每折只計算 rank 0 的 151 張陽性影像，且所謂 mAP 實作為 pooled F1。推論 log 記錄載入 10 個 classifier 與 25 個 detector；外層 autorun 記錄 `ALL DONE`。不過 `log_infer_v3.txt` 本身只到 100/1544，應保留這項 log 不完整的限制。
- `log_watchdog.txt` 與 `checkpoints/` 顯示另一個較新的 NIH pretraining／10-fold fine-tuning 流程至少跑到 fold 3 epoch 4；fold 0–2 有完成 Checkpoints，沒有 fold 3–9 的完成產物。

以一次模型／seed 設定為一組、fold 不分開計數，目前可辨認出**至少 12 組訓練**：3 組早期 prototype（SSDLite、Cascade、RetinaNet）、2 組 classifier（InceptionResNetV2 5-fold 與額外 folds 5–9）、3 組 FPN v2 detector seeds、2 組 ResNet-101 detector seeds、1 組 NIH pretraining，以及 1 組 NIH classifier fine-tuning partial run。前 11 組有完成紀錄或完整模型產物；最後 1 組只確認部分完成。此數目不把純 inference 算成 Training，也不把沒有 training log／checkpoint 證據的 Mask R-CNN 推論檔推定為一次訓練。

### Partial run 停止原因分析

- `log_watchdog.txt` 最後記錄 NIH classifier 在 fold 3 epoch 4；該 log 沒有 traceback、OOM、明確退出碼或「全部 10 folds 完成」訊息。現有證據只能確認這是 partial run，**不能確定它為何停止**。
- `watchdog.sh` 的監控迴圈以 tmux `mega` session 是否存在判斷是否正常，session 存在時只抄錄 `log_mega.txt` 最後一行，沒有驗證該行是否持續更新，也沒有訓練程序 heartbeat／進度 timeout。因此 process 卡住或 log 停更時，watchdog 仍可能持續記錄 `OK`；這是監控上的盲點，不是已證實的停止原因。
- 另一份 `log_mega.txt` 有 Kaggle 401 與 DICOM 數量為 0 的下載失敗，但 `log_watchdog.txt` 又證明某次 NIH fine-tuning 確實啟動。兩份記錄不足以確認這次下載錯誤是否造成 partial run；需比對當次的完整 `log_mega.txt`、`log_nih_finetune.txt`、遠端 process exit／tmux 狀態與 kernel OOM log 才能定因。

另一次遠端 `/home/rstudio/CV-proj/log_mega.txt` 的 `mega_autorun.sh` 嘗試確實在 Kaggle 下載失敗：第一次 CLI 不接受 `--unzip`，重試回覆 `401 Unauthorized` 且 DICOM 數量為 0。這是該次執行的結果，不能代表 `/Users/computer_vis` 封存的其他訓練也沒有執行。

目前找到的分數是本地 Validation 指標，**沒有找到可確認的官方 Kaggle Leaderboard Score**。`train_det_5fold_posonly.py` 將 `Kaggle≈` 定義為 holdout validation 上 IoU 0.40 至 0.75 的 AP 平均；它不是 Kaggle 伺服器回傳分數。資料夾中有多個 `submission_*.csv`，但未找到 Submission 對應的官方 Score 紀錄。

### Dataset / Evaluation 稽核結論（工作樹 commit `a1e3bd1`）

`0.4083` 與第一名 Private LB `0.25475` **不能直接比較**，也不能據此說本地模型超越冠軍。稽核確認 FPN/R101 自訂 detector 使用 Stage 2 train（26,684 patients；其中 20,672 陰性），而上游第一名流程使用 Stage 1（25,684 IDs；全在 Stage 2 中，Stage 2 另多 1,000 IDs）。更關鍵的是，自訂 detector 每折 validation 僅含約 1,202 陽性 patients，排除所有陰性影像；FPN 的 `Kaggle≈` 是跨影像 pooled、confidence-ranked PR-area AP。Kaggle 官方則每張影像先以 `TP/(TP+FP+FN)` 計算 8 個 IoU 門檻的平均，再跨影像平均，且空 GT 影像仍納入。R101 log 的 `mAP` 實際是 pooled F1。`0.4083` 又是從五折與最多 20 epochs 選出的最高單一 validation 值。

目前可讀取的封存資料位於 Mac 路徑 `/Users/computer_vis`（不代表 NAS Docker 也可讀）。程式行為、log 數字與本機資料集計數已核對，但歷史訓練 run 沒有記錄 source commit SHA 或 input CSV/DICOM hash，因此 run-to-script/data linkage 標為 **Inferred**，不當作 Verified。FPN validation sampler 會把 1,202–1,203 個 IDs 補齊到 1,208 entries，沒有去重（PyTorch [`DistributedSampler`](https://docs.pytorch.org/docs/stable/data.html#torch.utils.data.distributed.DistributedSampler) 預設 `drop_last=False` 會補 index）；R101 evaluator 只計 rank 0 的 151 個 validation samples。**每項差異造成多少分數差距仍無法判定**；封存資料沒有能配對 `0.25475` 的 Kaggle submission receipt。完整 split counts、CSV SHA256、程式行號、reviewer feedback 與待辦項目見[資料集與評分稽核報告](docs/audits/RSNA_DATASET_EVALUATION_AUDIT.md)。

### Pretrained Weights 與 Checkpoint 證據

- `train_cls_5fold.py`、`pretrain_nih.py` 使用 `timm.create_model('inception_resnet_v2', pretrained=True, ...)`。這證明程式指定 timm 預訓練初始化；現有 classifier log 沒有記下來源權重的下載／載入鍵資訊，因此來源檔 SHA256 與 layer report 尚未確認。
- `log_det5fold.txt` 有 TorchVision COCO Faster R-CNN FPN v2 權重下載紀錄（檔名 `fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth`，約 167 MB）；訓練程式使用 `FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT` 並成功產生 detector Checkpoints。這是 COCO detection 初始化的證據，不是第一名原始權重。
- `train_det_r101_5fold.py` 指定 ImageNet1K V2 ResNet-101 backbone，且訓練完成並保存各 Fold Checkpoint；但 log 沒有列出實際載入鍵、原始檔 SHA256 或 missing／unexpected keys。
- NIH fine-tuning 程式以 `pretrained=False` 建立相同 InceptionResNetV2，再呼叫 `model.load_state_dict(torch.load(NIH_CKPT, ...))`（strict 預設為 `True`）。`log_watchdog.txt` 有 folds 0–2 成功保存的紀錄，支持 NIH checkpoint 可按完整 state-dict 對應載入；不等同於原始 timm ImageNet 權重已完成 SHA／layer 稽核。
- 封存 checkpoint 的 SHA256（這些是**訓練產物**，不是原始初始化權重）：
  - `checkpoints/nih_pretrain_best.pth`: `c4cb3041f8dbaf5bdff697aaf2c5b09a09b46bc8eb533c22f977c4626c7fd5d1`
  - `checkpoints/cls_irv2_nih_fold0_best.pth`: `5e0c8bb30f3e9f481f5e23042393afbbcaaa896246190a5a14a20db169438f37`
  - `cls_irv2_fold0_best.pth`: `63124f90585703d2fbe0ec1a9e0188589f4ea1814cd0868ef8f08245001e3d5b`
  - `det_fpnv2_fold0_best.pth`: `d4ccd6f36557b49c5bbb8e8de639333e02fa3c6b8a8ebe86af8f37fe019a921d`
  - `det_r101_fold0_best.pth`: `b0bb55aa8c7163bea41e54a3325afaa1481edee9ed5918ff7a9881661b6a9e97`

**目前結論：** 已找到真正完成的自訂訓練、Validation 指標、Checkpoint 與部分 pretrained 使用證據；上游第一名仍未重現。原始 ImageNet／COCO 權重完整 SHA256 與明確 layer load report 尚未取得；官方 Kaggle Score 也未找到。先前 `log_mega.txt` 的 Kaggle 下載錯誤只適用於那次遠端 run。

## 10. P0：修復 Kaggle 認證、競賽授權與資料下載

**範圍：** 遠端訓練主機 `/home/rstudio/CV-proj` 的 RSNA 資料取得流程。目前**只記錄修復方案，尚未實際修復 Kaggle 權限或下載資料**。不得將資料下載成功與 Training 成功混為一談。

### 10.1 已觀察到的兩個不同錯誤

| 問題 | 既有 Log 證據 | 判讀與優先動作 |
| --- | --- | --- |
| CLI 參數不相容 | `--unzip` 不被接受 | 先確認當前版本 `kaggle competitions download --help`；下載與解壓分開處理，不假設 CLI 支援 `--unzip` |
| API 認證失敗 | `401 Unauthorized` | 檢查執行身份、有效 Credential 與 Kaggle 競賽授權；不能僅憑 401 斷定舊競賽無法存取 |

**401** 通常表示請求認證未通過；即使認證成功，還需要確認目前帳號已在 Kaggle 網頁接受 RSNA 競賽規則，否則可能遇到競賽存取限制。要以實際 API 回應確認，不預設回傳狀態碼必定是 403。

### 10.2 安全且不下載資料的前置檢查

在**與 `mega_autorun.sh` 相同的 Linux 使用者、環境與 HOME** 執行：

```bash
whoami
python -m pip show kaggle
kaggle --version
kaggle competitions download --help
```

只檢查 Credential 是否存在，**不要輸出 Token、密碼或完整憑證檔**：

```bash
python - <<'PY'
import os
from pathlib import Path
print("HOME:", Path.home())
for name in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
    print(name, "configured" if os.environ.get(name) else "not set")
for name in ("access_token", "kaggle.json"):
    path = Path.home() / ".kaggle" / name
    print(name, "exists" if path.is_file() else "missing")
PY
```

上述結果僅代表**存在某個設定**，並不證明 Token 有效。也應確認執行腳本沒有切換成另一個 HOME，並避免在執行紀錄中留下 Secret。

### 10.3 認證修復與競賽授權

1. 由有權限的人在 [Kaggle API 設定](https://www.kaggle.com/settings/api) 建立／更新所需 Credentials，並在 [RSNA 競賽資料頁](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/data) 確認已接受競賽規則。
2. 依**實際 Kaggle CLI 版本**選用官方支援的認證方式，例如新版 `KAGGLE_API_TOKEN`／`~/.kaggle/access_token`，或相容舊版的 `~/.kaggle/kaggle.json`。設定權限為僅擁有者可讀，例如 `chmod 600`；不可將檔案內容加入 Git 或執行 Log。
3. 若需升級 Kaggle CLI，**另建資料下載用的獨立虛擬環境**，不要直接升級現有 PyTorch／CUDA 模型訓練環境。
4. 使用不涉及模型訓練的查詢測試競賽資料可見性：

```bash
kaggle competitions files -c rsna-pneumonia-detection-challenge
```

此命令成功後才開始下載。若仍是 401，先檢查登入身份／Token 有效性；若出現權限或條款錯誤，回到 Kaggle 網頁確認該帳號的競賽權限。**不要求任何人在聊天、Issue 或 README 中提供 Token。**

### 10.4 下載及資料完整性驗證

確認 CLI 與可用磁碟空間後，以其 `--help` 實際支援的參數下載，避免不相容的 `--unzip`：

```bash
mkdir -p ~/rsna-download
kaggle competitions download \
  -c rsna-pneumonia-detection-challenge \
  -p ~/rsna-download
ls -lh ~/rsna-download
```

下載成功後另行驗證壓縮檔可解開、DICOM 與 CSV 檔案存在、檔案數量及內容完整；**不能只檢查 Exit Code 或檔案存在就視為成功**。應保存來源、下載時間、檔案大小及 SHA256。

接著以原作者的 `src/etl/stage_1_patientIds.txt` 作為比對基準（**25,684 個不重複 IDs**），核對原始 DICOM 與 CSV 的 Patient IDs：缺少、額外及不重複 ID 數量。請注意 `0_Stage1Filter.py` **會覆寫標註 CSV**，所以要先保留原始檔再執行。Stage 1 IDs 的比對與 10-Fold Split 查核必須在任何 24 小時 Training 前完成。

### 10.5 Data Acquisition 與 Training 階段隔離

建議將 `mega_autorun.sh` 拆為明確的兩個 Gate（**目前是設計要求，不表示已修改 Script**）：

- **Data Acquisition Gate：** 有效認證 → 競賽檔案可列出 → 下載成功 → 解壓及資料完整性驗證 → Stage 1 IDs／標註驗證。
- **Training Gate：** 只有資料 Gate 全部通過，且 Pretrained Weights／Config／Checkpoint 設定已稽核，才允許啟動 Training；若下載或檢核失敗必須非零退出，禁止後續流程繼續執行。

### 10.6 P0 驗收條件（全部通過才可標記完成）

- [ ] 已核對執行身份、HOME、Kaggle CLI 版本與可用參數。
- [ ] 已驗證 Kaggle Credential 有效、競賽授權成立；沒有洩露 Secret。
- [ ] `kaggle competitions files` 可正確列出 RSNA 競賽檔案。
- [ ] RSNA DICOM、標註資料成功下載且解壓與完整性驗證通過，並有檔案 Manifest／SHA256。
- [ ] Stage 1 Patient IDs 與原作者清單完成集合比較，且差異已解釋；後續 Fold／Annotation 稽核有可重複使用的資料。
- [ ] 資料失敗時 Training 不會誤啟動，且錯誤會記錄並正確停止。

**目前 P0 狀態：未完成。** 此節為操作 Runbook，不構成下載、授權修復或實驗成功的證據。
