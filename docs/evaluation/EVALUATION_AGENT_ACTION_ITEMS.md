# RSNA 評分一致性：Agent Action Items（按嚴重性排序）

> 2026-12-05 決議：先修正 Evaluation，再使用已完成的 Training / Checkpoints。**禁止未經核准重新訓練。**
> 原任務對應：RSNA-P0-01（統一評分、Benchmark）、P0-02（冠軍 Model 1）、P0-03（Model 2 比較）。

## 已釐清的前提

- FPN v2 **0.4083** 是 Seed 42、Fold 3、Epoch 8 在 **Positive-only Validation** 的本地 **pooled PR-area AP**。只研究 Model 2 病灶定位，不評估 Model 1 有無病灶。
- 冠軍 **0.25475** 是另一個資料集合上完整 Model 1 + Model 2 + Fusion 的 Stage 2 Private Leaderboard **官方分數**；兩個數值目前不能互比。
- 加上 Model 1 後，整體分數不一定降低：它可能增加漏檢，也可能降低陰性誤報。需要同一套 End-to-End 評估證實。
- 既有 Logs 和 Checkpoints 是**可重用成果**；Positive-only Validation 爭議及額外歷史 Hash 補強不阻塞 P0。
- 優先分清楚**模型能力差異**、**樣本分布差異**、**評分公式差異**；不應把重新 Training 當作修正計分器的方法。

## 由嚴重到輕微的 Agent 工作表

| 排名 / 風險 | Action Item | Agent 具體動作 | DoD（可驗收成果） | 狀態 |
| --- | --- | --- | --- | --- |
| **1 / 極高** | **EVAL-01：統一 Kaggle 計分規則** | 逐影像、8 個 IoU（0.40–0.75）、TP/(TP+FP+FN)、一對一匹配、空 GT、空預測、Confidence 排序；與冠軍參考和獨立 Golden Cases 對照 | 可執行 scorer、逐影像案例與差異表、Golden Parity 結果；未通過不得宣稱官方後端完全等價 | **IN_PROGRESS**：已建立 scorer 雛形及 14 個 CPU tests；獨立 Parity 尚缺 |
| **2 / 極高** | **EVAL-02：標準化 Predictions** | 從封存 FPN v2 / R101 載入每張影像 boxes + scores，轉換成統一 patient ID、原圖座標格式；確認 NMS、Threshold、Resize | 可執行 Adapter / CLI、輸入 Schema、Prediction ID 清單、同輸入重跑同分數 | TODO |
| **3 / 極高** | **EVAL-03：DDP 去重及完整評估** | 修正 FPN validation 1,202 unique → 1,208 entries 的 sampler padding；修正 R101 僅 rank 0（約 151 張）的漏評；用預期 ID manifest 驗證完整性 | 全 rank 聚合；影像只計一次；無缺漏／重複／衝突，對應 regression tests | TODO；scorer 層去重／覆蓋測試已通過，原 DDP script 尚未修 |
| **4 / 極高** | **EVAL-04：合法 Benchmark Dataset** | 建立可重算 ID manifest，記錄陽性／陰性／Empty GT；對每個 Checkpoint 核對 Train IDs 與 Eval IDs 無重疊 | 完整 manifest + checksum + 病人去重計數 + Train∩Eval=空集合；無共同未見資料則只列 Diagnostic Only | TODO |
| **5 / 高** | **EVAL-05：重算現有 Checkpoints 分數** | 優先利用現有逐張 Predictions；沒有才 Inference Only。先做 FPN Fold3 E8，再做 R101；同時列 Legacy 與新指標 | 每張 score、Fold/Epoch、Checkpoint、後處理設定；同資料新舊分數差異分析 | TODO |
| **6 / 高** | **FUSION-01：還原冠軍 Fusion** | 正確還原 M1 Score reweighting、Detection Threshold、Ensemble、NMS；不得假設 M1 硬閘門先擋掉全部陰性才跑 Detector | 可重現逐張 M1+M2 最終 Predictions，記錄 False Positive / False Negative | TODO |
| **7 / 高** | **M1-01：重現冠軍 Model 1** | 載入冠軍完整 10-classifier Checkpoints，與我們的 M1 在合法共用資料比較 AUC / F1 等 | Reference Inference 可重現、同資料分類成績、權重與參數紀錄 | TODO |
| **8 / 中高** | **M2-01：比較冠軍與我們的 Model 2** | 在相同合法資料、Scorer 與 Postprocessing 下，比較冠軍 Detector、我們 FPN v2 和 R101 | 分別報告 Standalone Detector 和 End-to-End 評分，不能把冠軍 Private LB 當成單一 Detector 分數 | TODO |
| **9 / 中** | **ABL-01：Model 1 × Model 2 消融** | 固定資料及 Fusion，交換 M1、M2 各做兩兩比較 | 2×2 同資料逐影像 Score、FP/FN、互動效應 | TODO |
| **10 / 低** | **TRACE-01：歷史來源與 Validation 註記** | 需要時補歷史 Git SHA、Input Hash、Checkpoint 選模依據；不得把來源不完整推論成 Checkpoint 壞掉 | Unknown/Inferred/Verified 證據表；不阻擋 EVAL-01～05 | 非阻塞 |

## 給執行 Agent 的立即指令

1. **先完成 EVAL-01。** 以現有 src/rsna_metric.py 為雛形，驗證 IoU Matching、所有空集合邊界情況，與原冠軍 scorer 及可信獨立來源做 Golden Parity。特別確認 **沒有 GT 且沒有 Prediction** 的影像在官方最終平均中應如何計入；雛形採冠軍公開 scorer 的「跳過」做法，尚不能宣稱 Kaggle Backend Verified。
2. **接著 EVAL-02 / EVAL-03。** 把封存實驗原始 Predictions 接入 scorer，修正 DDP 重複／漏評；訓練 Script 和 Checkpoints 不得覆寫。
3. **EVAL-04 是公平比較 Gate。** 每個被比較的 Checkpoint 都必須沒有見過那批評估影像；否則只准標為 Diagnostic，不能聲稱優於冠軍。
4. **EVAL-05 先 Positive-only 再 Mixed。** 第一輪固定原 FPN Positive-only 驗證集，隔離純評分公式的改變；第二輪使用合法 mixed Dataset 評估陰性 FP，以及 M1+M2 的最終成績。舊 0.4083 / 0.2452 必須保留並標 Legacy Metric，不要覆蓋。
5. 每項交付：可執行程式、Test Command 和測試筆數、逐影像結果的位置、資料 ID 計數、Commit SHA、剩餘阻礙；提 REVIEW_READY 供 Reviewer 驗收。沒有完成 Evidence + Code + Tests，不得標 VERIFIED。

## 已有可重用成果（尚未完成驗收）

- src/rsna_metric.py：逐影像 8 thresholds 的 local scorer，含重複 ID 去重、異常衝突及漏評檢查。
- tests/test_rsna_metric.py：14 個 CPU 合成測試已通過。
- 命令：python3 -m unittest discover -s tests -v
- **尚未完成**：官方 Golden Parity、與封存 Predictions／DDP 串接、Benchmark 防洩漏檢查、重新算出的實際新分數。
- **本次沒有執行 Training 或新的 Checkpoint Inference。**

## 參考依據

- [Kaggle 官方 Evaluation](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/overview/evaluation)
- [冠軍公開 mAP_IoU local scorer](https://github.com/i-pan/kaggle-rsna18/blob/2db498fe99615d935aa676f04847d0c562fd8e46/models/RetinaNet/keras_retinanet/utils/evaluate_with_kaggle_metric.py)
- [已完成的 Dataset / Evaluation Audit](../audits/RSNA_DATASET_EVALUATION_AUDIT.md)
- [Model 1 + Model 2 執行 Roadmap](../roadmaps/MODEL1_MODEL2_EXECUTION_ROADMAP.md)
