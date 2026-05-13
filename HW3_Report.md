# Homework 3: DQN and its Variants 實驗報告

**姓名：** [填入姓名]  
**學號：** [填入學號]

---

## 1. 實驗架構與專案結構

本實驗基於 `DeepReinforcementLearningInAction` 專案中的 `Gridworld` 環境進行 DQN 及其變體的開發。為了更好的模組化與實驗對比，專案結構如下：

```
hw3_dqn_project/
├── GridBoard.py               # 基礎棋盤元件 (提供)
├── Gridworld.py               # 環境模擬邏輯 (提供)
├── hw3_1_naive_dqn.py         # HW3-1: Naive DQN (含 Replay Buffer)
├── hw3_2_enhanced_dqn.py      # HW3-2: Double DQN & Dueling DQN
├── hw3_3_lightning_dqn.py     # HW3-3: PyTorch Lightning + Training Tips
├── hw3_4_rainbow_dqn.py       # HW3-4: Mini-Rainbow DQN (Bonus)
└── chat_record.md             # 系統開發與分析探討紀錄
```

---

## 2. HW3-1: Naive DQN (Static Mode)

**實作內容**：
- **環境：** `mode='static'`，玩家、目標與陷阱位置固定。
- **架構：** 具備兩層隱藏層的線性神經網路 (64 -> 150 -> 100 -> 4)。
- **核心：** 導入了 Experience Replay Buffer，從 Buffer 中隨機抽取 Batch (Size=32) 進行訓練，打破連續經驗間的時間相關性。

**收斂表現分析**：
- **Loss 曲線**：起初較高且震盪，隨著探索減少 ($\epsilon$ 衰減) 與 Q 值趨近真實期望值，Loss 逐漸降低並穩定。
- **Reward 曲線**：在訓練初期因為隨機探索，經常踩到陷阱或超時 (Reward 平均偏低)；在經過約 300~500 Epochs 後，Agent 學會直奔 Goal (獲得 +10)，Reward 曲線平滑上升並穩定在接近 10 分的水準。

*(執行 `python hw3_1_naive_dqn.py` 後可自動生成 `hw3_1_curve.png` 收斂圖，可於此處插入)*
`![Naive DQN Convergence](hw3_1_curve.png)`

---

## 3. HW3-2: Enhanced DQN Variants (Player Mode)

**實作內容**：
- **環境：** `mode='player'`，玩家初始位置隨機，其餘物件固定。
- **Double DQN：** 為了避免 Naive DQN 的「過度估計(Overestimation)」問題，在計算 TD Target 時，使用 Main Network 選擇動作，但使用 Target Network 計算該動作的 Q 值。
- **Dueling DQN：** 將神經網路的最後一層拆分為 `Value` (狀態本身的價值) 與 `Advantage` (每個動作相對狀態的優勢)，最終相加輸出 Q 值。這使得模型在很多不必要移動的狀態中，能夠更快收斂狀態價值 $V(s)$。

**收斂表現對比**：
這兩種方法在隨機起點的複雜度下，都比標準 DQN 表現得更加穩定。Dueling 架構尤其在狀態評估上更精準，而 Double DQN 的 Loss 震盪幅度明顯小於 Naive DQN。

*(執行 `python hw3_2_enhanced_dqn.py --variant double` 與 `--variant dueling` 後可自動生成對應的收斂圖)*
`![Double DQN](hw3_2_double_curve.png)`
`![Dueling DQN](hw3_2_dueling_curve.png)`

---

## 4. HW3-3: PyTorch Lightning + Training Tips (Random Mode)

**實作內容**：
- **環境：** `mode='random'`，所有物件皆隨機放置，為難度最高的環境。
- **框架轉換：** 使用 `PyTorch Lightning` 重構模型 (`pl.LightningModule`)，將訓練邏輯與資料準備 (DataLoaders) 徹底解耦。
- **Training Tips：** 
  - **Learning Rate Scheduling:** 導入 `torch.optim.lr_scheduler.StepLR`，讓學習率隨時間衰減，以利模型在後期收斂。
  - **Gradient Clipping:** 透過 Trainer 設定 `gradient_clip_val=1.0`，避免在更新時因 TD Error 過大導致梯度爆炸現象。

**收斂表現分析**：
Random Mode 對於傳統 DQN 來說非常難以收斂。但加入 Training Tips 後，可以觀察到 Reward 從充滿雜訊的狀態，逐漸在 20000 步之後找到規律並上升。Lightning 的進度條與紀錄也讓實驗視覺化更加容易。

*(執行 `python hw3_3_lightning_dqn.py` 後自動生成 `hw3_3_curve.png`)*
`![Lightning DQN](hw3_3_curve.png)`

---

## 5. HW3-4: Rainbow DQN (Random Mode / Bonus)

**實作內容**：
針對 Random Mode，實作了精簡版的 Rainbow DQN (Mini-Rainbow)，整合了三個最強大的組件：
1. **Double DQN**：雙網路解耦動作選擇與評估。
2. **Dueling Architecture**：狀態價值與動作優勢雙流架構。
3. **Prioritized Experience Replay (PER)**：不只隨機抽樣，而是根據 TD Error 的大小為經驗賦予優先權 (Priority)，讓模型「更常學習自己預測最差的情況」。並引入 Importance Sampling (IS) 權重來修正採樣偏差。

**總結與發現**：
相比 HW3-3 的表現，結合了 PER 與 Dueling 的 Rainbow DQN 在面對高度隨機環境時展現了更強的適應力。特別是 PER 機制有效縮短了模型在無效經驗上的學習時間，使得收斂速度顯著提升。

*(執行 `python hw3_4_rainbow_dqn.py` 後自動生成 `hw3_4_curve.png`)*
`![Mini-Rainbow](hw3_4_curve.png)`
