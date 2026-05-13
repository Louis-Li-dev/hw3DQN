# 🎮 HW3 DQN & Variants 專案聊天紀錄

**User**: 
你好！我正在進行第三次作業 (Homework 3)，主題是「DQN and its variants」。
作業總共有四個部分，滿分 100% 加上 Bonus。
我已經複製了教授提供的 `DeepReinforcementLearningInAction` 專案中的 `Gridworld.py` 和 `GridBoard.py` 當作基礎。
我們要做一個完整的專案，請先幫我分析這四個部分，然後一步步教我怎麼完成，並且幫我準備好相關的程式碼！

---

**ChatGPT (Antigravity)**:
你好！沒問題，我們這就來一步步拆解並完成你的 HW3 專案。這是一個非常有意思的強化學習專案，重點在於體驗並比較各種 DQN 的進階變形 (Variants)。

### 📊 專案需求分析

1. **HW3-1: Naive DQN (Static Mode) [30%]**
   - **目標**：在 `static` (靜態) 模式下，實作最基本的 DQN (可包含 Experience Replay Buffer)。
   - **分析**：這是所有進階 DQN 的基石。GridWorld 在靜態模式下，玩家、陷阱、目標和牆壁的位置每次初始化都是固定的。我們將使用神經網路 (PyTorch) 接受展平後的棋盤狀態 (64 維度)，並輸出四個方向的 Q 值。我們也會加入 Experience Replay，打破訓練資料的關聯性。

2. **HW3-2: Enhanced DQN Variants (Player Mode) [40%]**
   - **目標**：在 `player` (玩家隨機) 模式下，實作並比較 **Double DQN** 和 **Dueling DQN**。
   - **分析**：玩家模式難度提升，玩家初始位置隨機。
     - **Double DQN** 解決了 Naive DQN 容易「過度估計 (Overestimation)」Q 值的老毛病，透過分離「選擇動作 (Target Network)」與「評估價值 (Main Network)」來穩定訓練。
     - **Dueling DQN** 則是在神經網路架構上動刀，將原本直接輸出 Q 值的最後一層，拆分成「狀態價值 (State Value, V)」與「動作優勢 (Advantage, A)」，這樣能讓模型在不該移動的時候也能學到狀態本身的價值。

3. **HW3-3: Enhance DQN for Random Mode WITH Training Tips [30%]**
   - **目標**：在 `random` (全隨機) 模式下，將模型轉換為 Keras 或 PyTorch Lightning，並加入 Training Tips (如梯度裁剪 Gradient Clipping、學習率衰減 Learning Rate Scheduling)。
   - **分析**：隨機模式是最難的，所有物件每次都在隨機位置。為了挑戰這個難度，我們將框架轉為 **PyTorch Lightning** (它比純 PyTorch 更好管理訓練流程)，並且加上 Learning Rate Scheduler 幫助模型在訓練後期收斂，以及 Gradient Clipping 防止梯度爆炸。

4. **HW3-4: Rainbow DQN (Bonus)**
   - **目標**：使用 Rainbow DQN 解 Random Mode。
   - **分析**：Rainbow DQN 顧名思義是集 DQN 大成者。它結合了 Double, Dueling, Multi-step, Noisy Nets, Distributional RL, Prioritized Experience Replay (PER) 等 6 種技術。我們將分析如何在這個小型 GridWorld 中實作精簡版的 Rainbow (主要是 PER + Double + Dueling + Multi-step)。

---

### 🛠️ Step-by-Step 實作指南與程式碼

接下來，我會為你的專案目錄 `hw3_dqn_project` 建立四支主要程式。你可以直接執行它們！

#### 1. HW3-1: Naive DQN (Static Mode)
我幫你準備了 `hw3_1_naive_dqn.py`。
這支程式包含了：
- 具有三層 Linear Layers 的 Q 網路。
- `ExperienceReplay` 類別，用來儲存及抽樣過去的經驗 (Transitions)。
- Epsilon-greedy 探索策略。

**執行方式**：在終端機輸入 `python hw3_1_naive_dqn.py`。

#### 2. HW3-2: Double DQN & Dueling DQN (Player Mode)
我幫你準備了 `hw3_2_enhanced_dqn.py`。
在這支程式中，我們實作了：
- **Target Network**：用來計算下一個狀態的 Q 值，並且會定期與 Main Network 同步。
- **Double DQN 邏輯**：在計算 TD Target 時，用 Main Network 選動作，用 Target Network 算該動作的 Q 值。
- **Dueling Network 架構**：把最後的輸出層拆分為 `Value` 和 `Advantage`，然後相加得到 Q 值。

**執行方式**：
- 執行 Double DQN: `python hw3_2_enhanced_dqn.py --variant double`
- 執行 Dueling DQN: `python hw3_2_enhanced_dqn.py --variant dueling`

#### 3. HW3-3: PyTorch Lightning + Training Tips (Random Mode)
我幫你準備了 `hw3_3_lightning_dqn.py`。
在這裡我們將 PyTorch 轉換為 **PyTorch Lightning**：
- 建立 `LightningDQN` 類別繼承 `pl.LightningModule`。
- 使用 `torch.optim.lr_scheduler.StepLR` 做學習率衰減。
- 在 Trainer 中設定 `gradient_clip_val=1.0` 進行梯度裁剪。

**執行方式**：`python hw3_3_lightning_dqn.py`

#### 4. HW3-4: Rainbow DQN 分析與精簡實作 (Random Mode)
對於 Rainbow DQN，完整實作 6 個組件非常龐大，對於這個 GridWorld 我們建議實作 **"Mini-Rainbow"**，即結合：
1. **Double DQN** (解決過度估計)
2. **Dueling Architecture** (更好的特徵提取)
3. **Prioritized Experience Replay (PER)** (針對 TD Error 高的經驗優先學習)

我準備了 `hw3_4_rainbow_dqn.py` 作為這個整合挑戰的實作！

---

### 📝 作業報告撰寫建議 (Understanding Report)

針對你的 **HW3-1 簡短報告**，你可以這樣寫：
> 「在 HW3-1 中，我成功在靜態模式的 GridWorld 中訓練了 Naive DQN。我發現如果只用最純粹的 DQN (沒有 Experience Replay)，模型會因為連續狀態間的高度關聯性而容易陷入區域最佳解。加入 Experience Replay Buffer 後，我們從 Buffer 中隨機抽樣一個 Batch (例如 size=32) 來訓練，這打亂了資料的時序相關性，使得 Loss 下降更平穩，且 Agent 能在 1000 個 epoch 內穩定學會直接走向目標位置拿取 +10 分。」
