# 極小分類器研究開發提案（暫名 CrumbForge）

日期：2026-12-29
起點：Miles Cranmer 154-byte MNIST 分類器（已實測複現：9,511/10,000 = 95.11%）

## 先講結論

不要做「把 MNIST 再壓短幾 bytes」。紀錄在幾小時內已被推到 147、130 bytes，
這是 code golf 競速，贏了也沒人記得，而且不符合「原創、沒人做過」的偏好。

有價值的是把這次的一次性把戲變成**可重複的研究問題 + 工具**：

> 一個分類器最小可以多小？能不能用搜尋自動為任意小資料集找到這種極小程式？
> 它在什麼條件下會崩（位移、反轉、換資料集），崩的邊界在哪？

## 已跑的先導實驗（2026-12-29，本機實測）

| 實驗 | 結果 | 意義 |
|---|---|---|
| 原版 154B 逐張執行，MNIST test 10,000 | 95.11%，0.57 ms/張 | 宣稱屬實 |
| 同 57 特徵 + softmax（20k train） | 96.29% | 特徵本身上限更高，key 生成損失約 1.2pt |
| 原版 key hill-climbing（train 10k 搜尋） | train 94.87→94.99%，test 95.05% | 原 key 已近 local optimum，硬調字元沒用 |
| 截斷到 40 字元（137B）+ hill-climbing | test 80.02% | 前 40 個特徵不夠；短版靠的是改特徵選擇，不是調 key |
| 截斷到 32 字元（129B）+ hill-climbing | test 66.83% | 同上，naive 搜尋會卡死 |
| 同 57 特徵搬到 Fashion-MNIST | softmax 上限 79.01% | 特徵不通用，換資料集要重新搜尋 |
| FFT magnitude 特徵（100 維，位移不變） | 77.34%，移 3px 仍 76.39% | 抗位移做得到，但準確率代價大 |
| 原版移 1px / 3px / 反轉 | 91.29% / 53.56% / 39.66% | 極小模型對輸入格式極度脆弱 |

三個真缺口：
1. **搜尋方法**：naive hill-climbing 卡 local optimum；需要更好的搜尋（演化、退火、特徵子集選擇一起搜）。
2. **通用性**：特徵是為 MNIST 手工挑的；換 Fashion-MNIST 上限直接掉到 79%。
3. **魯棒性**：bytes 越小越脆弱；bytes–accuracy–robustness 的 Pareto 前緣沒人量過。

## 三個方向

### A. CrumbForge：自動搜尋極小分類器的工具（推薦）
輸入一個小資料集，搜尋引擎輸出一段 <256 bytes、可獨立執行的 Python/C 分類程式。
- 搜尋空間：特徵轉換 DSL（gradient、FFT、pooling、隨機投影、形態學）×
  權重生成器（次方溢位、hash、LCG、sin 偽隨機）× 特徵子集
- 搜尋方法：演化演算法 + 退火，multi-objective（bytes、accuracy、robustness）
- 產出：GitHub 工具 + benchmark 表（MNIST / Fashion / KMNIST / EMNIST / 表格資料）
  + 瀏覽器 demo（手寫數字、即時顯示模型只有幾 bytes）
- 定位：跟 dep-time-machine 同一種打法——別人做一次性展示，你做量測/搜尋儀器

### B. 抗位移極小分類器（學術向）
研究問題：bytes 預算固定時，魯棒性要付多少準確率？
量測 bytes–accuracy–robustness Pareto 前緣，找位移不變的短特徵轉換。
FFT magnitude 基線已量：77% 且幾乎不怕位移。能不能用搜尋找到
「<200B、>90%、移 3px 不崩」的點，是開放問題。

### C. 邊緣應用（VISOR / 微控制器）
把極小分類器放上 Pi Zero / ESP32 做手勢、車牌數字、感測分類。
Demo 效果強，但資料收集成本高，且 VISOR 目前有教授那邊的壓力，不建議現在綁。

推薦 A 為主、B 作為 A 的研究章節（魯棒性是 A 的搜尋目標之一），C 之後再說。

## 研究問題（A+B）

- RQ1：給定 bytes 預算，自動搜尋能達到的 accuracy 上限是多少？跟手工設計差多少？
- RQ2：哪種權重生成器（溢位/hash/LCG/sin）在相同 bytes 下損失最小？
- RQ3：bytes–accuracy–robustness 的 Pareto 前緣長什麼樣？脆弱性是必然還是搜尋不夠好？
- RQ4：搜尋出的特徵轉換能跨資料集遷移多少？

## 方法要點（可信度關鍵）

- 嚴格 train / validation / test 切分：搜尋只看 train+val，test 只在最後量一次。
  原版 154B 的搜尋資料來源未公開，這正是可以打的差異點。
- 每個結果附完整可執行程式 + bytes 計數規則（是否含 import、換行）。
- Baseline 齊全：logistic regression、small MLP、量化模型、手工特徵。
- 魯棒性量測固定套件：位移 ±1/±3px、縮放、反轉、雜訊。

## 兩週計畫

第 1 週（原型）：
- Day 1–2：搜尋引擎骨架（DSL + 演化搜尋），MNIST 上重現 ≥95% / ≤170B
- Day 3–4：Fashion-MNIST + KMNIST 跑通，量跨資料集差距
- Day 5–7：魯棒性目標加入搜尋，畫第一張 Pareto 圖

第 2 週（發布）：
- benchmark 表 + README（圖文 dashboard，同 dep-time-machine 打法）
- 瀏覽器 demo：手寫輸入、即時分類、顯示程式碼與 bytes
- 技術報告初稿（RQ1–RQ4 + 先導實驗數據）
- Show HN / Threads 發布（時機照美國時間排）

## 風險

- 搜尋算力：演化搜尋每代要評估大量候選；特徵快取 + 向量化可解（先導實驗已驗證可行）。
- 新穎性要查證：發表前需查 symbolic regression 分類、tinyML、program synthesis 相關文獻，
  確認定位沒被占（目前只是先導判斷）。
- 不要跟 code golf 紀錄競速：定位是工具與量測，不是紀錄。
