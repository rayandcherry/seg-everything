# SAM2 Local Pick — 設計規格

**Date**: 2026-04-28
**Status**: Draft, awaiting review

## 目標

本地 CLI 工具：對單張圖用 SAM2 點擊式 prompt 切割物件，建立 mask collection，導出為「保持原圖解析度」的 alpha PNG。完全本機運行，無雲端依賴、無帳號、無外網請求。

## 非目標 (v1)

- 雲端部署
- 多圖批次處理 / 資料夾模式
- 自動全圖物件偵測 (`SAM2AutomaticMaskGenerator`)：已驗證在水彩/插畫類圖上品質不穩 (108 個碎片 mask 漏掉中型物件)，且 MPS 上 12+ 秒太慢
- Box drag prompt（拉框）
- Undo / Redo 操作歷史
- 純 binary mask PNG 輸出格式
- Cropped 到 bbox 的輸出選項
- 操作 session 保存

## 啟動流程

```
$ python -m sam2_pick path/to/image.png [options]
```

1. CLI 解析參數
2. 載入 SAM2 base_plus checkpoint 到 MPS（Apple Silicon 預設）/ CPU fallback
3. 讀取原圖；保留原解析度（輸出用），同時產生 max 1024 長邊的 resized 版（推理用）
4. `SAM2ImagePredictor.set_image(resized_img)` 預算 image embedding（一次性，~1s）
5. 啟動 FastAPI 在 `localhost:<port>`
6. `webbrowser.open("http://localhost:<port>")` 自動開瀏覽器
7. 等 HTTP 請求；使用者 Ctrl-C 結束 process

## CLI 介面

```
python -m sam2_pick <image_path>
  --port INT          預設 7777；若被占用，遞增找下一個可用 port
  --output PATH       預設 ./sam2_output/，自動建立
  --model {tiny,small,base_plus,large}   預設 base_plus
  --max-side INT      推理 resize 上限長邊 (px)，預設 1024
  --no-browser        不自動打開瀏覽器（給 SSH/headless 場景）
```

退出狀態碼：
- 0: 正常結束
- 1: 圖片讀取失敗 / 模型 checkpoint 不存在 / 其他啟動錯誤

## 元件架構

```
┌─────────────────────────────────────────────┐
│ CLI process (Python)                        │
│  ┌───────────────────────────────────────┐  │
│  │ FastAPI app                           │  │
│  │  - /             → static/index.html  │  │
│  │  - /static/*     → 靜態前端資源        │  │
│  │  - GET  /api/image      → resized PNG │  │
│  │  - POST /api/predict    → mask 候選    │  │
│  │  - POST /api/save       → 寫 PNG       │  │
│  │  - POST /api/copy       → 回 PNG bytes │  │
│  └───────────────────────────────────────┘  │
│  ┌───────────────────────────────────────┐  │
│  │ Inference state (in-memory)           │  │
│  │  - SAM2ImagePredictor                 │  │
│  │  - 原圖 (numpy, 原解析度)              │  │
│  │  - resized 圖 (numpy, ≤1024 長邊)      │  │
│  │  - 已 set_image 過的 embedding         │  │
│  │  - mask_store: id → binary mask       │  │
│  └───────────────────────────────────────┘  │
└─────────────────────────────────────────────┘
        ↑ HTTP (localhost only)
        ↓
┌─────────────────────────────────────────────┐
│ 瀏覽器 (使用者本機)                          │
│  - index.html / main.js / style.css         │
│  - Canvas: 原圖 + mask overlay              │
│  - Sidebar: collection 縮圖列表              │
└─────────────────────────────────────────────┘
```

前端為純 HTML + vanilla JS，無 build step。FastAPI `StaticFiles` 直接 mount `sam2_pick/static/` 目錄。

## UX 流程

### 主畫面布局

```
┌─────────────────────────────────────────┬──────────────┐
│                                         │  Collection  │
│                                         │              │
│        [ 原圖 + 即時 mask 高亮 ]         │  ┌─────┐     │
│                                         │  │ 縮圖 │ ⎘ ⤓ │
│        ★ ← 點擊位置標記                 │  └─────┘     │
│        ─── 半透明色塊 = 當前 mask        │              │
│                                         │  ┌─────┐     │
│                                         │  │ 縮圖 │ ⎘ ⤓ │
│                                         │  └─────┘     │
│                                         │              │
│  [Reset] [◀ 1/3 ▶] [Add ★]               │ [Copy ∪]    │
│                                         │ [Save ∪]    │
└─────────────────────────────────────────┴──────────────┘
```

### 互動模型

| 動作 | 行為 |
|---|---|
| 單擊 | 新選取（取代 currentClicks，呼叫 /api/predict 拿 3 候選） |
| ⇧ Shift + 單擊 | 加正面點到 currentClicks（label=1），重新 /api/predict |
| ⌥ Option + 單擊 | 加負面點到 currentClicks（label=0），重新 /api/predict |
| 1/3 ◀ ▶ 按鈕 | 在 3 候選 mask 之間切換顯示，無需重新請求 |
| Reset 按鈕 | 清空 currentClicks 與 currentMaskCandidates，回無選取 |
| Add ★ 按鈕 | 把當前選定的 mask 加進 collection（產生 id），不清空 currentClicks（讓使用者繼續精修同一物件，再 Add 新版本） |
| 列表項目單擊 | 選中（高亮、顯示在原圖上做預覽） |
| 列表項目 ⌘ + 單擊 | 加入/移除多選 set |
| 列表項目「⎘ Copy」 | 該 mask 的 PNG 寫剪貼簿 |
| 列表項目「⤓ Save」 | 該 mask 的 PNG 寫到 output dir |
| 「Copy ∪」/「Save ∪」 | 多選項聯集後輸出 |

### 視覺呈現

- **點擊位置**：黃星形標記 (★)，正面點為實心，負面點為空心或紅色
- **當前 mask**：半透明色塊（如 rgba(0,200,255,0.55)）+ 白色描邊 1px
- **列表縮圖**：cropped 到 bbox 的去背 PNG, 縮放到 fit ~96px

## 資料模型

### 前端 state（in-memory，無持久化）

```js
{
  imageDisplaySize: {w, h},      // canvas 顯示尺寸（適配視窗）
  inferenceSize:    {w, h},      // 推理用 resized 尺寸 (≤1024)
  originalSize:     {w, h},      // 原圖尺寸（後端記錄；前端輸出時用）
  currentClicks:    [{x, y, label}],   // 座標係於 inferenceSize
  currentCandidates: [             // /api/predict 最近回傳
    {mask_id, score, bbox}, ...    // mask_id 由後端發
  ],
  currentCandidateIdx: 0,          // 0..2
  collection: [{id, source_mask_id, thumbnail_dataurl}, ...],
  selectedCollectionIds: Set<id>,
}
```

座標一律使用 inference 解析度。後端在最後輸出時負責升回原解析度。

### 後端 state

```python
{
  "image_orig": np.ndarray,         # 原解析度 RGB
  "image_resized": np.ndarray,      # ≤1024 長邊 RGB
  "scale_back": float,              # orig / resized 比例（升 mask 用）
  "predictor": SAM2ImagePredictor,  # 已 set_image 過
  "masks": dict[mask_id, np.ndarray]  # 二值 mask（resized 解析度）
}
```

mask_id 為簡單遞增整數字串（"m_0001"...）。

## 後端 API

### `GET /api/image`
回 resized 圖的 PNG bytes（Content-Type: image/png）。前端僅需顯示這個。

### `POST /api/predict`

請求：
```json
{
  "clicks": [{"x": 870, "y": 555, "label": 1}]
}
```
- 座標係於 inference 解析度
- label 1 = 正面點，0 = 負面點
- 至少一個正面點

回應：
```json
{
  "candidates": [
    {"mask_id": "m_0042", "score": 0.92, "bbox": [x, y, w, h]},
    {"mask_id": "m_0043", "score": 0.59, "bbox": [...]},
    {"mask_id": "m_0044", "score": 0.02, "bbox": [...]}
  ]
}
```

每次請求產生 3 個 mask；它們暫存在後端 `masks` dict 中，等使用者後續 `/save` 或 `/copy` 引用 id。

候選 mask 的 binary 資料**不**回傳前端（避免 1MB+ 浪費）。前端僅拿到 id + bbox + score；要顯示時，用 `/api/mask/<id>` 拿 PNG。

### `GET /api/mask/<mask_id>`
回該 mask 的 PNG（resized 解析度，二值黑白），用於前端 canvas overlay 顯示。

### `POST /api/save` 與 `POST /api/copy`

請求：
```json
{
  "mask_ids": ["m_0042"],   // 單一或多 = 聯集
}
```

`/save` 回應：
```json
{
  "path": "./sam2_output/home_mask_001.png",
  "filename": "home_mask_001.png"
}
```

`/copy` 回應：
PNG bytes (Content-Type: image/png)。前端 fetch 後 `navigator.clipboard.write([new ClipboardItem({"image/png": blob})])`。

兩者在後端共用同一段「mask → 升原解析度 → alpha PNG」邏輯。

## 輸出 PNG 格式

- 解析度 = **原圖解析度**（保持原圖大小，**不裁切**）
- 4 通道 RGBA
- mask 內：RGB = 原圖像素，A = 255
- mask 外：RGBA = (0, 0, 0, 0)
- 升 resolution：`cv2.resize(mask, original_size, interpolation=INTER_NEAREST)` 後 `> 0` 二值化
- 多選聯集：邏輯 OR 多個 binary mask 後再做上述輸出

### 檔名規則

`{原圖 basename}_mask_{NNN}.png`，NNN 從 `--output` 目錄已存在的同 basename 檔案找最大編號 + 1。零填充至 3 位數。

例：原圖 `home.png`，第 1 次 save → `sam2_output/home_mask_001.png`。

## 效能與資源

| 項目 | 預算 |
|---|---|
| 模型載入 | ~1s |
| `set_image` 計算 embedding | ~1s（每張圖一次）|
| 啟動到瀏覽器可用 | ≤ 3s |
| 每次點擊（暖機後）| < 100ms |
| 第一次點擊（MPS 暖機）| ~1.5s（一次性） |
| 推理輸入解析度上限 | 長邊 1024 |
| 模型記憶體 | ~600MB (fp32) / ~300MB (fp16) |

環境：`PYTORCH_ENABLE_MPS_FALLBACK=1` 處理 MPS 未支援的 op。

## 錯誤處理

| 情況 | 行為 |
|---|---|
| 圖片路徑不存在 / 格式不支援 | CLI 印錯誤訊息，exit 1 |
| Checkpoint 檔案缺失 | CLI 提示執行 `checkpoints/download_ckpts.sh`，exit 1 |
| Port 被占用 | 自動找下一個可用 port，stderr 提示 |
| 點擊座標超出 inference 範圍 | API 回 400 |
| 引用不存在的 mask_id | API 回 404 |
| MPS OOM | log warning，建議使用 `--model tiny` 或 CPU |
| 瀏覽器關了但 process 還在 | 不偵測，使用者自行 Ctrl-C |

## 模組結構

```
sam2_pick/
  __init__.py
  __main__.py        # CLI entry: argparse → server.run()
  server.py          # FastAPI app, route handlers
  inference.py       # SAM2 wrapper: load, set_image, predict
  output.py          # mask 升解析度、PNG 編碼、檔名遞增
  static/
    index.html
    main.js
    style.css
```

## 手動測試清單

無自動化測試（v1 太小）。發布前手動跑：

1. **冷啟動**：`python -m sam2_pick notebooks/images/cars.jpg` 應 ≤ 3s 內開瀏覽器到 localhost:7777
2. **基本點擊**：點汽車中心 → 看到 mask overlay，候選分數 > 0.7
3. **精修**：⇧ Shift+點同物件邊緣 → mask 擴張；⌥ Option+點不要的區域 → mask 收縮
4. **3 候選切換**：◀ ▶ 切到不同 mask 顯示有變化
5. **Reset**：清空當前點與 mask
6. **Add + Save 單個**：Add → 列表出現縮圖 → Save → `sam2_output/cars_mask_001.png` 存在、解析度等於原圖、PNG alpha 正確
7. **Copy 單個**：⌘V 貼到 Preview 應出現帶透明背景的物件
8. **多選聯集**：Add 兩個物件 → 列表 ⌘-click 多選 → Save ∪ → 一個 PNG 含兩物件
9. **檔名遞增**：連續 Save 應產生 `_001`, `_002`, `_003`，不覆蓋
10. **Port 衝突**：`--port 7777` 兩個 instance → 第二個自動用 7778
11. **錯誤路徑**：`python -m sam2_pick nonexistent.png` → exit 1 + 清楚錯誤訊息

## 開放問題

無。所有設計決策已於 brainstorming 中確認。
