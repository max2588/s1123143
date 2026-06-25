# Smart Library Occupancy Detection System

本專案旨在利用電腦視覺技術，即時偵測圖書館座位佔用狀態，解決佔位問題。

## 系統架構
本系統採用 **雙模型協同運作 (Dual-Model Architecture)**：
1. **YOLOv8n (官方模型)**：負責動態偵測圖書館內的座位區域。
2. **客製化 YOLOv8m (自訓練模型)**：負責精準識別 4 種佔位物件：`student` (學生), `pencil` (鉛筆), `backpack` (書包), `jacket` (外套)。

## 安裝環境
確保已安裝 Python 3.12+，並安裝依賴：
```bash
pip install ultralytics opencv-python numpy

使用方式
將訓練好的 best.pt 權重檔放置於專案根目錄。

執行主程式：python finial.py 