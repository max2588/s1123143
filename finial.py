import cv2
import numpy as np
from ultralytics import YOLO

def check_overlap(box1, box2):
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    if x1 >= x2 + w2 or x1 + w1 <= x2 or y1 >= y2 + h2 or y1 + h1 <= y2:
        return False
    return True

def calculate_iou(box1, box2):
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    ix1, iy1 = max(x1, x2), max(y1, y2)
    ix2, iy2 = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    i_area = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    u_area = (w1 * h1) + (w2 * h2) - i_area
    return i_area / float(u_area) if u_area > 0 else 0

def filter_overlapping_boxes(boxes, iou_threshold=0.3):
    filtered = []
    for box in boxes:
        is_duplicate = False
        for f_box in filtered:
            if calculate_iou(box, f_box) > iou_threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            filtered.append(box)
    return filtered

def is_seat_occupied(seat_box, detected_items):
    for item in detected_items:
        if check_overlap(seat_box, item):
            return True
    return False

def sort_tables_by_depth(tables):
    if not tables: return []
    return sorted(tables, key=lambda t: t[1] + t[3], reverse=True)

# --- 1. 模型載入 ---
print("正在載入系統模型...")
table_model = YOLO('yolov8n.pt') 
custom_model = YOLO('best.pt') 

# 請確保這裡的檔名是你真實的影片檔名
video_path = 'test.mp4' 
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print(f"錯誤：無法開啟影片檔案 {video_path}")
    exit()

print("開始處理影片... (按下 'q' 鍵可隨時退出)")

orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
if orig_w == 0: orig_w = 1920 # 防呆機制

target_w = 800
target_h = int(orig_h * (target_w / orig_w))

# --- 核心處理迴圈 ---
while True:
    ret, frame = cap.read()
    if not ret:
        print("影片播放完畢。")
        break
    
    # 🌟 讓 AI 檢視「原始高畫質」影片，並把 imgsz 拉高到 1280
    table_results = table_model(frame, conf=0.05, imgsz=1280, verbose=False)
    item_results = custom_model(frame, conf=0.15, imgsz=1280, verbose=False) 
    
    detected_items = []  
    detected_tables = []  

    # --- 處理桌子 ---
    for r in table_results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            if cls_id == 60: 
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                w, h = x2 - x1, y2 - y1
                if w > 30 and h > 20: 
                    detected_tables.append((x1, y1, w, h))

    # --- 處理佔位物品 ---
    class_names = {0: "Student", 1: "Pencil", 2: "Backpack", 3: "Jacket"}
    colors = {0: (255, 100, 100), 1: (50, 255, 255), 2: (255, 50, 255), 3: (100, 255, 100)}

    for r in item_results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            if cls_id in class_names:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                w, h = x2 - x1, y2 - y1
                detected_items.append((x1, y1, w, h))
                
                # 畫粗一點的框在原圖上
                color = colors[cls_id]
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 4) 
                cv2.putText(frame, class_names[cls_id], (x1, y1 - 15), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

    # --- 虛擬座位邏輯 ---
    detected_tables = filter_overlapping_boxes(detected_tables, iou_threshold=0.3)
    sorted_tables = sort_tables_by_depth(detected_tables)
    main_tables = sorted_tables[:4] # 只取最近的 4 張桌子

    global_seat_states = []
    seat_id = 0

    for table in main_tables:
        tx, ty, tw, th = table
        cv2.rectangle(frame, (tx, ty), (tx + tw, ty + th), (0, 255, 255), 4)
        
        half_w, half_h = tw // 2, th // 2
        virtual_seats = [
            (tx, ty, half_w, half_h),                 
            (tx + half_w, ty, half_w, half_h),        
            (tx, ty + half_h, half_w, half_h),        
            (tx + half_w, ty + half_h, half_w, half_h)
        ]
        
        for vs in virtual_seats:
            vx, vy, vw, vh = vs
            is_occ = is_seat_occupied(vs, detected_items)
            global_seat_states.append(is_occ)
            
            color = (0, 0, 255) if is_occ else (0, 255, 0)
            cv2.rectangle(frame, (vx, vy), (vx + vw, vy + vh), color, 3)
            cv2.putText(frame, f"ID:{seat_id}", (vx + 5, vy + 35), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
            seat_id += 1

    # 確保儀表板有 16 個狀態
    while len(global_seat_states) < 16:
        global_seat_states.append(False)

    # 🌟 處理完所有畫圖邏輯後，才把圖片縮小顯示！
    display_img = cv2.resize(frame, (target_w, target_h))

    # --- 儀表板繪製 ---
    seat_map_img = np.zeros((target_h, 400, 3), dtype=np.uint8)
    seat_map_img[:] = (20, 20, 20)

    cv2.putText(seat_map_img, "Live Dashboard", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    for i in range(16):
        x = 50 + (i % 4) * 80
        y = 100 + (i // 4) * 80
        color = (0, 0, 255) if global_seat_states[i] else (60, 60, 60)
        cv2.circle(seat_map_img, (x, y), 20, color, -1)
        if not global_seat_states[i]:
            cv2.circle(seat_map_img, (x, y), 20, (150, 150, 150), 2)
        cv2.putText(seat_map_img, f"ID:{i}", (x - 15, y + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

    # 將左邊影片與右邊儀表板合併顯示
    dashboard = np.hstack((display_img, seat_map_img))
    cv2.imshow("Library Surveillance", dashboard)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()