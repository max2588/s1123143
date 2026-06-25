from ultralytics import YOLO
import torch
import traceback

def train_library_model():
    try:
        device = '0' if torch.cuda.is_available() else 'cpu'
        print(f"目前訓練裝置: {device}")

        model = YOLO('yolov8m.pt')

        print("🚀 開始訓練...")
        model.train(
            data='data.yaml',   
            epochs=50,          
            imgsz=640,          
            batch=8,            
            device=device,
            name='library_student_model'
        )
        print("✅ 訓練完成！")
        
    except Exception as e:
        print("❌ 發生錯誤，錯誤訊息如下：")
        traceback.print_exc() # 這行會強制印出錯誤詳細原因

if __name__ == '__main__':
    train_library_model()