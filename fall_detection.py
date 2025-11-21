import os
import pandas as pd
from ultralytics import YOLO
import cv2
import winsound

# 🔍 掃描所有 train 資料夾
base_path = "C:/FallDetectionProject/runs/detect"
train_dirs = [d for d in os.listdir(base_path) if d.startswith("train") and d.replace("train", "").isdigit()]
if not train_dirs:
    raise FileNotFoundError("❌ 找不到任何 train 資料夾，請確認訓練是否完成")

# 📊 讀取每個 trainX 的 mAP 值
best_model_path = None
best_map50 = -1

for d in train_dirs:
    result_csv = os.path.join(base_path, d, "results.csv")
    model_candidate = os.path.join(base_path, d, "weights", "best.pt")

    if not os.path.exists(model_candidate):
        continue  # 沒有 best.pt 就跳過

    if os.path.exists(result_csv):
        try:
            df = pd.read_csv(result_csv)
            last_row = df.iloc[-1]
            map50 = last_row.get("metrics/mAP_0.5", -1)

            if map50 > best_map50:
                best_map50 = map50
                best_model_path = model_candidate
        except Exception as e:
            print(f"⚠️ 讀取 {d} 的 results.csv 失敗：{e}")
    else:
        print(f"⚠️ {d} 缺少 results.csv，跳過 mAP 評估")

# 🧠 如果沒有 mAP 資料，就選最新的 trainX 資料夾
if not best_model_path:
    print("⚠️ 無法根據 mAP 選擇模型，改用最新的 trainX 資料夾")
    train_dirs.sort(key=lambda x: os.path.getmtime(os.path.join(base_path, x)), reverse=True)
    for d in train_dirs:
        candidate = os.path.join(base_path, d, "weights", "best.pt")
        if os.path.exists(candidate):
            best_model_path = candidate
            best_map50 = 0  # 未知
            break

if not best_model_path or not os.path.exists(best_model_path):
    raise FileNotFoundError("❌ 找不到任何有效的 best.pt 模型")

print(f"✅ 使用最佳模型：{best_model_path}（mAP@0.5 = {best_map50:.3f}）")


# ✅ 載入最佳模型
model = YOLO(best_model_path)

# 🎥 開啟攝影機
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("無法開啟攝影機，請確認設備是否連接")

# 🖼️ 設定視窗大小
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
cv2.namedWindow("Fall Detection", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Fall Detection", width, height)




while True:
    ret, frame = cap.read()
    if not ret:
        print("無法讀取影像")
        break

    results = model(frame)

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label = model.names[cls_id]

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            if label.lower() == "fall" and conf > 0.7:
                winsound.Beep(1000, 500)
                cv2.putText(frame, "FALL DETECTED!", (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

    cv2.imshow("Fall Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
