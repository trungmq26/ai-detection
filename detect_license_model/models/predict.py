import cv2
from ultralytics import YOLO
import easyocr
import os
import numpy as np

# ----------------- Cấu hình -----------------

# Tải mô hình YOLO (phát hiện biển số)
model = YOLO("best.pt")

# Khởi tạo EasyOCR Reader
reader = easyocr.Reader(['en'], recog_network='latin_g2')

# ----------------- Hàm Chính -----------------

def visualize_and_recognize(image_path, model, reader):
    print(f"Bắt đầu xử lý: {image_path}")
    
    # 1. Phát hiện đối tượng
    results = model(image_path, verbose=False) 
    # Đọc ảnh gốc bằng OpenCV
    img_cv = cv2.imread(image_path)
    
    if img_cv is None:
        print(f"Lỗi: Không thể đọc tệp ảnh {image_path}")
        return

    # Lấy tên tệp (không có phần mở rộng)
    base_filename = os.path.splitext(os.path.basename(image_path))[0]
    
    # Tạo bản sao của ảnh gốc để vẽ kết quả lên
    img_display = img_cv.copy() 
    
    # Lặp qua các kết quả phát hiện
    for result in results:
        boxes = result.boxes
        
        for i, box in enumerate(boxes):
            # Lấy tọa độ (x1, y1, x2, y2)
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            # Cắt vùng ảnh Biển số (Crop) để nhận dạng (không cần padding)
            license_plate_crop = img_cv[y1:y2, x1:x2]
            
            # 2. Tiền xử lý và Nhận dạng Ký tự (OCR)
            gray_plate = cv2.cvtColor(license_plate_crop, cv2.COLOR_BGR2GRAY)

            recognition_results = reader.readtext(
                gray_plate, 
                allowlist='ABCDEFGHIJKLMNPQRSTUVWXYZ0123456789.-',
                detail=0
            )
            
            # Kết quả nhận dạng cuối cùng
            plate_text = "".join(recognition_results).strip().replace('\n', '').replace(' ', '')
            
            print(f"  Biển số #{i+1} đã nhận dạng: **{plate_text}**")
            
            # 3. Vẽ kết quả lên ảnh gốc (img_display)
            
            # a) Vẽ Bounding Box (Màu xanh lá cây: 0, 255, 0)
            cv2.rectangle(img_display, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # b) Vẽ nền cho văn bản (Màu xanh dương đậm: 255, 0, 0)
            # Thiết lập vị trí văn bản
            text_x = x1
            text_y = y1 - 10 if y1 > 20 else y2 + 30 
            
            (text_w, text_h), _ = cv2.getTextSize(plate_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            
            # Vẽ nền chữ
            cv2.rectangle(img_display, (text_x, text_y - text_h - 5), 
                          (text_x + text_w + 5, text_y + 5), (255, 0, 0), -1)

            # c) Viết thông tin biển số (Màu trắng: 255, 255, 255)
            cv2.putText(img_display, 
                        plate_text, 
                        (text_x, text_y), 
                        cv2.FONT_HERSHEY_SIMPLEX, 
                        0.7, 
                        (255, 255, 255), 
                        2)
            print("-" * 40)


    # 4. Hiển thị ảnh kết quả cuối cùng (có vẽ khung và chữ)
    window_name = f"KetQua_LPR_{base_filename}"
    cv2.imshow(window_name, img_display)
    cv2.waitKey(0) 
    cv2.destroyAllWindows()


# ----------------- Chạy thử -----------------
# Lưu ý: Nếu cv2.imshow gặp lỗi, bạn cần cài lại OpenCV hoặc dùng Matplotlib.
visualize_and_recognize("image2.png", model, reader)