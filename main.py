import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
import time

# ─── 설정 ─────────────────────────────────────────────────
model_path = 'final_model.h5'           # 저장된 모델 파일
img_height = 128                        # 모델 입력 높이
img_width = 128                         # 모델 입력 너비
class_names = ['chaeunu', 'yoosungchan'] # 클래스 이름 리스트

# ─── 모델 로드 ────────────────────────────────────────────
print("모델을 로딩 중입니다...")
model = load_model(model_path)
print("모델 로딩 완료!")

# ─── 카메라 초기화 ───────────────────────────────────────
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("카메라를 열 수 없습니다!")
    exit()

print("카메라가 시작되었습니다. 'q'를 누르면 종료됩니다.")

# ─── 실시간 이미지 분류 루프 ─────────────────────────────────
while True:
    ret, frame = cap.read()
    if not ret:
        print("프레임을 읽을 수 없습니다!")
        break
    
    # 전체 프레임을 모델 입력 크기로 리사이즈
    frame_resized = cv2.resize(frame, (img_width, img_height))
    
    # 이미지를 모델 입력 형식으로 변환
    frame_array = image.img_to_array(frame_resized) / 255.0
    frame_array = np.expand_dims(frame_array, axis=0)
    
    # 예측 수행
    prediction = model.predict(frame_array, verbose=0)[0][0]
    predicted_class = class_names[int(round(prediction))]
    confidence = abs(prediction - 0.5) * 2  # 신뢰도 계산
    
    # 결과에 따른 색상 설정
    if predicted_class == 'yoosungchan':
        color = (0, 255, 0)  # 초록색
    else:
        color = (0, 0, 255)  # 빨간색
    
    # 예측 결과 텍스트 표시
    text = f"{predicted_class} ({confidence:.2f})"
    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    
    # 프레임 표시
    cv2.imshow('실시간 이미지 분류', frame)
    
    # 'q' 키를 누르면 종료
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ─── 정리 ────────────────────────────────────────────────
cap.release()
cv2.destroyAllWindows()
print("프로그램이 종료되었습니다.")
