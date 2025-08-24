import os
import math
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model

# ─── 설정 ─────────────────────────────────────────────────
test_dir    = './test'                   # 테스트 이미지 폴더
model_path  = 'final_model.h5'                # 저장된 모델 파일
img_height  = 128                        # 모델 입력 높이
img_width   = 128                        # 모델 입력 너비
class_names = ['chaeunu', 'yoosungchan'] # 클래스 이름 리스트
per_page    = 16                         # 한 페이지에 표시할 이미지 수
cols        = 4                          # 한 페이지 그리드 열 개수

# ─── 모델 로드 ────────────────────────────────────────────
model = load_model(model_path)

# ─── 이미지 파일 목록 수집 ────────────────────────────────
image_files = [
    os.path.join(test_dir, f)
    for f in sorted(os.listdir(test_dir))
    if f.lower().endswith(('.jpg','.jpeg','.png','.bmp','.gif'))
]
num_images = len(image_files)
num_pages  = math.ceil(num_images / per_page)

# ─── 페이지별 시각화 & 즉석 출력 ────────────────────────────
for page in range(num_pages):
    start = page * per_page
    end   = start + per_page
    page_files = image_files[start:end]
    rows = math.ceil(len(page_files) / cols)
    
    plt.figure(figsize=(cols * 3, rows * 3))
    for i, img_path in enumerate(page_files):
        # 이미지 불러와 예측
        img = image.load_img(img_path, target_size=(img_height, img_width))
        x   = image.img_to_array(img) / 255.0
        x   = np.expand_dims(x, axis=0)
        pred= model.predict(x, verbose=0)[0][0]
        label = class_names[int(round(pred))]
        
        # 콘솔에 즉석 출력
        print(f"{os.path.basename(img_path)} → {label} (score={pred})")
        
        # 서브플롯에 렌더링
        plt.subplot(rows, cols, i+1)
        plt.imshow(img)
        plt.title(f"{label}\n({pred:.2f})", fontsize=10)
        plt.axis('off')
    
    plt.tight_layout()
    plt.suptitle(f"Page {page+1} of {num_pages}", fontsize=14, y=1.02)
    plt.show()
    
    if page < num_pages - 1:
        input(">>> 다음 페이지를 보려면 Enter 키를 누르세요...")
