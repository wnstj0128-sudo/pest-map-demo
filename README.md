# 해충 신고 지도 데모

해충 신고를 분류하고 지도에 표시하는 프로토타입입니다.

1. Python 3.12 환경에서 `pip install -r requirements.txt`로 의존성을 설치합니다.
2. 사용할 수 있는 학습 데이터를 `sample_pest_sns.csv`로 준비합니다. CSV 헤더는 `text,pest_label,location,is_real`입니다.
3. `python haechoong.py`로 모델을 학습한 뒤 `python app_server.py`로 실행합니다.

학습용 원본 데이터, 모델 가중치와 로컬 신고 기록은 제공하지 않습니다.
