# CNN 기반 강화학습 차선 유지 · 장애물 회피

카메라 1대와 초음파 센서 1개만으로 차선을 지키고, 장애물을 만나면 옆 차선으로 피했다가 원래 차선으로 돌아오는 소형 자율주행차입니다. 정책은 MuJoCo 시뮬레이터에서 PPO로 학습하고, C++ 추론 코드로 옮겨 Raspberry Pi 5(QNX 8.0)에서 실행합니다.

**실차 주행** (2배속)

[![real car](media/real_car.gif)](media/real_car.mp4)

*HSV 입력 모델(`avoid_hsv`)로 주행했습니다. 바깥 차선을 달리다가 서 있는 차를 노란 선 쪽으로 피하고 원래 차선으로 돌아옵니다. [원래 속도 영상 (33초)](media/real_car.mp4)*

**시뮬레이터**

![simulation](media/demo.gif)

*왼쪽부터 전방 카메라, 정책 입력(84×84), 위에서 본 경로. 빨간 점이 장애물입니다.*

## 특징

- **카메라 + 초음파 end-to-end 정책**: 영상 3장과 초음파 값에서 조향값 하나를 바로 출력합니다. 차선 검출이나 경로 계획 단계가 없습니다.
- **초음파로 피하도록 학습**: 학습 장애물의 절반은 카메라에 보이지 않습니다. 정책이 장애물의 겉모습에만 기대지 못하게 합니다.
- **Sim-to-real**: 실차 주행으로 맞춘 동역학, 도메인 랜덤화, 바닥 반사광, 초음파 오차, 추론 지연을 시뮬레이터에 넣었습니다.
- **같은 계산을 실차에서도**: 전처리, 초음파 인코딩, 신경망을 C++17로 다시 구현했습니다. 전처리는 파이썬과 비트 단위로 같고, 신경망 출력 차이는 1e-6 이하입니다.

## 신경망

![network](media/network.png)

| | |
|---|---|
| 입력 | 전처리한 영상 3장 (84×84×9), 초음파 값 8개 + 주행 방향 1개 |
| 출력 | 조향값 −1 ~ +1 → 좌우 바퀴 PWM (기본 70 ± 30) |
| 주기 | 카메라 30 FPS마다 추론 1회, 모터 50 Hz, 초음파 60 ms |
| 학습 | PPO (Stable-Baselines3) + 좌우 대칭 손실 + 복귀 모방 손실 |

보상 함수, 학습 단계, 랜덤화 범위는 [docs/DESIGN.md](docs/DESIGN.md)에 있습니다.

## 시작하기

Python 3.10, Linux 기준입니다. 영상 저장에는 `ffmpeg`가 필요합니다.

```bash
pip install -r requirements.txt
export MUJOCO_GL=egl        # 모니터 없이 렌더링
```

**학습된 모델로 주행 영상 만들기**

```bash
python3 -m training.record_video models/avoid.zip --out demo.mp4 --nominal
```

`--nominal`을 빼면 랜덤 조건으로, `--hidden`을 붙이면 카메라에 보이지 않는 장애물로 주행합니다.

**평가**

```bash
python3 -m training.evaluate models/avoid.zip
```

**학습**

```bash
python3 -m training.train --name my_run --steps 1000000     # 1회 학습 → runs/my_run/
./scripts/train.sh                                          # 배포 모델의 전체 학습 (4단계)
```

**테스트** (파이썬 + C++, OpenCV 개발 패키지 필요)

```bash
./scripts/test.sh
```

## 모델과 성능

| 모델 | 입력 영상 | 설정 |
|---|---|---|
| `models/avoid` | 카메라 색상 (기본) | `configs/avoid.json` |
| `models/avoid_hsv` | HSV로 바닥 · 흰 선 · 노란 선 · 트랙 밖을 칠한 영상 | `configs/avoid_hsv.json` |

`.zip`은 학습용(SB3), `.bin`은 실차용 가중치입니다.

고정된 64개 에피소드(20초, 약 한 바퀴)를 두 조건에서 돌린 결과입니다. 충돌이나 이탈 없이 끝까지 달리고 장애물을 지나가야 성공입니다.

| 조건 | 모델 | 장애물 없음 | 보이는 장애물 | 카메라에 안 보이는 장애물 |
|---|---|---|---|---|
| 기본 | `avoid` | 16/16 | 19/32 | 10/16 |
| 기본 | `avoid_hsv` | 16/16 | 22/32 | 11/16 |
| 랜덤 | `avoid` | 15/16 | 12/32 | 9/16 |
| 랜덤 | `avoid_hsv` | 15/16 | 10/32 | 11/16 |

장애물이 없을 때 차선 중앙 오차(RMS)는 `avoid` 기준 기본 1.8 cm, 랜덤 3.0 cm입니다.

**한계**

- '보이는 장애물' 평가에는 커브 바로 뒤처럼 초음파가 늦게 감지하는 위치도 들어 있습니다. 정책이 회피를 주로 초음파에 의존하므로 이런 장애물에서 충돌이 많습니다.
- 속도는 고정(약 0.33 m/s)이고 조향만 제어합니다.
- 정해진 트랙 하나에서 학습했습니다. 다른 트랙에서는 `simulator/scene.py`와 `rlenv/track.py`를 바꿔 다시 학습해야 합니다.

## 실차 실행

Yahboom Raspbot, Raspberry Pi 5, QNX 8.0, Camera Module 3 NoIR Wide, HC-SR04를 사용합니다. 빌드와 실행 방법은 [deploy/README.md](deploy/README.md)에 있습니다.

```bash
./run_avoid.sh ccw
```

## 구조

```
simulator/   MuJoCo 트랙 · 차량 · 카메라 · 초음파 모델
rlenv/       Gymnasium 환경, 보상, 장애물 배치, 랜덤화
training/    정책 신경망, PPO, 평가, 영상 저장, C++용 내보내기
configs/     환경 설정과 차량 파라미터
models/      학습된 모델
deploy/      실차용 C++ 프로그램 (QNX)과 PC 테스트
tools/       동역학 보정, 실차 카메라 변환
tests/       파이썬 테스트
```
