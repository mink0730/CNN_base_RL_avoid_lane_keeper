# CNN 기반 강화학습 차선 주행 + 장애물 회피 (Raspbot)

Yahboom Raspbot(Raspberry Pi 5, QNX 8.0)이 **카메라 영상과 초음파 센서만으로** 차선을 따라 달리고 앞의 장애물을 피하도록 학습한 프로젝트입니다.

- MuJoCo 시뮬레이터에서 CNN + PPO 정책을 학습합니다.
- 학습한 정책은 C++로 옮겨 QNX 실차에서 돌립니다.

## 개요

| 항목 | 내용 |
|---|---|
| 입력 | 카메라 84×84 컬러 최근 3프레임(84×84×9) + 초음파 값 8개 + 주행 방향 1개 |
| 출력 | 조향 a ∈ [−1, 1] (양수 = 왼쪽) → 좌우 바퀴 PWM `70 ∓ 30a` |
| 정책 구조 | NatureCNN(영상 → 512) + 초음파 MLP(9 → 64 → 64) → 결합 256 → 조향 |
| 학습 | Stable-Baselines3 PPO, 좌우 대칭 손실, 학습 초반에만 교사 제어기 모방(복귀 보조), 600만 스텝 |
| 시뮬레이터 | MuJoCo 3.3.7. 실차에서 잰 모터·카메라·초음파 특성과 도메인 랜덤화를 반영 |
| 주행 규칙 | 반시계(ccw)·시계(cw) 모두 **바깥 차선**을 달리고, 장애물이 있으면 안쪽 차선으로 비켰다가 돌아옵니다 |

### 최종 모델 `avoid_assist_6m` 성능 (시뮬레이터 평가)

| 평가 세트 | 보이는 장애물 | 카메라에서 숨긴 장애물 | 장애물 없음 |
|---|---|---|---|
| nominal (랜덤화 없음) | 26/32 | 15/16 | 16/16 (안쪽 차선 시간 2.0%) |
| randomized (카메라·동역학·초음파 랜덤화) | 23/32 | 13/16 | 16/16 (4.4%) |

- 초음파로 미리 볼 수 있는 장애물(cue 있음)은 nominal과 randomized 모두 14/14 성공입니다.
- 장애물 회피는 **초음파만으로** 판단합니다. 장애물을 카메라 영상에서 지워도 결과가 32/32 같습니다. 카메라는 차선 인식을 맡습니다.
- **한계:** 커브 진입 직후에 있는 장애물은 초음파가 0.35 m 안에서야 보기 때문에 피하지 못하는 경우가 있습니다(cue 없는 장애물 12/18).
- 주행 영상: [`raspbot_avoid/results/demo/assist_6m_final/`](raspbot_avoid/results/demo/assist_6m_final/)

## 폴더 구조

```
raspbot_avoid/                 시뮬레이터 · 강화학습 환경 · 학습 (Python)
├── simulator/                 MuJoCo 장면, 차량 물리, 카메라 모델, 초음파, 장애물
├── rlenv/                     트랙, 관측 전처리, 보상, 도메인 랜덤화, Gym 환경
├── training/                  학습, 평가, 데모 영상, 실차용 내보내기
├── tools/                     보상 검증, 동역학 보정, 장애물 미리보기 등
├── configs/                   환경 설정 (rl_env.json = 차선만, avoid_env*.json = 장애물 회피)
├── tests/                     단위 테스트
├── docs/                      설계·실험 기록 (장애물 회피 경과는 OBSTACLE_AVOIDANCE.md)
├── results/                   평가 결과, 데모 영상
└── runs/avoid_assist_6m/      최종 모델 (model.zip, 평가 결과, 학습 로그)

cnn_RL/                        QNX 8.0 C++ (실차)
├── rl_common/                 추론(헤더 전용), 전처리, 초음파 특징, 정책 가중치 .bin, 검증 테스트
├── 1/examples/avoid_drive.cpp 실차 주행 프로그램 (카메라 + 초음파 + 추론 + 모터)
├── 1/examples/*_min.cpp       장치별 단품 확인 예제 (모터, LED, 초음파, 카메라, 서보)
└── AVOID_DEPLOY.md            QNX 이식 절차와 실차 확인 순서
```

## 사용 방법

### 1. 설치 (PC, Python 3.10)

```bash
cd raspbot_avoid
pip install -r requirements.txt
```

화면 없는 서버에서 렌더링할 때는 `MUJOCO_GL=egl`을 설정합니다.

모든 명령은 `raspbot_avoid/` 폴더에서 모듈 형식으로 실행합니다(`python -m 폴더.파일`).

### 2. 테스트와 시뮬레이터 확인

```bash
python -m unittest discover -s tests -t .                          # 전체 단위 테스트
python -m simulator.sim                                            # 대화형 시뮬레이터
python -m tools.preview_obstacles --config configs/avoid_env.json   # 장애물 배치, 카메라, 초음파 미리보기
```

### 3. 최종 모델 평가

```bash
python -m training.evaluate_avoid runs/avoid_assist_6m/model.zip \
    --config configs/avoid_env_split_dir_assist.json --sets nominal,randomized
```

결과는 모델 옆에 `model.avoid_eval.json`으로 저장됩니다.

### 4. 학습

최종 모델과 같은 설정으로 처음부터 학습합니다(8 workers 기준 몇 시간).

```bash
python -m training.train --config configs/avoid_env_split_dir_assist.json --name <이름> \
    --steps 6000000 --randomize --target-kl 0.03 --lr-schedule linear \
    --assist-coef 1.0 --assist-until 0.6
```

- 결과는 `runs/<이름>/`에 쌓입니다: `model.zip`, `checkpoints/`, `console.txt`, `eval.csv`.
- 정확한 하이퍼파라미터는 [`runs/avoid_assist_6m/args.json`](raspbot_avoid/runs/avoid_assist_6m/args.json)에 있습니다.
- 차선 주행만 학습할 때는 `--config configs/rl_env.json`을 씁니다.

### 5. 실차용으로 내보내기

```bash
python -m training.export_policy runs/avoid_assist_6m/model.zip ../cnn_RL/rl_common/policy_avoid.bin \
    --golden-io ../cnn_RL/rl_common/tests/policy_avoid_io.bin --config configs/avoid_env_split_dir_assist.json
```

- 가중치(`policy_avoid.bin`)와 C++ 비교용 정답 입출력(`policy_avoid_io.bin`)을 만듭니다.
- 저장소에는 최종 모델로 이미 내보낸 파일이 들어 있습니다.

### 6. C++ 추론 확인 (PC)

```bash
cd cnn_RL/rl_common/tests
g++ -std=gnu++17 -O3 -I.. policy_avoid_test.cpp -o policy_avoid_test
./policy_avoid_test ../policy_avoid.bin policy_avoid_io.bin
```

`ALL OK`가 나오면 C++ 추론이 PyTorch와 일치합니다(PC에서 최대 차이 1.3e-6).

### 7. QNX 빌드와 실차 주행

Windows의 QNX SDP 8.0 환경에서 빌드합니다.

```bat
call <QNX SDP 경로>\qnxsdp-env.bat
cd /d <저장소>\cnn_RL\1
make avoid_drive
```

Pi 한 폴더에 `avoid_drive`, `policy_avoid.bin`(+ 확인용 `policy_avoid_test`, `policy_avoid_io.bin`)을 복사해 실행합니다.

```sh
./avoid_drive ccw --dry-run --seconds 20 --save-every 30   # 모터 없이 판단만 기록 (avoid_log.csv)
./avoid_drive ccw --seconds 30                             # 반시계 주행
./avoid_drive cw  --seconds 30                             # 시계 주행
```

| 옵션 | 설명 |
|---|---|
| `ccw` / `cw` | 주행 방향 (필수) |
| `--policy <파일>` | 정책 가중치 (기본 `policy_avoid.bin`) |
| `--unit <n>` | 카메라 unit (기본 3) |
| `--seconds <s>` | 주행 시간 제한 |
| `--dry-run` | 모터를 돌리지 않고 판단만 기록 |
| `--forward-bit 0\|1` | 모터 전진 방향 비트 (기본 1) |
| `--log <파일>` | 프레임별 CSV 로그 (기본 `avoid_log.csv`) |
| `--save-every <N>` | N 프레임마다 정책 입력 화면(84×84) PNG 저장 |
| `--sonar-log <파일>` | 초음파 측정마다 원래 거리와 상태(ok / timeout / short)를 CSV로 기록 |

- 시작하면 1초 정지 후 출발합니다.
- 다음 중 하나라도 생기면 모터가 멈춥니다: Ctrl+C, 시간 제한, 카메라 프레임이 0.25초 끊김, 장치 오류.
- 카메라 뷰파인더는 2304×1296이어야 합니다.

> **처음 실차에서 돌릴 때는 반드시 [`cnn_RL/AVOID_DEPLOY.md`](cnn_RL/AVOID_DEPLOY.md)의 순서를 따르세요.** 바퀴를 띄운 상태에서 전진 방향과 좌우 배선을 먼저 확인해야 합니다. QNX 빌드와 실차 실행은 아직 검증하지 않았습니다.

## 하드웨어

- Yahboom Raspbot (원형), Raspberry Pi 5, QNX OS 8.0
- Raspberry Pi Camera Module 3 (Sony IMX708)
- 초음파 HC-SR04 (GPIO 23 Trig / 24 Echo), 모터 I2C (`/dev/i2c1`)

핀과 프로토콜은 [`cnn_RL/1/README.md`](cnn_RL/1/README.md)에 있습니다.

## 문서

- [`raspbot_avoid/docs/OBSTACLE_AVOIDANCE.md`](raspbot_avoid/docs/OBSTACLE_AVOIDANCE.md): 장애물 회피 실험 경과와 최종 모델 선정 이유
- [`raspbot_avoid/docs/RL_ENVIRONMENT.md`](raspbot_avoid/docs/RL_ENVIRONMENT.md): 강화학습 환경 (관측, 보상, 랜덤화)
- [`raspbot_avoid/docs/DYNAMICS_MODEL.md`](raspbot_avoid/docs/DYNAMICS_MODEL.md), [`CAMERA_NOISE.md`](raspbot_avoid/docs/CAMERA_NOISE.md), [`ULTRASONIC.md`](raspbot_avoid/docs/ULTRASONIC.md): 실차 측정과 시뮬레이터 보정
- [`raspbot_avoid/docs/QNX_DEPLOYMENT.md`](raspbot_avoid/docs/QNX_DEPLOYMENT.md), [`cnn_RL/AVOID_DEPLOY.md`](cnn_RL/AVOID_DEPLOY.md): QNX 이식
