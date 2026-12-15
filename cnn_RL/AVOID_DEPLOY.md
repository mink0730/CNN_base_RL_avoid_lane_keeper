# 장애물 회피 정책 QNX 이식 (O-7 최종 모델 → O-8)

차선 주행과 장애물 회피를 하나의 정책(카메라 + 초음파)으로 하는 최종 모델을 Raspberry Pi 5 / QNX 8.0에서 돌리기 위한 파일과 절차입니다.

- **모델:** `raspbot_avoid/runs/avoid_assist_6m/model.zip` (2026-12-14 확정, md5 `da228c6c3d119d6870102c03f5801ec7`)
- **시뮬레이터 성능:** nominal 보이는 장애물 26/32(cue 있는 장애물 14/14), 숨은 장애물 15/16, 빈 도로 16/16(안쪽 차선 2%)
- **회피 방식:** 회피는 초음파만으로 판단합니다. 장애물을 카메라에서 숨겨도 결과가 같습니다. 카메라는 차선 인식을 맡습니다.
- 자세한 경과는 `raspbot_avoid/docs/OBSTACLE_AVOIDANCE.md`에 있습니다.

## 파일

| 파일 | 역할 |
|---|---|
| `rl_common/policy_avoid.bin` | 최종 모델 가중치 (RBPOLv02, 초음파 입력 9개, 7.4 MB) |
| `rl_common/policy_fusion.hpp` | 추론. 초음파 입력 8개(이전 형식)와 9개(방향 입력 포함)를 모두 읽습니다. `sonar_inputs()`로 확인 |
| `rl_common/sonar_features.hpp` | 초음파 측정 → 8개 값 (시뮬레이터 `SonarThread`와 차이 0) |
| `rl_common/camera_nv12.hpp`, `preprocess.hpp` | NV12 2304×1296 → 84×84 → 3프레임 스택 |
| `rl_common/policy_cnn.hpp` | CNN 본체와 조향 → PWM 변환(`SteeringPwm`, 기준 70 ± 30) |
| `rl_common/tests/policy_avoid_test.cpp` + `policy_avoid_io.bin` | 최종 모델을 실제 시뮬레이터 관측 78개로 PyTorch와 비교 |
| `1/examples/avoid_drive.cpp` | **실차 주행 프로그램** (카메라, 초음파, 추론, 모터) |

## 정책 입력 (시뮬레이터와 같아야 하는 것)

- **영상:** 84×84×9, 최근 3프레임. 30 FPS 프레임마다 한 번 추론합니다.
- **초음파 9개:** `d0..d2`(최근 거리 3개, 1 m로 정규화), `v0..v2`(유효 여부), `age`, `seen`, `direction`.
  - 앞의 8개는 `SonarEncoder::encode(프레임 캡처 시각)`이 만듭니다. 캡처 시각까지 **끝난** 측정만 씁니다.
  - `direction`은 반시계(ccw)면 +1, 시계(cw)면 −1입니다. 위에서 본 주행 방향이고, ccw에서는 노란 중앙선과 안쪽 차선이 차의 왼쪽에 있습니다. 차는 항상 **바깥 차선**을 달립니다.
- **출력:** 조향 a ∈ [−1, 1], 양수면 왼쪽입니다. PWM은 왼쪽 = ⌊70 − 30a + 0.5⌋, 오른쪽 = ⌊70 + 30a + 0.5⌋입니다.
- **타이밍:** 초음파는 60 ms마다 측정하고(절대 타이머), 모터는 50 Hz로 가장 최근 행동만 씁니다. 시작할 때 1초 정지한 뒤 첫 프레임으로 스택을 초기화합니다.

## PC에서 확인한 것 (x86-64, 2026-12-14)

| 항목 | 결과 |
|---|---|
| `policy_avoid_test` (실제 관측 78개: ccw 보이는 장애물, cw 숨은 장애물, 빈 도로 + 합성) | 평균 행동 최대 차이 1.3e-6, 잘린 행동 8.3e-7, 특징 1.2e-5. **ALL OK** |
| 방향 입력 뒤집기 | 행동이 최대 2.0 바뀜 (방향 입력을 씀) |
| SB3 `predict(deterministic=True)` = 잘린 평균 | 확인 (내보내기 때 검사) |
| 기존 테스트 (`policy_fusion_golden`, `sonar_golden`, `preprocess_golden`, `policy_golden`) | 모두 통과 |
| 추론 시간 | 1.6 ms (단일 스레드) |
| `avoid_drive.cpp` | QNX API 선언만 흉내 낸 헤더로 문법·타입만 확인 (`-Wall -Wextra -Wpedantic -Werror`). **QNX 빌드와 실행은 아직 안 함** |

## 빌드 (Windows, QNX SDP 8.0)

```bat
call C:\Users\user\qnx800_2\qnxsdp-env.bat
cd /d <cnn_RL\1 경로>
make avoid_drive

cd ..\rl_common\tests
qcc -Vgcc_ntoaarch64le -lang-c++ -std=gnu++17 -O3 -I.. policy_avoid_test.cpp -o policy_avoid_test
```

## Pi에서 순서대로

Pi의 한 폴더에 `avoid_drive`, `policy_avoid.bin`, `policy_avoid_test`, `policy_avoid_io.bin`을 복사합니다.

1. **수치 확인:** `./policy_avoid_test policy_avoid.bin policy_avoid_io.bin`
   - aarch64에서도 `ALL OK`가 나오는지, 추론 시간이 얼마인지 확인합니다. 예상은 4~8 ms입니다.
2. **모터 없이 주행 판단 확인:** 차를 트랙 바깥 차선에 두고 손으로 밀어 봅니다.
   ```sh
   ./avoid_drive ccw --dry-run --seconds 20 --save-every 30 --unit 4   # 카메라가 2번 커넥터면 unit 4
   ```
   - `avoid_log.csv`에는 프레임마다 다음이 남습니다: 캡처 시각, 추론 시간, 초음파 9개 값, 조향, PWM.
   - 확인할 것:
     - 커브에서 조향 부호가 맞는지 (ccw 왼쪽 커브 → a > 0)
     - 장애물 앞 0.3~1 m에서 `d0..d2`가 줄어드는지
     - 장애물 앞에서 a가 안쪽으로 크게 꺾이는지
   - `policy_frame_N.png`(정책이 보는 84×84)가 시뮬레이터 화면과 비슷한지 봅니다.
3. **바퀴를 띄우고 방향 확인:** `./avoid_drive ccw --seconds 5`
   - 두 바퀴가 **앞으로** 도는지 봅니다. 뒤로 돌면 `--forward-bit 0`을 씁니다. `motor_min`에서는 0이 후진이었습니다.
   - 손으로 장애물을 대거나 차를 기울여 조향이 생길 때 왼쪽/오른쪽 바퀴 속도가 맞게 바뀌는지 봅니다. a > 0이면 오른쪽 바퀴가 빨라야 합니다.
4. **트랙 주행:**
   - 처음에는 장애물 없이 `./avoid_drive ccw --seconds 30`, 이어서 `cw`로 달립니다.
   - 그다음 멈춰 있는 모형차를 바깥 차선 직선 구간에 두고 달립니다.
   - Ctrl+C를 누르거나, 시간 제한에 닿거나, 오류가 나면 모터가 멈춥니다.

## 초음파 점검 (2026-12-14 실차 dry-run 후 추가)

첫 dry-run(바깥 차선 직선, 20초)에서 0.05 cm 같은 불가능한 거리가 601프레임 중 46프레임(약 7.7%)에 나왔고, 정책은 그때마다 조향 약 0.6으로 반응했습니다. 두 Echo 신호 알림이 거의 동시에 도착해 생기는 것으로 추정합니다. 그래서 `avoid_drive`는 이제 **2 cm 미만 측정을 버립니다**(측정값 없음으로 처리, HC-SR04 측정 하한). 종료할 때 `sonar: N readings, T timeouts, S dropped below 2 cm`를 출력합니다.

이후 26 cm 앞 물체로 잰 결과, 오류가 **정확히 0.3초마다**(초음파 60 ms와 카메라 33 ms 주기가 겹치는 간격) 생겼습니다. 앞부분은 약 0 cm, 뒷부분은 약 340 cm였습니다. Echo 신호 시각이 약 20 ms 늦게 기록된 것으로, 프레임 처리 시간(약 22 ms)과 같습니다. 그래서 스레드 우선순위를 바꿨습니다.

| 대상 | 이전 | 지금 |
|---|---|---|
| Echo 알림(pulse) | GPIO 서비스 우선순위를 따름 | 23 |
| 초음파 / 모터 스레드 | 22 / 21 | 22 / 21 |
| 제어(영상 처리 + 추론) 스레드 | 20 | 9 (GPIO 서비스보다 낮게; qnxuser로는 서비스 우선순위가 보이지 않아 QNX 기본값 10 아래로 둠) |

`--sonar-log sonar_log.csv`를 주면 측정마다 한 줄(`t_s,raw_cm,status`)을 남깁니다. 차를 세워 두고 각각 10~20초씩 잽니다.

| 시험 | 기대 |
|---|---|
| 앞 1 m 이상 빈 공간 | 대부분 `timeout` 또는 100 cm 넘는 값 |
| 벽(상자) 앞 30 cm, 60 cm | 평균이 실제 거리 ±1 cm, 흔들림(표준편차) 1 cm 안팎 |
| 바깥 차선 직선 가운데, 앞이 빈 트랙 | `short`가 거의 없음, 1 m 안의 `ok`가 없음(바닥 반사 없음) |

```sh
./avoid_drive ccw --dry-run --seconds 15 --unit 4 --sonar-log sonar_log.csv
awk -F, 'NR>1{c[$3]++} $3=="ok"{n++; s+=$2; q+=$2*$2} END{for(k in c) printf "%s %d  ", k, c[k]; if(n) printf "\nok mean %.1f cm, std %.1f cm\n", s/n, sqrt(q/n-(s/n)^2)}' sonar_log.csv
```

## 아직 확인하지 않은 것 (실차에서)

- **전진 방향 비트와 좌우 배선:** 위 3단계에서 확인합니다.
- **카메라 캡처 시각:** 콜백이 불린 시각을 캡처 시각으로 씁니다. 실제 캡처보다 늦으므로, 캡처 직후에 끝난 초음파 측정이 한 번 더 들어갈 수 있습니다(최대 수십 ms 차이). 카메라 지연을 재면 그만큼 빼도록 고칠 수 있습니다.
- **뷰파인더 해상도:** 2304×1296이 아니면 프로그램이 시작하지 않고 종료합니다. 기본값이 다르면 `camera_resolution_probe`로 확인합니다.
- **초음파 실측:** 시뮬레이터 랜덤화 범위가 가정값입니다(빔 각도, 이상값 비율). 로그의 `d0..d2`를 실측과 비교합니다.
- **cue 없는 장애물:** 커브 바로 위 장애물은 초음파가 0.35 m 안에서야 보므로 피하지 못하는 것이 설계 한계입니다. 시험할 때는 직선 구간이나 커브에서 충분히 떨어진 곳에 둡니다.
- **지연:** 학습은 추론 지연 0으로 했습니다. 실측 총 지연이 크면 차선 추종이 나빠질 수 있습니다(`raspbot_avoid/docs/QNX_DEPLOYMENT.md` 4절).

## O-8 모델 실행 옵션 (2026-12-15)
O-8 모델은 HSV 라벨 입력과 0.6 m 초음파로 학습했습니다. 반드시 `--o8`을 붙입니다.

| 옵션 | 뜻 |
|---|---|
| `--o8` | HSV 입력(`rl_common/hsv_segment.hpp`), 초음파 정규화 0.6 m, 0.6 m보다 먼 측정 버림 |
| `--sonar-range R` | `--o8` 뒤에 쓰면 거리 기준을 R m로 바꿈. 0이면 초음파 끔(차선만 확인할 때). 실차에서는 트랙 밖 물체 반향 때문에 0.5를 씀 |
| `--trim T` | 바퀴 조향에 T를 더함(+ = 왼쪽). PWM 한 칸이 0.0333. 정책이 폐루프로 상쇄해서 효과는 작음 |
| `--steer-max M` | 바퀴 조향을 ±M으로 제한. 0.85, 0.75로 시험했지만 커브 쏠림은 줄지 않음 |
| `--steer-scale K`, `--fixed-action A` | 조향 배율, 고정 조향 시험 |

```bash
./avoid_drive ccw --unit 4 --o8 --sonar-range 0.5 --policy policy_avoid_o8_zc.bin --seconds 40 --save-every 15
```
모델 파일은 저장소에 없습니다. 학습과 실차 결과는 `raspbot_avoid/docs/OBSTACLE_AVOIDANCE.md`의 O-8 절에 있습니다.

## 초음파를 별도 프로세스로 (`sonar_server`, QNX 메시지 패싱)
`sonar_server`가 HC-SR04를 60 ms마다 재고, `avoid_drive --sonar-ipc`는 GPIO를 직접 쓰지 않고 서버에서 값을 받아 씁니다. 측정 방식(핀, 주기, 우선순위 22/23)은 기존 `avoid_drive` 안의 초음파 스레드와 같습니다. `--sonar-ipc`를 빼면 예전처럼 직접 잽니다.

```
sonar_server                                  avoid_drive --sonar-ipc
  측정 스레드: 60 ms마다 측정 → 링버퍼           초음파 스레드: MsgSend(마지막 순번)
  메인 스레드: name_attach("raspbot_sonar")  ←→   ← 새 측정값들 (새 값이 없으면 다음 측정까지 응답 보류)
                MsgReceive / MsgReply             → 2 cm·거리 기준 확인 → SonarEncoder
```
- 프로토콜: `1/include/sonar_ipc.hpp` (요청 = 마지막으로 받은 순번, 응답 = 그 뒤 측정값 최대 8개)
- 시각은 CLOCK_MONOTONIC이라 두 프로세스가 같은 시계를 씁니다.
- 서버가 멈추면 `avoid_drive`는 "sonar_server connection lost"로 차를 세웁니다.

```bash
make sonar_server avoid_drive                    # 또는 make all (sonar_server 포함)
./sonar_server --print                           # 값만 확인 (Ctrl+C로 종료)
./sonar_server &                                 # 주행할 때는 백그라운드로
./avoid_drive ccw --unit 4 --o8 --sonar-range 0.5 --sonar-ipc --policy policy_avoid_o8_zc.bin --seconds 40
kill %1                                          # 끝나면 서버 종료
```
PC에서는 문법 확인과 서버 응답 로직 시험만 했습니다. QNX 빌드와 실차 동작은 아직 확인하지 않았습니다.

## 모델을 다시 내보낼 때

```bash
cd raspbot_avoid
python -m training.export_policy runs/avoid_assist_6m/model.zip ../cnn_RL/rl_common/policy_avoid.bin \
    --golden-io ../cnn_RL/rl_common/tests/policy_avoid_io.bin --config configs/avoid_env_split_dir_assist.json
```
