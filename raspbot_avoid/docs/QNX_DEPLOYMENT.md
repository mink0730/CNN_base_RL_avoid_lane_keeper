# 정책의 QNX(Raspberry Pi 5) 적용 검토

결론: **지금 학습 중인 정책 구조는 QNX 8.0 / Pi 5에서 그대로 실행할 수 있다.**

- 외부 추론 라이브러리 없이 표준 C++17 헤더 하나로 추론한다(`cnn_RL/rl_common/policy_cnn.hpp`).
- PyTorch(SB3)와 같은 결과를 내는 것을 이 PC에서 확인했다.
- 남은 것은 Pi 5에서의 실측이다. 빌드 명령과 측정 프로그램을 준비해 두었다.

## 1. 정책 구조와 크기

SB3 PPO `CnnPolicy`(NatureCNN, Mnih et al. 2015, 논문과 같은 계열).

| 층 | 형태 | 출력 | 곱셈-누산 |
|---|---|---|---:|
| 입력 | 84×84×9 uint8 → /255 | | |
| conv1 | 9→32, 8×8, stride 4, ReLU | 20×20×32 | 7.37 M |
| conv2 | 32→64, 4×4, stride 2, ReLU | 9×9×64 | 2.65 M |
| conv3 | 64→64, 3×3, stride 1, ReLU | 7×7×64 | 1.81 M |
| fc | 3136→512, ReLU | 512 | 1.61 M |
| action | 512→1 | 조향 평균 a | 0.0005 M |
| **합계** | | | **약 13.4 M (27 MFLOP)** |

- **배포 대상:** 공유 CNN과 action 층뿐이다. 학습 전용인 value 층과 log_std는 제외한다.
- **크기:** 파라미터 1.69 M개, float32 가중치 6.8 MB.
- **실차 행동:** 결정적 행동(가우시안 평균)을 [−1, 1]로 자른 값이다. SB3 `predict(deterministic=True)`와 같다.

## 2. 배포 경로

```text
학습 PC:  runs/<name>/model.zip --export_policy.py--> policy.bin (6.8 MB)
실차:     카메라 NV12 2304x1296
          -> rl::Nv12PolicyFrame (camera_nv12.hpp, OpenCV)   84x84x3
          -> rl::FrameStack (preprocess.hpp)                  84x84x9
          -> rl::PolicyCNN::act (policy_cnn.hpp)              a in [-1, 1]
          -> rl::SteeringPwm (policy_cnn.hpp)                 정수 PWM (L, R)
          -> I2C [0x01, dir, L, dir, R]
```

| 파일 | 역할 | 의존성 |
|---|---|---|
| `raspbot_sim_v0/export_policy.py` | model.zip → policy.bin. 구조가 다르면 거부 | PyTorch, SB3 (PC) |
| `cnn_RL/rl_common/policy_cnn.hpp` | CNN 추론 + 조향→PWM 변환 | C++17 표준 라이브러리만 |
| `cnn_RL/rl_common/preprocess.hpp` | crop + 5×11 평균 + 프레임 스택 (시뮬레이터와 비트 일치) | C++17 표준 라이브러리만 |
| `cnn_RL/rl_common/camera_nv12.hpp` | NV12 → 84×84 정책 프레임 | OpenCV(이미 `lane_preview.cpp`가 QNX에서 사용) |
| `cnn_RL/rl_common/tests/policy_golden_test.cpp` | PyTorch 기준값과 비교 + 추론 시간 | |
| `cnn_RL/rl_common/tests/pipeline_bench.cpp` | 카메라 어댑터부터 PWM까지 단계별 시간 | OpenCV |

**TFLite나 ONNX Runtime을 쓰지 않은 이유.**
- QNX 이미지와 이 저장소에 추론 런타임이 없다. qnx-ports의 TensorFlow 포트를 쓰려면 별도 빌드와 배포가 필요하다.
- 이 네트워크는 층 5개, 1,350만 곱셈-누산으로 작아서 직접 구현해도 코드가 짧고 검증이 쉽다.
- 실시간 특성이 좋다: 로드 후 메모리 할당이 없고, 단일 스레드에 결정적이며, 매 프레임 같은 시간이 걸린다.
- 네트워크가 커지거나 INT8 양자화가 필요해지면 그때 TFLite 포트를 다시 검토한다.

**구현.** 활성값을 channel-last로 두고 가중치를 로드할 때 (K, K, IC, OC)로 재배열한다. 그래서 가장 안쪽 루프가 연속된 출력 채널을 돌고, 컴파일러가 NEON으로 자동 벡터화한다. fc 가중치는 PyTorch의 (C, H, W) flatten 순서를 HWC 순서로 바꿔 저장한다.

## 3. 검증 (이 PC, x86-64)

`policy_golden_test` (g++ -std=c++17 -O3 -Wall -Wextra -Werror):

| 항목 | 결과 |
|---|---|
| 조향 평균, 4개 입력(렌더 2, 랜덤 1, 포화 1) | PyTorch와 최대 차이 1.3e-7 |
| 512개 특징 | 최대 차이 5.7e-6 |
| 조향→PWM 8가지(범위 밖, 반올림 경계 포함) | Python `ActionMapping`과 완전히 같음 |
| 추론 시간(단일 스레드) | 약 2.0 ms (학습이 동시에 돌아 부하가 있는 상태) |

`preprocess_golden_test`는 `preprocess_crop` 분리 후에도 비트 단위로 같다.

## 4. 지연 예산과 발견한 문제

Step 3 결론: 촬영부터 모터 쓰기까지 총 지연이 약 50 ms를 넘으면 차선 추종이 급격히 나빠진다. 카메라는 30 FPS라 프레임 간격이 33 ms다.

**카메라 어댑터가 가장 비싸다.** 정의된 경로(NV12 → RGB 2304×1296 → INTER_AREA 2.4배 축소 → 960×540)는 단일 코어에서 축소만 약 9 ms였다(학습이 없는 조건). 추론(2 ms)보다 훨씬 크다. 그래서 결과가 거의 같은 빠른 경로를 만들었다(`camera_nv12.hpp`, Python `camera_adapter.nv12_to_policy_frame`):

1. **필요한 행만 변환한다.** 센서 행 [288, 1296)만 변환한다. 960×540의 행 [120, 540)에 정확히 대응하므로(2.4 × 120 = 288) 세로 방향 결과는 동일하다.
2. **축소를 둘로 나눈다.** 2.4배 면적 축소를 정확한 2배 면적 평균(OpenCV의 빠른 정수 경로)과 1.2배 면적 축소로 바꾼다.

| 경로 | 시간(이 PC, 단일 스레드)* | 정책 입력 차이 |
|---|---:|---|
| 정의된 경로 | 8.5 ms | 기준 |
| 행만 변환 | 약 7 ms | 0 (동일) |
| **빠른 경로(행 + 2배 + 1.2배)** | **약 4 ms** | 최대 1 DN, 평균 0.2 DN |

\* 학습이 없을 때 측정한 Python 비율을 C++ 측정으로 확인했다. 학습 중 측정(`pipeline_bench`)에서는 정의된 경로 17.1 ms, 빠른 경로 7.9 ms, 전체 9.9 ms였다.

1 DN 차이는 센서 노이즈(약 0.6 DN)와 색 랜덤화 범위보다 작으므로 학습된 정책에는 영향이 없다. 시뮬레이터는 960×540을 직접 렌더링하므로 시뮬레이터 쪽은 바뀌지 않는다.

**Pi 5 예상치 (실측 전 추정).** Cortex-A76 한 코어는 이 PC의 Zen 4 코어보다 이런 작업에서 약 2~4배 느리다고 본다.

| 단계 | 예상 |
|---|---:|
| 카메라 어댑터(빠른 경로) | 8~16 ms |
| 정책 CNN | 4~8 ms |
| 프레임 스택, PWM | < 0.1 ms |
| **합계** | **약 12~24 ms** |

여기에 카메라 자체 지연(노출, ISP, 전달)과 50 Hz 모터 쓰기 대기(0~20 ms)가 더해진다. 정의된 경로를 쓰면 어댑터만 20~35 ms가 되어 예산을 넘을 수 있었다. 빠른 경로가 필요한 이유다.

## 5. 실차에서 확인할 것 (순서대로)

1. **빌드.** QNX SDP 8.0 환경을 불러온 명령 프롬프트에서 아래를 실행한다. `lane_preview.cpp`와 같은 OpenCV 라이브러리를 쓴다.
   ```bat
   cd cnn_RL\rl_common\tests
   qcc -Vgcc_ntoaarch64le -lang-c++ -std=gnu++17 -O3 -I.. policy_golden_test.cpp -o policy_golden_test
   qcc -Vgcc_ntoaarch64le -lang-c++ -std=gnu++17 -O3 -I.. -I%QNX_TARGET%/usr/include/opencv4 pipeline_bench.cpp -o pipeline_bench -lopencv_imgproc -lopencv_core
   ```
2. **Pi에서 실행.** 두 실행 파일과 `policy_golden_weights.bin`, `policy_golden_io.bin`을 같은 폴더에 복사한다.
   - `./policy_golden_test`: aarch64에서도 수치가 일치하는지, 추론 시간이 얼마인지 확인한다.
   - `./pipeline_bench`: 카메라 어댑터부터 PWM까지 단계별 시간과 p99를 확인한다.
3. **카메라 지연.** `camera_imx708_min`의 프레임 타임스탬프와 수신 시각 차이로 잰다. 측정값을 `configs/rl_env.json`의 `inference_latency_s` 추정에 반영하고 Step 9 랜덤화 범위를 정한다.
4. **예산을 넘을 때의 대안**(효과가 큰 순서):
   - 카메라 API에서 전체 화각을 유지한 채 ISP 축소 해상도(예: 1152×648)를 받을 수 있는지 확인한다. 가능하면 어댑터 비용이 거의 없어진다.
     - Pi에서 `cnn_RL/1`의 `make` 후 `./camera_resolution_probe`를 실행한다(차를 세워 둔 채로). 지원 해상도 목록과 요청 해상도별 실제 크기, FPS를 출력하고 `/tmp/probe_WxH.bmp`를 저장한다.
     - BMP를 PC로 가져와 `python compare_camera_fov.py probe_2304x1296.bmp probe_1152x648.bmp probe_960x540.bmp`를 실행한다. 전체 화각을 축소한 것인지 잘라낸 것인지 판정한다(합성 영상으로 검증: 축소 → scale 1.00, 2/3 크롭 → scale 0.67).
     - 잘라낸 영상(crop)은 쓰면 안 된다. 정책은 102×67° 전체 화각으로 학습된다.
     - 프로브는 QNX 헤더 없이 작성했다. 컴파일 오류가 나면 SDK의 `camera/camera_api.h`에서 함수 이름을 확인한다.
   - 어댑터를 별도 스레드나 코어로 분리해 파이프라인화한다(처리량은 늘지만 지연은 그대로다).
   - OpenCV 멀티스레드(Pi 5는 4코어)를 쓴다.
5. **실차 제어 루프의 요구사항**(시뮬레이터와 같게 맞출 것):
   - 시작할 때 1초 정지한 뒤 `FrameStack::reset(첫 프레임)`을 호출한다.
   - 프레임마다 한 번 추론한다.
   - 50 Hz 모터 쓰기에서는 가장 최근 행동만 쓴다.
   - 정지 명령은 `[0x02, 0x00]`이다.
   - 추론 스레드는 실시간 우선순위로 둔다.

## 6. 배포 절차 (학습 후)

```bash
python -m training.export_policy runs/<name>/model.zip ../cnn_RL/rl_common/policy.bin
```

`policy.bin`을 실행 파일과 함께 Pi로 복사한다. 실차 코드는 `rl::PolicyCNN::load("policy.bin")`가 실패하면 모터를 정지 상태로 두고 종료해야 한다.
