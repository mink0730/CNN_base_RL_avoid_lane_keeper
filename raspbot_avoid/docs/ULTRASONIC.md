# 초음파 센서 (HC-SR04) — `simulator/ultrasonic.py`

장애물 회피의 첫 단계로, 실차 앞 범퍼의 초음파 센서를 MuJoCo에 넣었다. 실차 코드가 받는 값과 같은 형식, 같은 공식으로 출력한다.

## 1. 실차가 받는 데이터 (`cnn_RL/1/examples/ultrasonic_min.cpp`)

| 단계 | 실차 동작 |
|---|---|
| 배선 | Trig = BCM GPIO23(물리 16번 핀), Echo = BCM GPIO24(물리 18번 핀). I2C(0x16) 제어 보드가 아니라 Pi GPIO에 직접 연결 |
| 트리거 | Trig를 10 µs 동안 high. 모듈이 40 kHz 8주기 버스트를 쏜다 |
| 에코 | Echo가 소리 왕복 시간만큼 high. QNX GPIO 이벤트로 상승·하강 에지를 받고 각 시각을 `CLOCK_MONOTONIC`으로 찍는다 |
| 시간 제한 | 에지마다 최대 50 ms 대기. 넘으면 `echo edge timeout` 오류로 종료(숫자 없음) |
| 변환 | `distance_cm = pulse_us × 0.0343 / 2` (음속 343 m/s, 20 °C 가정) |
| 출력 | `Distance: %.2f cm` 한 줄. 1회 측정 |

즉 실차가 얻는 원자료는 **Echo 펄스 폭(µs)** 하나이고, 거리는 위 공식으로 계산한 **cm 실수 1개**다. 측정 실패는 값 없이 타임아웃이다.

## 2. 시뮬레이터 구현

```python
from simulator.raspbot_core import RaspbotSim
from simulator.ultrasonic import Ultrasonic

sim = RaspbotSim(extra_worldbody='<geom type="box" size=".05 .1 .06" pos="0 -.7 .06"/>')  # 장애물 예시
sim.reset()
sonar = Ultrasonic(sim, seed=0)
r = sonar.measure()
print(r.text())          # "Distance: 30.01 cm" 또는 "echo edge timeout" — 실차와 같은 출력
r.distance_cm, r.pulse_us  # 실차 코드가 계산하는 값, Echo high 시간
r.echo, r.true_distance_m, r.geom  # 정답(실차에서는 알 수 없음)
```

측정 과정(실차의 물리를 따라감):
1. **빔:** 센서 사이트 `ultrasonic`의 앞방향(차체 +x) 중심으로 반각 15°의 원뿔. 광선 257개(`mj_multiRay`)로 샘플링하고 차체는 제외한다.
2. **반사 조건:** 초음파는 매끈한 면에서 거울 반사한다. 면의 법선과 광선 사이 각(입사각)이 45° 이하일 때만 되돌아온다. 그래서 낮은 각도로 보이는 바닥·트랙 시트는 잡히지 않고, 크게 기운 벽도 놓친다. 모서리·꼭짓점은 산란체로 보고 반사시킨다.
3. **첫 에코:** 송신기 → 면 → 수신기 경로가 가장 짧은 반사가 이긴다(두 트랜스듀서 간격 2.6 cm 반영).
4. **펄스 폭:** 경로 / 실제 음속(기온 20 °C면 343.4 m/s) + 타이밍 지터(표준편차 10 µs ≈ 0.17 cm).
5. **범위:** 2 cm 미만은 2 cm 값으로 고정(버스트와 에코가 겹치는 맹점). 4 m를 넘거나 반사가 없으면 Echo가 약 38 ms high로 유지되어 **약 652 cm**로 읽힌다. 이 값이 50 ms를 넘도록 설정하면 실차처럼 `echo edge timeout`(None).
6. **변환:** 실차와 같은 `pulse_us × 0.0343 / 2`. 기온이 20 °C와 다르면 실차와 같은 방향으로 오차가 생긴다.

한 번 측정에 0.9~1.7 ms(PC). 측정하는 동안 차는 멈춰 있는 것으로 본다(1 m 왕복 5.8 ms 동안 0.3 m/s면 1.7 mm 이동). 데이터시트 권장 측정 간격(60 ms 이상)은 호출하는 쪽에서 지킨다.

**기존 결과에 주는 영향 없음:** 센서 모형(PCB와 원통 2개)은 질량 0, 충돌 없음이다. 추가 전후 카메라 영상(픽셀 차 0)과 주행 궤적(qpos 차 0)이 완전히 같다. 장애물은 `RaspbotSim(extra_worldbody=...)`로 넣는다(기본값은 빈 문자열이라 기존 장면 그대로).

## 3. 설정 (`configs/vehicle.json`의 `ultrasonic`)

| 키 | 값 | 근거 |
|---|---|---|
| `min_range_m`, `max_range_m` | 0.02, 4.0 | 데이터시트 2–400 cm |
| `trigger_pulse_us`, `echo_timeout_us`, `car_speed_of_sound_cm_per_us` | 10, 50000, 0.0343 | 실차 코드 |
| `echo_start_delay_us_assumed` | 450 | **가정.** 트리거 후 버스트(8주기 200 µs)와 모듈 내부 지연. 측정 완료 시각에만 쓰임 |
| `air_temperature_c` | 20 | 실험실 기온으로 바꿀 것 |
| `position_body_m_assumed` | [0.104, 0, 0.0075] | **가정.** 트랜스듀서 앞면이 차체 대용 박스 앞면보다 1.4 cm 앞, 지면 위 4 cm |
| `transducer_spacing_m_assumed` | 0.026 | **가정.** HC-SR04 일반 치수 |
| `beam_half_angle_deg_assumed` | 15 | **가정.** 데이터시트가 "측정각 15°"(ElecFreaks)와 "30°, 유효 15° 미만"(Cytron)으로 엇갈림 |
| `max_incidence_deg_assumed` | 45 | **가정** |
| `no_echo_pulse_us_assumed` | 38000 | **가정.** 흔한 모듈 동작. 모듈에 따라 다름 |
| `pulse_jitter_us_assumed` | 10 | **가정.** QNX 펄스 전달 지연 |

이전 설정은 `configs/vehicle.pre_ultrasonic.json`에 보존.

## 4. 실차에서 측정해 바꿔야 할 값

`ultrasonic_min`을 반복 실행해 아래를 재면 `_assumed` 값을 실측으로 바꿀 수 있다.
1. **장착 위치:** 앞바퀴 축 중심에서 트랜스듀서 앞면까지 거리, 바닥에서 트랜스듀서 중심 높이(자로 측정). 차체 원점은 앞뒤 바퀴 축 중간, 바퀴 축 높이.
2. **빈 공간 값:** 앞에 아무것도 없는 방향으로 측정. 약 652 cm가 나오면 38 ms 동작, `echo edge timeout`이면 50 ms 넘게 high인 모듈.
3. **잡음:** 벽 앞 30 cm, 100 cm에서 50회씩 측정해 표준편차.
4. **빔 폭:** 벽 대신 지름 2–3 cm 막대를 1 m 앞에 두고 옆으로 옮기며 잡히는 각도.
5. **기운 벽:** 판을 0°, 30°, 45°, 60°로 돌려 가며 에코가 사라지는 각도.

## 참고
- [HC-SR04 데이터시트 (ElecFreaks 판)](https://cse.unl.edu/~jfalkinburg/cse_courses/2019/236/HC-SR04.pdf)
- [HC-SR04 사용 설명서 (Cytron)](https://embedded.fel.cvut.cz/sites/default/files/kurzy/lpe/ultrasonic_hc-sr04/HCSR04_DS_Cytron.pdf)
- [Yahboom HC-SR04 모듈](https://category.yahboom.net/products/yahboom-hc-sr04-ultrasonic-module)
