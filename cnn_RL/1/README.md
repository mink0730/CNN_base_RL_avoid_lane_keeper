# Raspbot QNX C++ 최소 하드웨어 예제

이 자료는 **완성형 자율주행 시작 코드가 아니라 하드웨어 단품 확인용 코드**입니다.
각 예제는 장치 한 가지가 동작하는지만 확인하며, PID·차선 검출·장애물 회피 정책·전체 제어 루프는 포함하지 않습니다.

## 대상

- Raspberry Pi 5
- QNX OS 8.0 / QNX SDP 8.0
- Yahboom Raspbot(원형, Raspbot V2 아님)
- Raspberry Pi Camera Module 3 (Sony IMX708)

검토에 사용한 SDK: `C:\Users\user\qnx800_2`

## 포함 파일

- `examples/motor_min.cpp`: I2C 모터를 저속으로 0.5초 구동한 뒤 정지
- `examples/servo_center_min.cpp`: 카메라 짐벌 S1/S2를 90도로 이동(선택 사항)
- `examples/led_min.cpp`: Raspbot 적색·청색 LED를 각각 1초 점등
- `examples/ultrasonic_min.cpp`: 초음파 거리 1회 측정
- `examples/camera_imx708_min.cpp`: IMX708 프레임 1장 수신 및 형식 출력
- `include/qnx_gpio.hpp`, `src/qnx_gpio.cpp`: LED·초음파 예제에 필요한 최소 QNX GPIO 클라이언트
- `examples/avoid_drive.cpp`: **최종 정책 실차 주행** (차선 주행 + 장애물 회피). 단품 예제와 달리 전체 제어 루프입니다. `make avoid_drive`로 빌드하고, 절차는 `../AVOID_DEPLOY.md`에 있습니다.

## 빌드

Windows 명령 프롬프트에서 실행합니다.

```bat
call C:\Users\user\qnx800_2\qnxsdp-env.bat
cd /d <이 폴더의 경로>
make
```

생성 파일은 `build/aarch64le/`에 있습니다.

## 실행 전 확인

1. Pi 5의 QNX 이미지에 `/dev/i2c1`, `/dev/gpio/msg`가 있어야 합니다.
2. Camera Module 3를 연결한 뒤 Sensor Framework/Camera 서비스가 IMX708 설정으로 시작되어 있어야 합니다.
3. 카메라 1번 커넥터의 기본 Camera API unit은 `3`, 카메라 2번 커넥터는 `4`입니다. 실제 지원 unit은 카메라 예제가 함께 출력합니다.
4. 모터 예제는 **차체를 들어 바퀴가 바닥에 닿지 않은 상태**에서 먼저 실행합니다.
5. `motor_min.cpp`의 좌우 전진 방향 비트는 실차 배선에 맞게 각각 확인합니다.

## 실행

```sh
./motor_min
./servo_center_min
./led_min
./ultrasonic_min
./camera_imx708_min        # 기본 unit 3
./camera_imx708_min 4      # 두 번째 카메라 커넥터인 경우
```

## 핀과 프로토콜

GPIO 번호는 BCM 번호입니다.

| 기능 | 물리 핀 | BCM GPIO |
|---|---:|---:|
| 초음파 Trig | 16 | 23 |
| 초음파 Echo | 18 | 24 |
| 청색 LED | 38 | 20 |
| 적색 LED | 40 | 21 |

Raspbot 제어 보드의 I2C 주소는 `0x16`입니다.

- 모터: `[0x01, L_DIR, L_PWM, R_DIR, R_PWM]`
- 정지: `[0x02, 0x00]`
- 서보: `[0x03, SERVO_ID, ANGLE]`

PWM의 장치 범위는 `0~255`입니다. 모터 예제의 `50`은 하드웨어 최대값이 아니라 최초 실차 확인을 위한 낮은 시험값입니다.

## 검증 범위

- QNX SDP 8.0 aarch64le C++ 교차 컴파일: 확인
- SDK의 `hw/i2c.h`, Camera API 헤더 및 `libcamapi`: 확인
- QNX 공식 Raspberry Pi GPIO 클라이언트 프로토콜과 HC-SR04 샘플: 대조
- 실제 차량 구동 및 IMX708 프레임 수신: 실차에서 최종 확인 필요

## 근거 자료

- QNX SDK의 `source/sf-camera-examples-0.3.0.zip`
- QNX 공식 Raspberry Pi Hardware Component Samples
- QNX Raspberry Pi 5 BSP의 `gpio-rp1`/`rpi_gpio` 인터페이스
- Yahboom Raspbot 하드웨어 제어 자료

