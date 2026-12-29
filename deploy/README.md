# 실차 프로그램 (QNX 8.0, Raspberry Pi 5)

| 파일 | 역할 |
|---|---|
| `app/avoid_drive.cpp` | 카메라 → 전처리 → 정책 → 모터. 초음파는 별도 스레드 또는 `sonar_server`에서 받음 |
| `app/sonar_server.cpp` | HC-SR04를 60 ms마다 측정해 QNX 메시지로 전달 |
| `device_checks/` | 모터, 서보, LED, 초음파, 카메라를 하나씩 확인하는 프로그램 |
| `tests/` | C++ 계산이 파이썬과 같은지 PC에서 확인 |

## 빌드

QNX SDP 8.0과 aarch64용 OpenCV 4가 필요합니다. SDP 환경 스크립트를 실행한 터미널에서 빌드합니다.

```bash
make          # build/aarch64le/avoid_drive, sonar_server
```

```bash
make checks   # 장치 확인 프로그램
```

## 차에 복사할 파일

모두 같은 폴더에 둡니다.

- `build/aarch64le/avoid_drive`, `build/aarch64le/sonar_server`
- `run_avoid.sh`
- `models/avoid.bin` (HSV 모델은 `models/avoid_hsv.bin`)

## 실행

처음에는 `--dry-run`으로 모터를 끄고 로그의 조향값을 확인하세요.

```bash
./run_avoid.sh ccw --dry-run --log run.csv
```

```bash
./run_avoid.sh ccw
```

HSV 모델은 반드시 `--hsv`와 함께 씁니다.

```bash
./run_avoid.sh ccw --policy avoid_hsv.bin --hsv
```

| 옵션 | 내용 |
|---|---|
| `ccw` / `cw` | 위에서 본 주행 방향 |
| `--unit N` | 카메라 번호 (`run_avoid.sh` 기본값 4) |
| `--seconds S` | 주행 시간 (`run_avoid.sh` 기본값 40) |
| `--sonar-range R` | R m보다 먼 물체를 무시, 최대 0.6 (`run_avoid.sh` 기본값 0.5). 트랙 가까이 벽이나 사람이 있으면 줄임 |
| `--forward-bit 0\|1` | 차가 뒤로 가면 바꿈 |
| `--log FILE`, `--save-every N` | CSV 로그, 정책 입력 영상 저장 |

출발 전 1초 동안 정지합니다. Ctrl+C, 제한 시간, 장치 오류, 카메라가 0.25초 이상 멈춘 경우에 모터를 정지합니다.

## PC 테스트

```bash
make test     # g++, OpenCV 4 개발 패키지
```

모델을 새로 학습했다면 내보내기와 테스트 데이터를 함께 갱신합니다. 옵션은 `python3 -m training.export_policy --help`에 있습니다.
