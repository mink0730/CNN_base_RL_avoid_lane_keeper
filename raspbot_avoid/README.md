# Raspbot 장애물 회피 (raspbot_avoid)

`raspbot_sim_v0`(차선 주행 강화학습, Step 1~9)에서 필요한 코드만 옮겨 다시 정리한 폴더다. 이전 폴더와 그 학습 기록(`runs/`, `results/`)은 그대로 보존되어 있다.

## 폴더 구조

| 폴더 | 내용 |
|---|---|
| `simulator/` | **1. 시뮬레이터.** MuJoCo 장면(`sim.py`), 물리 코어(`raspbot_core.py`), 모터·차량 수치, 카메라(렌즈·색·노이즈), 초음파(`ultrasonic.py`), 장애물 슬롯(`obstacles.py`), 대화형 실행·외부 PWM(`control_link.py`, `guided_lap.py`) |
| `rlenv/` | **2. 강화학습 환경.** 트랙(`track.py`), 행동 변환, 실차 타이밍(`control_timing.py`), 관측 전처리, 보상, 도메인 랜덤화, 환경(`lane_env.py`), 병렬 환경, 장애물 배치(`obstacle_course.py`), 초음파 스레드(`sonar_thread.py`) |
| `training/` | **3. 학습·평가·배포.** `train.py`, `evaluate_model.py`, `demo_policy.py`, 기준 제어기·평가 프로토콜(`baselines.py`), 실차용 내보내기(`export_policy.py`, `export_preprocess_golden.py`) |
| `tools/` | **4. 검증·측정 스크립트.** 보상 검증, 처리량 측정, 동역학 보정(테스트가 사용), 카메라 어댑터 기준 구현, 장애물 미리보기 |
| 나머지 | **5.** `configs/`(설정), `assets/`(트랙 이미지), `docs/`(문서), `tests/`(단위 테스트), `results/`, `runs/` |

모든 명령은 이 폴더에서 모듈로 실행한다(`python 파일.py`가 아니라 `python -m 폴더.파일`).

```bash
python -m unittest discover -s tests -t .                     # 전체 테스트
python -m simulator.sim                                       # 대화형 시뮬레이터
python -m tools.preview_obstacles [--config configs/avoid_env.json]   # 장애물 배치·카메라·초음파 미리보기
python -m tools.validate_avoid_reward --variant car_dr         # 정답 제어기로 보상·초음파 조건 검증 (O-4/O-6)
python -m tools.sonar_outlier_stats logs/*.txt --simulate      # 실차 초음파 로그 → 이상값 비율 (O-6)
# 설정: configs/rl_env.json = 차선 주행 기준(장애물·초음파 끔), configs/avoid_env.json = 장애물 회피(rl_env.json을 물려받음)
python -m training.train --name <이름> --steps 2000000 --randomize --target-kl 0.03 --lr-schedule linear
python -m training.train --config configs/avoid_env.json --name <이름> --steps <스텝>   # 장애물 회피 (영상+초음파 정책)
python -m training.evaluate_model runs/<이름>/model.zip
```

## 이전 폴더와의 관계
- 옮긴 코드는 import 경로와 폴더 기준 경로만 바꿨다. 장애물·초음파를 끄면(기본값) 관측, 보상, 카메라 영상, 주행 궤적이 이전 폴더와 비트 단위로 같다.
- 옮기지 않은 것: 일회성 비교 스크립트(`compare_*`, `sensitivity.py`, `validate_action_space.py`)와 그 테스트, 학습 기록과 결과물. 필요하면 `../raspbot_sim_v0`에 있다.
- `docs/`의 차선 주행 문서는 옮겨 온 기록이다. 명령은 새 형식으로 바꿨지만, 안에 나오는 `results/...`, `runs/...` 경로는 이전 폴더 기준이다.

## 진행
장애물 회피 계획과 진행은 [docs/OBSTACLE_AVOIDANCE.md](docs/OBSTACLE_AVOIDANCE.md), 초음파 센서는 [docs/ULTRASONIC.md](docs/ULTRASONIC.md).
