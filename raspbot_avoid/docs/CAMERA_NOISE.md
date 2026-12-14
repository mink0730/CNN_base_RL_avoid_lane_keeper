# 카메라 노이즈

기본 실행(`python -m simulator.sim --camera`)부터 기존 붉은색/푸른색 변화에 센서 노이즈가 추가된다. 카메라 색상·노출 효과와 센서 노이즈는 시뮬레이션 기능으로 유지한다.

파이프라인은 `MuJoCo RGB → 기존 색/노출 변화 → camera_noise.py → 화면 표시 / PNG 저장 / 외부 카메라 출력`이다. 한 프레임에 한 번만 노이즈를 생성하므로 각 출력은 동일한 노이즈 프레임을 사용한다. 외부 클라이언트로 전송할 때는 기존 JPEG 압축(품질 65)이 추가된다.

픽셀 밝기에 따른 shot noise의 가우시안 근사와 read noise를 합성한다. 픽셀·RGB 채널·프레임마다 독립적으로 생성하며, 기존 가상 조명 주기의 어두운 구간에서는 잡음 표준편차가 최대 2배가 된다. 기본 강도 1.3에서 중간 회색의 표준편차는 밝을 때 약 3.8/255, 어두울 때 약 7.6/255다. 결과는 0~255 RGB uint8이며 원본 배열은 수정하지 않는다.

현재 렌더링 카메라는 차체 기준 높이 0.076m, 하향각 31.34°를 사용한다(`configs/vehicle.json`). 영상 분석용 BEV 변환은 제거했다.

실제 센서의 RAW 데이터나 잡음 측정에 맞춘 보정 모델은 아니다. 현재 값은 영상 처리 개발을 위한 시작값이며, 실물 정지 영상의 프레임 간 변동을 측정해 추후 조정해야 한다. 렌즈 흐림, 모션 블러, 고정 불량 픽셀은 이번 범위에 포함하지 않았다.

```bash
# 기본 색 변화 + 기본 노이즈
python -m simulator.sim --camera
# 노이즈 강도(0~3), 재현 가능한 시퀀스
python -m simulator.sim --camera --noise-strength 1.5 --noise-seed 42
# 기존 색 변화만 적용
python -m simulator.sim --camera --camera-noise off
# 색 변화 없이 노이즈만 적용
python -m simulator.sim --camera --color-strength 0
# 모든 카메라 효과를 끈 원본 영상
python -m simulator.sim --camera --camera-effects off
# 차량을 제어하지 않고 최종 프레임 저장
python -m simulator.sim --headless --seconds 1 --noise-seed 42 --camera-image results/noisy.png --output results/noise_preview.csv
```

`--noise-strength 0`도 노이즈를 끈다. `--camera-effects off`는 전체 효과의 마스터 스위치다. 기존 `--color-strength 0`은 이제 색/노출 변화만 끄므로 완전한 원본을 원하면 마스터 스위치를 사용한다. 같은 시드는 같은 프레임 크기와 호출 순서에서 같은 노이즈 시퀀스를 생성한다.

```bash
python -m unittest discover -s tests -p test_camera_noise.py -v
```
