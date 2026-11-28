# Assignment 3 – 3D Motion Data Post-Processing

## 1. 프로젝트 개요

MediaPipe BlazePose를 활용하여 Pretty Girl 안무 영상에서 3D 모션 데이터를 추출하고, 데이터의 품질을 개선하기 위한 후처리 방법을 실험하였다.

## 2. 개발 환경

- Python 3.10
- Anaconda
- MediaPipe
- OpenCV
- NumPy
- Pandas
- Viser
- Unity 2022.3.62f3

## 3. 데이터 추출 결과

- 전체 프레임: 903
- 검출 성공 프레임: 895
- 누락 프레임: 8
- 프레임당 랜드마크: 33

## 4. 최종 후처리 과정

원본 모션 데이터 → 이상치 제거 → 선형 보간 → 5프레임 이동 평균 스무딩 → 높이 보정 → 최종 모션 데이터

추가적으로 비정상적인 높이 변화 탐지 및 중앙값 필터 기반 지면 높이 안정화를 실험하였으나, 뚜렷한 개선 효과가 확인되지 않아 최종 후처리에서는 제외하였다.

## 5. Python 코드 실행 순서

프로젝트 최상위 폴더에서 다음 명령어를 실행한다.

```bash
python scripts/p1_create_raw_keypoints.py
python scripts/p1_1_visualize_raw.py
python scripts/p1_2_post_processing.py
python scripts/p1_3_compare_motion.py
python scripts/p1_4_smoothing.py
python scripts/p1_5_evaluate_motion.py
python scripts/p1_6_outlier_interpolation.py
python scripts/p1_7_height_stabilization.py
python scripts/p1_8_final_evaluation.py
```

Viser가 실행되는 스크립트는 시각화 확인 후 Ctrl+C로 종료한다.

추가 높이 보정 실험은 EXPERIMENT_MODE를 1과 2로 각각 설정하여 실행한다.

이미 추출된 NPZ 데이터가 제공되므로 원본 영상 없이도 후처리 실험을 진행할 수 있다. 데이터 추출부터 다시 실행하려면 원본 영상을 data/raw_videos/pretty girl.mp4 경로에 준비해야 한다.

## 6. 최종 실험 결과

| 평가 항목 | 기본 후처리 | 최종 후처리 |
|---|---:|---:|
| 평균 관절 가속도 (m/s²) | 56.09 | 13.56 |
| 뼈 길이 변화량 (cm) | 4.37 | 3.13 |
| 지면 관통 비율 (%) | 0 | 0 |
| 발이 뜨는 비율 (%) | 0 | 0 |
| 정지에 가까운 프레임 비율 (%) | 0 | 1.47 |
| 전체 프레임 수 | 895 | 903 |

## 7. Unity Visualization

최종 후처리 결과인 pretty girl_final.csv 파일을 교수님이 제공하신 BlazePose Scene의 CSV Loader를 활용하여 3D 캐릭터에 적용하였다.

Python에서 생성한 후처리 결과를 유지하기 위해 Unity CSV Loader 내부의 추가 스무딩을 비활성화하였다.

## 8. 최종 결과 파일

- pretty girl_final.npy: 최종 3D 모션 데이터
- pretty girl_final.csv: Unity 시각화용 모션 데이터
- final_evaluation_results.csv: 최종 정량적 평가 결과

## 9. 한계점

순간적인 주저앉음, 보간 구간에서의 모션 정지, 머리 랜드마크 뭉침 등의 문제는 완전히 해결하지 못하였다. 또한 실제 관절 위치의 정답 데이터가 없으므로 정량적 지표의 개선이 모션 추정 정확도의 향상을 직접적으로 증명하지는 않는다.

## 10. 참고 자료

- 교수님 제공 Python Reference Code
- 교수님 제공 Unity Visualization Project
- Google MediaPipe BlazePose
- Pretty Girl Dance Tutorial (원본 영상 출처 추가)