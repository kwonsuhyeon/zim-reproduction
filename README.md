# ZIM 재현 실험

지능형영상시스템 기말 발표용으로 아래 논문의 공개 코드와 가중치를 직접 실행한 기록이다.
이 저장소에는 실행 스크립트, 실행 로그, 출력 이미지만 있다. 모델 코드와 가중치는 원 저자의 것이며 여기에 포함하지 않았다.

## 원 논문과 출처

- 논문: Beomyoung Kim, Chanyong Shin, Joonhyun Jeong, Hyungsik Jung, Se-Yun Lee, Sewhan Chun, Dong-Hyun Hwang, Joonsang Yu. **ZIM: Zero-Shot Image Matting for Anything.** ICCV 2025 (Highlight). [arXiv:2411.00626](https://arxiv.org/abs/2411.00626)
- 공식 코드: <https://github.com/naver-ai/ZIM> (커밋 `392e613c8a3d395ce4dda3b51edb6dabc1fd0004`, CC BY-NC 4.0)
- ZIM 가중치: <https://huggingface.co/naver-iv/zim-anything-vitb> (`zim_vit_b_2043`)
- 비교 대상: Segment Anything (Kirillov et al., ICCV 2023), <https://github.com/facebookresearch/segment-anything>, 가중치 `sam_vit_b_01ec64.pth`
- `outputs/`의 `example1_*` 이미지는 ZIM 저장소의 `demo/examples/examples_example1.jpg`를 입력으로 만든 것이다.

```bibtex
@InProceedings{Kim_2025_ICCV,
  author    = {Kim, Beomyoung and Shin, Chanyong and Jeong, Joonhyun and Jung, Hyungsik and Lee, Se-Yun and Chun, Sewhan and Hwang, Dong-Hyun and Yu, Joonsang},
  title     = {ZIM: Zero-Shot Image Matting for Anything},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year      = {2025}
}
```

## 실행 환경

| 항목 | 값 |
|---|---|
| OS | Windows 11 (10.0.26200) |
| CPU | Intel 12세대 (논리 코어 16개), 메모리 15.7 GB |
| GPU | 없음 (Intel Iris Xe 내장 그래픽, CUDA 미사용) |
| Python | 3.9.10 |
| PyTorch | 2.8.0+cpu |
| onnxruntime | 1.19.2 (CPUExecutionProvider) |

전체 패키지 목록은 [`logs/environment.txt`](logs/environment.txt)에 있다.

## 설치하면서 고친 점

1. ZIM의 `requirements.txt`는 `onnxruntime-gpu==1.17.0`을 고정한다. GPU가 없는 환경이라 CPU용 `onnxruntime`으로 바꿔 설치했다.
2. ZIM의 `script/amg.py`와 `script/evaluation.py`는 `.cuda()`를 직접 호출해 CPU에서 실행되지 않는다. `ZimPredictor`를 직접 호출하는 `run_compare.py`를 따로 작성했다.
3. ZIM README에 Python·PyTorch 버전이 적혀 있지 않아 위 표의 버전으로 맞췄다.

## 실행 방법

```bash
# 1) ZIM 공식 코드를 이 저장소 옆에 내려받기
git clone https://github.com/naver-ai/ZIM.git ../ZIM

# 2) 의존성 설치 (CPU 기준)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install onnxruntime onnx opencv-python easydict huggingface_hub matplotlib tqdm \
    git+https://github.com/facebookresearch/segment-anything.git

# 3) 가중치 내려받기 (기본 위치: ~/.cache/zim_weights, ZIM_WEIGHTS_DIR 로 변경 가능)
python download_weights.py

# 4) 실행 환경 기록
python collect_env.py

# 5) SAM과 ZIM 비교 실행
python run_compare.py --image ../ZIM/demo/examples/examples_example1.jpg \
    --box 80 190 400 560 --zoom 280 250 400 370 --name example1_tree_box
```

ZIM 코드 위치는 `ZIM_REPO_DIR`, 가중치 위치는 `ZIM_WEIGHTS_DIR` 환경변수로 바꿀 수 있다.

## 파일 구성

| 경로 | 내용 |
|---|---|
| `run_compare.py` | 같은 이미지와 프롬프트로 SAM 마스크와 ZIM 매트를 뽑고, `C = αF + (1−α)B`로 새 배경에 합성해 비교 그림을 저장 |
| `eval_micromat.py` | MicroMat-3K 평가 (CPU용, 샘플마다 CSV에 저장하고 이어서 실행) |
| `analyze_subset.py` | 샘플별 CSV로 평균의 95% 신뢰구간을 구하고 논문 값과 비교 |
| `download_weights.py` | ZIM(ViT-B)과 SAM(ViT-B) 가중치 내려받기 |
| `box_sweep.py`, `box_sweep_tiles.py` | 박스 크기를 단계적으로 넓히며 ZIM 매트 변화 확인 |
| `collect_env.py` | 실행 환경을 `logs/environment.txt`에 기록 |
| `logs/` | 실행마다 `<날짜_시각>_<이름>.log` 생성 (명령어, ZIM 커밋, 환경, 프롬프트, 소요 시간, 출력값 통계) |
| `outputs/` | 프롬프트 표시 이미지, SAM 마스크, ZIM 매트, 합성 결과, 비교 그림 |

## 실행 결과

### 1. 논문 저장소 예제 이미지, 박스 프롬프트

![example1](outputs/example1_tree_box_panel.png)

로그: [`logs/20261202_125021_example1_tree_box.log`](logs/20261202_125021_example1_tree_box.log)

| 항목 | SAM (ViT-B) | ZIM (ViT-B) |
|---|---|---|
| 출력 | 이진 마스크 | 알파 매트 |
| 0.05~0.95 사이 값을 갖는 픽셀 | 0.000% | 8.503% |
| 전경 면적 | 17.03% | 12.74% |
| 인코더 시간 (CPU) | 74.76 s | 31.22 s |
| 디코더 시간 (CPU) | 0.645 s | 3.756 s |

SAM 마스크는 나뭇잎 사이의 배경(건물)까지 전경으로 묶어, 새 배경에 합성하면 파란 건물이 함께 따라온다. ZIM 매트는 잎과 가지 사이의 틈을 분리해 합성 결과에 원래 배경이 거의 남지 않는다.

### 2. 직접 찍은 사진 (하트 모양 은행나무), 점 프롬프트

입력은 직접 찍은 사진에서 나무 부분만 잘라 1300×1080으로 줄인 `inputs/heart_tree_crop.jpg`이다. 전경 점 3개와 배경 점 2개를 주었다.

![heart_tree_point](outputs/heart_tree_point_panel.png)

로그: [`logs/20261202_132037_heart_tree_point.log`](logs/20261202_132037_heart_tree_point.log)

| 항목 | SAM (ViT-B) | ZIM (ViT-B) |
|---|---|---|
| 0.05~0.95 사이 값을 갖는 픽셀 | 0.000% | 5.497% |
| 전경 면적 | 64.78% | 62.93% |

SAM은 가장자리 잎 사이의 하늘을 전경으로 묶어 합성 결과에 흰 하늘 조각이 남는다. ZIM은 잎 사이 틈을 분리한다.

### 3. 같은 사진, 박스 프롬프트 (잘 안 된 사례)

박스를 이미지 거의 전체(40, 20, 1290, 1075)로 주었다.

![heart_tree_box](outputs/heart_tree_box_panel.png)

로그: [`logs/20261202_131817_heart_tree_box.log`](logs/20261202_131817_heart_tree_box.log)

ZIM 매트에서 0.05~0.95 사이 값을 갖는 픽셀이 87.911%였다. 하늘 영역이 0으로 떨어지지 않고 반투명하게 남아 합성 결과가 뿌옇게 번졌다.

### 4. 박스를 바꿔 다시 실행 (실패 원인 확인)

3번의 실패가 사진 때문인지 박스 때문인지 가리려고 같은 이미지에서 박스만 바꿔 다시 실행했다.

| 실행 | 입력 | 박스 | 박스가 이미지에서 차지하는 비율 | ZIM 0.05~0.95 픽셀 |
|---|---|---|---|---|
| 3번 (실패) | `heart_tree_crop.jpg` (1300×1080) | (40, 20, 1290, 1075) | 93.9% | 87.911% |
| 나무에 맞춘 박스 | 같은 이미지 | (50, 90, 1275, 1010) | 80.3% | 5.593% |

![heart_tree_tightbox](outputs/heart_tree_tightbox_panel.png)

로그: [`logs/20261207_140318_heart_tree_tightbox.log`](logs/20261207_140318_heart_tree_tightbox.log)

같은 사진에서 박스를 나무 크기에 맞추자 하늘이 0으로 떨어지고 번짐이 사라졌다. 실패는 사진이 아니라 박스 범위에서 온 것이다.

### 5. 박스 크기 단계 실험

박스가 넓어질수록 서서히 나빠지는지 보려고, 나무에 맞춘 박스에서 실패한 박스까지 6단계로 넓히며 ZIM만 실행했다 (이미지 encoder는 한 번만 실행).

```bash
python box_sweep.py --image inputs/heart_tree_crop.jpg --tight 50 90 1275 1010 --wide 40 20 1290 1075 --steps 6
python box_sweep_tiles.py --image inputs/heart_tree_crop.jpg
```

| 박스 | 이미지에서 차지하는 비율 | 아래 여백 | ZIM 0.05~0.95 픽셀 |
|---|---|---|---|
| (50, 90, 1275, 1010) | 80.3% | 70px | 5.59% |
| (46, 62, 1281, 1036) | 85.7% | 44px | 5.52% |
| (42, 34, 1287, 1062) | 91.2% | 18px | 5.71% |
| (40, 25, 1288, 1069) | 92.8% | 11px | 9.09% |
| (40, 22, 1289, 1072) | 93.4% | 8px | 11.83% |
| (40, 20, 1290, 1075) | 93.9% | 5px | 87.91% |

![box_sweep](outputs/heart_tree_box_sweep_strip.png)

로그: [`logs/20261207_220540_heart_tree_box_sweep.log`](logs/20261207_220540_heart_tree_box_sweep.log), [`logs/20261207_220648_heart_tree_box_sweep_fine.log`](logs/20261207_220648_heart_tree_box_sweep_fine.log), [`logs/20261207_221500_box_sweep_tiles.log`](logs/20261207_221500_box_sweep_tiles.log)

대상보다 넓은 박스(80~91%)도 정상이었고, 박스 테두리가 이미지 가장자리에 거의 닿는 좁은 구간에서 결과가 급변했다. 급변 구간의 값은 좌표에 민감해서, `box_sweep.py`처럼 좌표를 실수로 넣으면 92.8%·93.4% 단계가 5.80%·9.23%로 나온다. 사진 한 장의 결과이고, 모델 내부에서 왜 급변하는지는 보지 않았다. 다양한 이미지와 박스로 추가 실험하고 attention을 시각화해 원인을 분석하는 일이 남아 있다.

### 실행 중 생긴 문제

MicroMat-3K 평가와 비교 스크립트를 동시에 돌리자 SAM 인코더에서 access violation으로 프로세스가 종료됐다(여유 메모리 3.2 GB). 평가를 멈추고 다시 실행하니 정상 동작했다. 메모리 15.7 GB 환경에서는 두 실행을 겹치지 않는 편이 안전하다.

## MicroMat-3K 정량 평가

`eval_micromat.py`로 실행한다. ZIM 저장소의 `script/evaluation.py`가 CUDA 전용이라 같은 절차를 CPU용으로 다시 작성했고, 지표 계산은 ZIM 저장소의 `eval/metric.py`를 그대로 불러 쓴다. ```bash
python eval_micromat.py --data-type fine --max-images 40
```

fine-grained 라벨이 있는 이미지 202장에서 일정 간격으로 40장을 골라, 그 이미지의 라벨 139개를 평가했다. 논문은 750개 전체를 평가했으므로 아래는 부분 결과다. 지표는 모두 낮을수록 좋다.

| 프롬프트 | 모델 | SAD (재현 / 논문) | MSE (재현 / 논문) | Grad (재현 / 논문) |
|---|---|---|---|---|
| 박스 | SAM | 47.225 / 36.086 | 14.454 / 11.057 | 14.790 / 14.867 |
| 박스 | ZIM | 10.042 / 9.961 | 1.743 / 1.893 | 5.506 / 4.813 |
| 점 | SAM | 80.774 / 68.076 | 25.918 / 21.651 | 16.167 / 16.496 |
| 점 | ZIM | 40.686 / 31.286 | 10.240 / 8.213 | 6.181 / 5.324 |

ZIM이 SAM보다 오차가 낮다는 순서는 두 프롬프트 모두 논문과 같다. ZIM 박스 프롬프트는 논문 값에 가깝고, 나머지 세 경우는 논문보다 오차가 높다.

### 논문 값과의 차이 해석

부분 표본 139개로 구한 평균이 얼마나 흔들릴 수 있는지 보려고, 샘플별 결과에서 평균의 95% 신뢰구간을 부트스트랩(복원 추출 10,000회)으로 구했다. 모델을 다시 돌리지 않고 CSV만 읽는다.

```bash
python analyze_subset.py
```

| 프롬프트 | 모델 | SAD 평균 | SAD 중앙값 | 95% 신뢰구간 | 논문 | 논문 값이 구간 안 | 오차 상위 5개 샘플의 비중 |
|---|---|---|---|---|---|---|---|
| 박스 | SAM | 47.225 | 4.288 | 19.198 ~ 86.731 | 36.086 | 예 | 69.9% |
| 박스 | ZIM | 10.042 | 1.861 | 5.513 ~ 16.844 | 9.961 | 예 | 50.4% |
| 점 | SAM | 80.774 | 6.595 | 41.924 ~ 130.942 | 68.076 | 예 | 56.3% |
| 점 | ZIM | 40.686 | 3.470 | 15.724 ~ 77.870 | 31.286 | 예 | 70.6% |

- 논문 값은 SAD, MSE, Grad 세 지표와 네 경우 모두(12칸) 재현 평균의 95% 신뢰구간 안에 든다. 논문과의 차이는 부분 표본의 변동 범위 안이다.
- 평균은 소수의 샘플이 좌우한다. 오차가 큰 샘플 5개가 SAD 합의 50~71%를 차지하고, 중앙값은 평균의 10분의 1 안팎이다. 이런 샘플이 표본에 몇 개 들어가느냐에 따라 평균이 크게 달라진다.
- 같은 샘플끼리 비교하면 ZIM의 SAD가 SAM보다 낮은 샘플이 박스 123개(88.5%), 점 117개(84.2%)다. 차이(SAM − ZIM) 평균의 95% 신뢰구간은 박스 12.252 ~ 71.492, 점 14.995 ~ 72.103으로 0을 포함하지 않는다. ZIM이 낮다는 방향은 부분 표본에서도 분명하다.
- 750개 전체 평가는 하지 않았다(CPU로 약 6시간). 따라서 표본 변동 외의 요인(실행 환경, 가중치 판본)이 없다고 확정한 것은 아니다. 평가 절차는 공식 코드와 같게 맞췄다(데이터셋이 제공하는 프롬프트, `multimask_output=False`, 지표는 `eval/metric.py`).

로그: [`logs/20261207_140529_analyze_subset.log`](logs/20261207_140529_analyze_subset.log) (MSE, Grad의 구간도 여기에 있다)

- 샘플별 결과: [`outputs/micromat3k_per_sample.csv`](outputs/micromat3k_per_sample.csv)
- 로그: [`logs/20261202_132240_eval_micromat.log`](logs/20261202_132240_eval_micromat.log). 앞선 [`logs/20261202_130211_eval_micromat.log`](logs/20261202_130211_eval_micromat.log)는 메모리 확보를 위해 중간에 멈춘 실행이고, 같은 CSV에 이어서 기록했다.
- 논문 값은 Table 1의 ViT-B, fine-grained 행이다.

CPU 시간은 논문의 지연 시간(V100 GPU 기준 SAM 172.5 ms, ZIM 187.8 ms)과 직접 비교할 수 없다. ZIM은 ONNX 런타임으로, SAM은 PyTorch로 실행되어 실행 엔진부터 다르다.
