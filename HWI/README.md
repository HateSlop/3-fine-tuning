# Fine-tuning vs LoRA 비교 실습

## 사용 모델
`beomi/kcbert-base` (KcBERT)

## 데이터셋
KLUE YNAT (뉴스 토픽 분류)
- 학습 데이터: 41,110개
- 검증 데이터: 8,196개  
- 테스트 데이터: 911개

## 실험 결과

| 항목 | 일반 파인튜닝 | LoRA 파인튜닝 |
|:---:|:---:|:---:|
| Validation Accuracy | 82.63% | 74.04% |
| Test Accuracy | 82.22% | 73.87% |
| Training Time | 77.06분 | 53.66분 |
| GPU Memory Usage | 2.46 GB | 2.63 GB |
| Model Size | 416.46 MB | 2.09 MB |
