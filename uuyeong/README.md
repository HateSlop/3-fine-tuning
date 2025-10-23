# Fine-tuning vs LoRA Fine-tuning 비교 결과

## 실험 정보

**모델**: monologg/koelectra-base-v3-discriminator  
**학습 데이터**: 3000개  
**검증 데이터**: 500개  
**테스트 데이터**: 1000개

## 실험 결과

| 항목 | 일반 파인튜닝 | LoRA 파인튜닝 |
|:---|---:|---:|
| Validation Accuracy | 81.80% | 27.00% |
| Test Accuracy | 81.00% | 26.60% |
| Training Time | 17.79분 | 14.01분 |
| Model Size | 431.84MB | 5.01MB |
