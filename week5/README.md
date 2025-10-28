
# 모델 Fine-tuning 방식 비교

**사용 모델:** `beomi/kcbert-base`  
**Train:** 10,000개  
**Validation:** 1000개  
**Test:** 1,000개  

---

## ✅ Fine-tuning 결과 비교

| 항목 | 일반 파인튜닝 | LoRA 파인튜닝 |
|------|---------------|----------------|
| **Validation Accuracy** | **80.40%** | 40.50% |
| **Test Accuracy** | **81.30%** | 38.90% |
| **Training Time** | 902.58 초 | **171.81 초** |
| **Max GPU Memory Usage** | 2.40 GB | 2.40 GB |
| **Saved Model Size** | 416.47 MB | **2.66 MB** |

---

## ✅ 분석 요약

- **일반 파인튜닝이 정확도 면에서 우수함**  
  - Validation: 80.40%  
  - Test: 81.30%
- **LoRA는 모델 크기와 학습 속도에서 강점**
  - 모델 크기: 416MB → **2.66MB**
  - 학습 시간 약 **5배 빠름**
- **GPU 메모리 사용량은 동일하게 나타남**

