import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import numpy as np
import time
import gc
from datasets import load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments
)
from peft import LoraConfig, get_peft_model


def print_header(title):
    """섹션 헤더 출력"""
    print("\n" + "="*80)
    print(f" {title}")
    print("="*80 + "\n")

def clear_memory():
    """메모리 정리"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

def get_model_size(model_path):
    """모델 디렉토리의 총 크기 계산 (MB)"""
    total_size = 0
    for dirpath, dirnames, filenames in os.walk(model_path):
        for filename in filenames:
            filepath = os.path.join(dirpath, filename)
            if os.path.exists(filepath):
                total_size += os.path.getsize(filepath)
    return total_size / (1024 * 1024)  # MB로 변환

def compute_metrics(eval_pred):
    """평가 메트릭 계산"""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    accuracy = (predictions == labels).mean()
    return {"accuracy": accuracy}

print_header("환경 설정 및 초기화")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"사용 디바이스: {device}")
if torch.cuda.is_available():
    print(f"GPU 이름: {torch.cuda.get_device_name(0)}")
    print(f"GPU 메모리: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
else:
    print("GPU를 사용할 수 없습니다. CPU로 학습합니다. (시간이 오래 걸릴 수 있습니다)")

print_header("데이터셋 로드 및 전처리")

print("KLUE YNAT 데이터셋 로딩 중...")
try:
    klue_train = load_dataset('klue', 'ynat', split='train')
    klue_eval = load_dataset('klue', 'ynat', split='validation')
    
    klue_train = klue_train.remove_columns(['guid', 'url', 'date'])
    klue_eval = klue_eval.remove_columns(['guid', 'url', 'date'])
    
    train_dataset = klue_train.train_test_split(test_size=3000, shuffle=True, seed=42)['test']
    dataset = klue_eval.train_test_split(test_size=1000, shuffle=True, seed=42)
    test_dataset = dataset['test']
    valid_dataset = dataset['train'].train_test_split(test_size=500, shuffle=True, seed=42)['test']
    
    print(f"✓ 학습 데이터: {len(train_dataset)}개")
    print(f"✓ 검증 데이터: {len(valid_dataset)}개")
    print(f"✓ 테스트 데이터: {len(test_dataset)}개")
    print(f"\n레이블: {train_dataset.features['label'].names}")
    
except Exception as e:
    print(f"데이터셋 로딩 오류: {e}")
    print("인터넷 연결을 확인하거나, 데이터셋 다운로드에 시간이 걸릴 수 있습니다.")
    exit(1)

print_header("모델 및 토크나이저 준비")

model_id = "monologg/koelectra-base-v3-discriminator"
num_labels = len(train_dataset.features['label'].names)

print(f"모델: {model_id}")
print(f"레이블 수: {num_labels}")

tokenizer = AutoTokenizer.from_pretrained(model_id)

def tokenize_function(examples):
    return tokenizer(examples["title"], padding="max_length", truncation=True, max_length=128)

print("\n토크나이징 중...")
train_tokenized = train_dataset.map(tokenize_function, batched=True)
valid_tokenized = valid_dataset.map(tokenize_function, batched=True)
test_tokenized = test_dataset.map(tokenize_function, batched=True)
print("✓ 토크나이징 완료!")


print_header("일반 Fine-Tuning 시작")

clear_memory()

# 모델 로드
print("모델 로딩 중...")
model_normal = AutoModelForSequenceClassification.from_pretrained(
    model_id,
    num_labels=num_labels
)
print("✓ 모델 로드 완료")

training_args_normal = TrainingArguments(
    output_dir="./results_normal",
    num_train_epochs=2,  
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    eval_strategy="epoch",  # evaluation_strategy -> eval_strategy (최신 버전)
    save_strategy="epoch",
    learning_rate=5e-5,
    weight_decay=0.01,
    warmup_steps=200,
    logging_dir="./logs_normal",
    logging_steps=50,
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    push_to_hub=False,
    report_to="none",
    use_cpu=not torch.cuda.is_available(),  # no_cuda -> use_cpu (최신 버전)
    dataloader_num_workers=0,  
    save_total_limit=2  
)

trainer_normal = Trainer(
    model=model_normal,
    args=training_args_normal,
    train_dataset=train_tokenized,
    eval_dataset=valid_tokenized,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)

# 학습 시작
print("\n일반 Fine-Tuning 학습 시작...")
start_time = time.time()

try:
    trainer_normal.train()
    train_time_normal = time.time() - start_time
    
    if torch.cuda.is_available():
        max_memory_normal = torch.cuda.max_memory_allocated() / 1024**3  # GB
    else:
        max_memory_normal = 0
    
    # 검증 및 테스트 평가
    print("\n검증 및 테스트 평가 중...")
    valid_results_normal = trainer_normal.evaluate(valid_tokenized)
    test_results_normal = trainer_normal.evaluate(test_tokenized)
    
    # 모델 저장
    print("모델 저장 중...")
    trainer_normal.save_model("./final_model_normal")
    tokenizer.save_pretrained("./final_model_normal")
    model_size_normal = get_model_size("./final_model_normal")
    
    # 결과 출력
    print("\n" + "="*80)
    print("일반 Fine-Tuning 결과")
    print("="*80)
    print(f"학습 시간: {train_time_normal/60:.2f}분 ({train_time_normal:.2f}초)")
    print(f"Validation Accuracy: {valid_results_normal['eval_accuracy']*100:.2f}%")
    print(f"Test Accuracy: {test_results_normal['eval_accuracy']*100:.2f}%")
    print(f"GPU 최대 메모리 사용량: {max_memory_normal:.2f} GB")
    print(f"모델 저장 용량: {model_size_normal:.2f} MB")
    print("="*80)
    
except Exception as e:
    print(f"\n일반 Fine-Tuning 중 오류 발생: {e}")
    train_time_normal = 0
    max_memory_normal = 0
    valid_results_normal = {'eval_accuracy': 0}
    test_results_normal = {'eval_accuracy': 0}
    model_size_normal = 0

# 메모리 정리
del model_normal, trainer_normal
clear_memory()

# LoRA fine-tuning
print_header("LoRA Fine-Tuning 시작")

clear_memory()

print("모델 로딩 중...")
model_lora = AutoModelForSequenceClassification.from_pretrained(
    model_id,
    num_labels=num_labels
)
print("✓ 모델 로드 완료")

# LoRA 설정
print("\nLoRA 설정 적용 중...")
lora_config = LoraConfig(
    r=8,  
    lora_alpha=32,  
    target_modules=["query", "key", "value"],  
    lora_dropout=0.1,
    bias="none",
    task_type="SEQ_CLS" 
)

# LoRA 적용
model_lora = get_peft_model(model_lora, lora_config)
print("\n학습 가능한 파라미터 정보:")
model_lora.print_trainable_parameters()

# 학습 설정
training_args_lora = TrainingArguments(
    output_dir="./results_lora",
    num_train_epochs=2,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    eval_strategy="epoch", 
    save_strategy="epoch",
    learning_rate=5e-5,
    weight_decay=0.01,
    warmup_steps=200,
    logging_dir="./logs_lora",
    logging_steps=50,
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    push_to_hub=False,
    report_to="none",
    use_cpu=not torch.cuda.is_available(), 
    dataloader_num_workers=0,
    save_total_limit=2
)

# Trainer 설정
trainer_lora = Trainer(
    model=model_lora,
    args=training_args_lora,
    train_dataset=train_tokenized,
    eval_dataset=valid_tokenized,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)

# 학습 시작
print("\nLoRA Fine-Tuning 학습 시작...")
start_time = time.time()

try:
    trainer_lora.train()
    train_time_lora = time.time() - start_time
    
    if torch.cuda.is_available():
        max_memory_lora = torch.cuda.max_memory_allocated() / 1024**3  # GB
    else:
        max_memory_lora = 0
    
    # 검증 및 테스트 평가
    print("\n검증 및 테스트 평가 중...")
    valid_results_lora = trainer_lora.evaluate(valid_tokenized)
    test_results_lora = trainer_lora.evaluate(test_tokenized)
    
    print("LoRA 어댑터 저장 중...")
    model_lora.save_pretrained("./final_model_lora")
    tokenizer.save_pretrained("./final_model_lora")
    model_size_lora = get_model_size("./final_model_lora")
    
    # 결과 출력
    print("\n" + "="*80)
    print("LoRA Fine-Tuning 결과")
    print("="*80)
    print(f"학습 시간: {train_time_lora/60:.2f}분 ({train_time_lora:.2f}초)")
    print(f"Validation Accuracy: {valid_results_lora['eval_accuracy']*100:.2f}%")
    print(f"Test Accuracy: {test_results_lora['eval_accuracy']*100:.2f}%")
    print(f"GPU 최대 메모리 사용량: {max_memory_lora:.2f} GB")
    print(f"모델 저장 용량: {model_size_lora:.2f} MB")
    print("="*80)
    
except Exception as e:
    print(f"\nLoRA Fine-Tuning 중 오류 발생: {e}")
    train_time_lora = 0
    max_memory_lora = 0
    valid_results_lora = {'eval_accuracy': 0}
    test_results_lora = {'eval_accuracy': 0}
    model_size_lora = 0


print_header("최종 비교 결과")

print(f"{'항목':<30} {'일반 파인튜닝':<25} {'LoRA 파인튜닝':<25}")
print("-"*80)
print(f"{'Validation Accuracy':<30} {valid_results_normal['eval_accuracy']*100:>20.2f}% {valid_results_lora['eval_accuracy']*100:>20.2f}%")
print(f"{'Test Accuracy':<30} {test_results_normal['eval_accuracy']*100:>20.2f}% {test_results_lora['eval_accuracy']*100:>20.2f}%")
print(f"{'Training Time':<30} {train_time_normal/60:>17.2f}분 {train_time_lora/60:>20.2f}분")

if torch.cuda.is_available():
    print(f"{'GPU Memory Usage':<30} {max_memory_normal:>19.2f}GB {max_memory_lora:>20.2f}GB")
else:
    print(f"{'GPU Memory Usage':<30} {'N/A (CPU)':>20} {'N/A (CPU)':>20}")

print(f"{'Model Size':<30} {model_size_normal:>19.2f}MB {model_size_lora:>20.2f}MB")
print("="*80)

# 개선율 계산
if train_time_normal > 0 and train_time_lora > 0:
    print("\n개선율:")
    time_improvement = (1 - train_time_lora/train_time_normal) * 100
    print(f"  - 학습 시간 단축: {time_improvement:.2f}%")
    
    if torch.cuda.is_available() and max_memory_normal > 0:
        memory_improvement = (1 - max_memory_lora/max_memory_normal) * 100
        print(f"  - GPU 메모리 절감: {memory_improvement:.2f}%")
    
    if model_size_normal > 0 and model_size_lora > 0:
        size_improvement = (1 - model_size_lora/model_size_normal) * 100
        print(f"  - 모델 크기 감소: {size_improvement:.2f}%")
    
    accuracy_diff = (valid_results_lora['eval_accuracy'] - valid_results_normal['eval_accuracy']) * 100
    print(f"  - 정확도 차이: {accuracy_diff:+.2f}%p")

print("\n" + "="*80)


print_header("모델 예측 테스트")

try:
    from transformers import pipeline
    
    label_names = train_dataset.features['label'].names
    id2label = {i: label for i, label in enumerate(label_names)}
    
    print("일반 Fine-Tuning 모델 로딩...")
    classifier = pipeline(
        "text-classification",
        model="./final_model_normal",
        tokenizer=tokenizer,
        device=0 if torch.cuda.is_available() else -1
    )
    
    # 테스트 문장
    test_texts = [
        "삼성전자, AI 반도체 시장 공략 강화... 새로운 칩 개발 발표",  # IT과학
        "코스피 2800선 회복, 외국인 매수세 강화",  # 경제
        "서울 강남구에서 대형 화재 발생, 소방당국 진화 중",  # 사회
        "K-POP 그룹 BTS, 빌보드 차트 1위 달성",  # 생활문화
        "미국 대통령, 한국 방문 일정 확정",  # 세계
        "손흥민 멀티골 폭발, 토트넘 4-1 대승",  # 스포츠
        "국회, 내년도 예산안 본회의 통과"  # 정치
    ]
    
    print("\n예측 결과:\n")
    for i, text in enumerate(test_texts, 1):
        result = classifier(text)[0]
        label_id = int(result['label'].split('_')[1])
        predicted_label = id2label[label_id]
        confidence = result['score']
        
        print(f"{i}. 입력: {text}")
        print(f"   예측: {predicted_label} (신뢰도: {confidence:.2%})\n")
    
except Exception as e:
    print(f"예측 테스트 중 오류: {e}")

print("="*80)
print("실험 완료!")
print("="*80)

# 결과 요약을 파일로 저장
print("\n결과를 results_summary.txt에 저장 중...")
with open("results_summary.txt", "w", encoding="utf-8") as f:
    f.write("="*80 + "\n")
    f.write("Fine-tuning vs LoRA Fine-tuning 비교 결과\n")
    f.write("="*80 + "\n\n")
    f.write(f"모델: {model_id}\n")
    f.write(f"학습 데이터: {len(train_dataset)}개\n")
    f.write(f"검증 데이터: {len(valid_dataset)}개\n")
    f.write(f"테스트 데이터: {len(test_dataset)}개\n\n")
    f.write(f"{'항목':<30} {'일반 파인튜닝':<25} {'LoRA 파인튜닝':<25}\n")
    f.write("-"*80 + "\n")
    f.write(f"{'Validation Accuracy':<30} {valid_results_normal['eval_accuracy']*100:>20.2f}% {valid_results_lora['eval_accuracy']*100:>20.2f}%\n")
    f.write(f"{'Test Accuracy':<30} {test_results_normal['eval_accuracy']*100:>20.2f}% {test_results_lora['eval_accuracy']*100:>20.2f}%\n")
    f.write(f"{'Training Time':<30} {train_time_normal/60:>17.2f}분 {train_time_lora/60:>20.2f}분\n")
    f.write(f"{'Model Size':<30} {model_size_normal:>19.2f}MB {model_size_lora:>20.2f}MB\n")

print("\n모든 작업이 완료되었습니다!")

