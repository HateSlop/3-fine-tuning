#!/usr/bin/env python
# coding: utf-8

# 1. 환경 설정 / 필요한 라이브러리 설치 및 GPU 사용 가능 여부 확인

# In[1]:


# 필요한 라이브러리 설치
# accelerate는 transformers의 Trainer와 연동되어 GPU 활용을 최적화합니다.

get_ipython().system('pip install torch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 --index-url https://download.pytorch.org/whl/cu121')
get_ipython().system('pip install transformers==4.50.0 datasets==3.5.0 huggingface_hub==0.29.0 peft accelerate scikit-learn rich -qqq')

# GPU 사용 확인
import torch
print(f"GPU 사용 가능: {torch.cuda.is_available()}")
print(f"현재 GPU: {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "GPU를 사용할 수 없습니다.")

# 경고 메시지 무시 (선택 사항)
import warnings
warnings.filterwarnings("ignore")

# 메모리 및 시간 측정을 위한 라이브러리
import os
import psutil
from datetime import datetime
import numpy as np
import time


# 2. 데이터셋 로드 및 전처리 / KLUE ynat 데이터셋을 로드하고, beomi/kcbert-base 토크나이저를 사용하여 기사 제목(title)을 토크나이징

# In[2]:


from datasets import load_dataset
from transformers import AutoTokenizer

# 사용할 모델
MODEL_NAME = "beomi/kcbert-base"

print("KLUE 'ynat' 데이터셋 로드 중...")
klue_tc_train = load_dataset('klue', 'ynat', split='train')
klue_tc_eval = load_dataset('klue', 'ynat', split='validation')
print("데이터셋 로드 완료.")

# 불필요한 컬럼 제거
klue_tc_train = klue_tc_train.remove_columns(['guid', 'url', 'date'])
klue_tc_eval = klue_tc_eval.remove_columns(['guid', 'url', 'date'])

# 레이블 정보 확인
klue_tc_label = klue_tc_train.features['label']
num_labels = len(klue_tc_label.names)
print(f"레이블 이름: {klue_tc_label.names}")
print(f"클래스 개수: {num_labels}")

# 레이블 문자열로 추가 (선택)
def make_str_label(batch):
    batch['label_str'] = klue_tc_label.int2str(batch['label'])
    return batch

klue_tc_train = klue_tc_train.map(make_str_label, batched=True, batch_size=1000)

# 토크나이저 로드
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# 토크나이징 함수
def tokenize_function(examples):
    return tokenizer(
        examples["title"],
        padding="max_length",
        truncation=True,
        max_length=128
    )

# -----------------------------------------------------------
# ✅ 1) TRAIN 10,000개 샘플링
# -----------------------------------------------------------
train_split = klue_tc_train.train_test_split(
    test_size=10000, shuffle=True, seed=42
)
train_dataset = train_split['test']   # 10,000개

# -----------------------------------------------------------
# ✅ 2) TEST 1,000개 (eval에서 분리)
# -----------------------------------------------------------
eval_split = klue_tc_eval.train_test_split(
    test_size=1000, shuffle=True, seed=42
)
test_dataset = eval_split['test']     # 1,000개

# -----------------------------------------------------------
# ✅ 3) VALIDATION 1,000개 (eval 나머지에서 분리)
# -----------------------------------------------------------
valid_split = eval_split['train'].train_test_split(
    test_size=1000, shuffle=True, seed=42
)
valid_dataset = valid_split['test']   # 1,000개

print("\n데이터셋 전처리 중...")
train_dataset = train_dataset.map(tokenize_function, batched=True)
valid_dataset = valid_dataset.map(tokenize_function, batched=True)
test_dataset = test_dataset.map(tokenize_function, batched=True)
print("데이터셋 전처리 완료.")

# 불필요한 칼럼 제거
train_dataset = train_dataset.remove_columns(["title", "label_str"])
valid_dataset = valid_dataset.remove_columns(["title"])
test_dataset = test_dataset.remove_columns(["title"])

# PyTorch 형식으로 변경
train_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])
valid_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])
test_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])

print("\n✅ 최종 데이터셋 크기")
print(f"Train : {len(train_dataset)}")   # 10,000
print(f"Valid : {len(valid_dataset)}")   # 1,000
print(f"Test  : {len(test_dataset)}")    # 1,000)


# 3. 평가 지표 및 데이터 콜레이터 설정 / 정확도(Accuracy)를 계산하는 함수와 DataCollatorWithPadding을 정의

# In[3]:


from transformers import DataCollatorWithPadding

# Data Collator (배치로 묶을 때 패딩 처리)
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# 평가 지표 함수 (정확도)
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {"accuracy": (predictions == labels).mean()}


# 4. 일반 Fine-Tuning / AutoModelForSequenceClassification을 사용하여 모델을 로드하고 Trainer를 활용하여 학습. 학습 시간, GPU 메모리 사용량을 기록.

# In[4]:


from transformers import AutoModelForSequenceClassification, Trainer, TrainingArguments

print("\n---- 일반 Fine-Tuning 시작 ----")

# 모델 로드 (시퀀스 분류용)
# 'device_map="auto"'를 사용하여 여러 GPU가 있을 경우 자동으로 분배하거나, 단일 GPU에 효율적으로 로드
model_vanilla = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=num_labels, device_map="auto")

# TrainingArguments 설정

training_args_vanilla = TrainingArguments(
    output_dir="./results_vanilla_kcbert",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    evaluation_strategy="epoch",
    learning_rate=2e-5,
    weight_decay=0.01,
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    report_to="none",
    logging_dir='./logs_vanilla_kcbert',
    logging_steps=100,
    bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
    push_to_hub=False
)

# Trainer 인스턴스 생성
trainer_vanilla = Trainer(
    model=model_vanilla,
    args=training_args_vanilla,
    train_dataset=train_dataset,
    eval_dataset=valid_dataset, # validation set 사용
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

# 학습 전 GPU 메모리 사용량 기록
torch.cuda.empty_cache() # 캐시 비우기
max_gpu_mem_before_vanilla = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
print(f"학습 전 GPU 메모리 사용량 (일반 Fine-Tuning): {max_gpu_mem_before_vanilla / (1024**3):.2f} GB")

start_time_vanilla = time.time() # 초 단위 측정

# 학습 시작
print("\n일반 Fine-Tuning 학습 중...")
trainer_vanilla.train()
end_time_vanilla = time.time()
training_time_vanilla = end_time_vanilla - start_time_vanilla

# 학습 후 GPU 메모리 사용량 기록 (학습 중 최대 할당량)
max_gpu_mem_after_vanilla = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0

print(f"\n일반 Fine-Tuning 학습 완료. 소요 시간: {training_time_vanilla:.2f} 초")
print(f"최대 GPU 메모리 사용량 (학습 중): {max_gpu_mem_after_vanilla / (1024**3):.2f} GB")

# 모델 저장 (최종 체크포인트)
model_vanilla_path = "./model_vanilla_kcbert"
trainer_vanilla.save_model(model_vanilla_path)
# tokenizer도 함께 저장하여 pipeline 로드 시 호환성 확보
tokenizer.save_pretrained(model_vanilla_path)
print(f"일반 Fine-Tuning 모델 저장 완료: {model_vanilla_path}")

# 모델 파일 크기 계산
def get_folder_size(path):
    total_size = 0
    for dirpath, dirnames, filenames in os.walk(path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            if not os.path.islink(fp):
                total_size += os.path.getsize(fp)
    return total_size

model_size_vanilla = get_folder_size(model_vanilla_path)
print(f"일반 Fine-Tuning 모델 저장 용량 (MB): {model_size_vanilla / (1024**2):.2f}")

# 평가 (Validation Set)
print("\n일반 Fine-Tuning 평가 중 (Validation Set)...")
eval_results_vanilla = trainer_vanilla.evaluate(valid_dataset)
print(f"Validation Accuracy (Vanilla): {eval_results_vanilla['eval_accuracy']:.4f}")

# 평가 (Test Set)
print("\n일반 Fine-Tuning 평가 중 (Test Set)...")
test_results_vanilla = trainer_vanilla.evaluate(test_dataset)
print(f"Test Accuracy (Vanilla): {test_results_vanilla['eval_accuracy']:.4f}")

# 메모리 해제
del model_vanilla
del trainer_vanilla
torch.cuda.empty_cache()


# 5. LoRA Fine-Tuning / peft 라이브러리의 LoraConfig를 설정하고 get_peft_model 함수를 사용하여 LoRA를 적용. beomi/kcbert-base 모델에 적합한 target_modules를 지정. 이후 동일한 Trainer 설정으로 재학습하고, 결과를 기록.

# In[5]:


from peft import LoraConfig, get_peft_model, TaskType

print("\n---- LoRA Fine-Tuning 시작 ----")

# LoRA 설정 (시퀀스 분류에 적합한 target_modules)
# kcbert-base는 Bert 계열이므로, 일반적으로 'query', 'key', 'value' 레이어에 LoRA를 적용합니다.
lora_config = LoraConfig(
    r=8, # LoRA 랭크 (rank)
    lora_alpha=16, # LoRA 스케일링 팩터
    target_modules=["query", "key", "value"], # 'beomi/kcbert-base'와 같은 Bert 계열 모델에 적합
    lora_dropout=0.1,
    bias="none",
    task_type=TaskType.SEQ_CLS, # 시퀀스 분류 작업
)

# 모델 로드 (시퀀스 분류용)
model_lora = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=num_labels, device_map="auto")

# 모델에 LoRA 적용
model_lora = get_peft_model(model_lora, lora_config)
print("\nLoRA 모델의 학습 가능한 파라미터 수:")
model_lora.print_trainable_parameters()

# TrainingArguments 설정 (일반 Fine-Tuning과 동일하게 유지)
training_args_lora = TrainingArguments(
    output_dir="./results_lora_kcbert",
    num_train_epochs=3, # 에폭 수
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    evaluation_strategy="epoch",
    learning_rate=2e-5,
    weight_decay=0.01,
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    report_to="none",
    logging_dir='./logs_lora_kcbert',
    logging_steps=100,
    fp16=torch.cuda.is_available(),
    push_to_hub=False
)

# Trainer 인스턴스 생성
trainer_lora = Trainer(
    model=model_lora,
    args=training_args_lora,
    train_dataset=train_dataset,
    eval_dataset=valid_dataset,
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

# 학습 전 GPU 메모리 사용량 기록
torch.cuda.empty_cache()
max_gpu_mem_before_lora = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
print(f"학습 전 GPU 메모리 사용량 (LoRA Fine-Tuning): {max_gpu_mem_before_lora / (1024**3):.2f} GB")

start_time_lora = time.time()

# 학습 시작
print("\nLoRA Fine-Tuning 학습 중...")
trainer_lora.train()
end_time_lora = time.time()
training_time_lora = end_time_lora - start_time_lora

# 학습 후 GPU 메모리 사용량 기록
max_gpu_mem_after_lora = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0

print(f"\nLoRA Fine-Tuning 학습 완료. 소요 시간: {training_time_lora:.2f} 초")
print(f"최대 GPU 메모리 사용량 (학습 중): {max_gpu_mem_after_lora / (1024**3):.2f} GB")

# 모델 저장 (LoRA는 어댑터 가중치만 저장)
model_lora_path = "./model_lora_kcbert"
trainer_lora.save_model(model_lora_path)
print(f"LoRA Fine-Tuning 모델 저장 완료: {model_lora_path}")

# LoRA 모델 파일 크기 계산 (어댑터 파일만)
model_size_lora = get_folder_size(model_lora_path)
print(f"LoRA Fine-Tuning 모델 저장 용량 (MB): {model_size_lora / (1024**2):.2f}")

# 평가 (Validation Set)
print("\nLoRA Fine-Tuning 평가 중 (Validation Set)...")
eval_results_lora = trainer_lora.evaluate(valid_dataset)
print(f"Validation Accuracy (LoRA): {eval_results_lora['eval_accuracy']:.4f}")

# 평가 (Test Set)
print("\nLoRA Fine-Tuning 평가 중 (Test Set)...")
test_results_lora = trainer_lora.evaluate(test_dataset)
print(f"Test Accuracy (LoRA): {test_results_lora['eval_accuracy']:.4f}")

# 메모리 해제
del model_lora
del trainer_lora
torch.cuda.empty_cache()


# 6. 결과 비교 및 분석 / 두 학습 방식의 결과를 표로 정리하고 비교 분석. rich 라이브러리를 사용하여 시각적으로 보기 좋게 출력.

# In[6]:


print("\n---- 결과 비교 및 분석 ----")

# 결과 데이터 취합
results = {
    "항목": ["Validation Accuracy", "Test Accuracy", "Training Time", "Max GPU Memory Usage", "Saved Model Size"],
    "일반 파인튜닝": [
        f"{eval_results_vanilla['eval_accuracy']:.2%}",
        f"{test_results_vanilla['eval_accuracy']:.2%}",
        f"{training_time_vanilla:.2f} 초",
        f"{max_gpu_mem_after_vanilla / (1024**3):.2f} GB",
        f"{model_size_vanilla / (1024**2):.2f} MB"
    ],
    "LoRA 파인튜닝": [
        f"{eval_results_lora['eval_accuracy']:.2%}",
        f"{test_results_lora['eval_accuracy']:.2%}",
        f"{training_time_lora:.2f} 초",
        f"{max_gpu_mem_after_lora / (1024**3):.2f} GB",
        f"{model_size_lora / (1024**2):.2f} MB"
    ]
}

# 결과 출력 (rich 라이브러리를 사용한 표)
from rich.console import Console
from rich.table import Table

console = Console()
table = Table(title="Fine-Tuning 결과 비교 (모델: beomi/kcbert-base)")

table.add_column("항목", style="cyan", no_wrap=True)
table.add_column("일반 파인튜닝", style="magenta")
table.add_column("LoRA 파인튜닝", style="green")

for i in range(len(results["항목"])):
    table.add_row(
        results["항목"][i],
        results["일반 파인튜닝"][i],
        results["LoRA 파인튜닝"][i]
    )

console.print(table)

