# =============================================
# CNN_BiLSTM_Attention 수화 분류기 실행/학습 예시
# =============================================
# 기본 학습:
#   python cnn_bilstm_attention_classifier.py --data_dir coordinates_output --output_dir models
# 주요 옵션:
#   --epochs 30           # 학습 에포크 수
#   --batch_size 8        # 배치 크기
#   --dropout 0.5         # Dropout 비율 (과적합 방지)
#   --weight_decay 0.1    # AdamW L2 정규화 강도
#   --max_frames 300      # 시퀀스 최대 길이
#   --cnn_channels 64 128 256  # CNN 채널 구성
#   --lstm_hidden 128     # LSTM 히든 크기
#   --patience 8          # Early Stopping 인내
#
# =============================================
# 코드 설명
# =============================================
# - 좌표 시퀀스(.npy)와 메타데이터(.csv)를 입력받아 수화 단어 분류를 학습/평가합니다.
# - 1D-CNN: 손가락/관절의 지역적 움직임 패턴 추출
# - Bi-LSTM: 시계열(동작 흐름) 정보 학습
# - Multi-Head Attention: 중요한 시점(프레임)에 집중
# - Temporal Weight: 동작 변화점(수어의 핵심 순간) 강조
# - Dropout, Weight Decay, Label Smoothing: 과적합 방지
# - 학습 후 모델, 혼동행렬, 분류 리포트, 학습곡선 저장
# =============================================

"""
1D-CNN + Bi-LSTM + Attention 수화 분류기
상대좌표 기반 데이터로 학습

핵심 특징:
- 1D-CNN: 지역적 패턴 감지 (손가락 움직임)
- Bi-LSTM: 시간적 의존성 학습 (동작 흐름)
- Attention: 중요한 시점 집중 (핵심 동작 구간)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import argparse
import platform

# 한글 폰트 설정 강화
def setup_korean_font():
    """한글 폰트 설정"""
    system = platform.system()

    if system == 'Windows':
        korean_fonts = ['Malgun Gothic', 'NanumGothic', 'NanumBarunGothic', 'Gulim', 'Dotum']
    elif system == 'Darwin':
        korean_fonts = ['AppleGothic', 'NanumGothic']
    else:
        korean_fonts = ['NanumGothic', 'DejaVu Sans']

    available_fonts = [f.name for f in fm.fontManager.ttflist]

    for font in korean_fonts:
        if font in available_fonts:
            plt.rcParams['font.family'] = font
            plt.rcParams['axes.unicode_minus'] = False
            print(f"✅ 한글 폰트 설정: {font}")
            return

    print("⚠️ 한글 폰트를 찾을 수 없습니다. 기본 폰트를 사용합니다.")
    plt.rcParams['axes.unicode_minus'] = False

setup_korean_font()


class SignDataset(Dataset):
    """수화 분류용 데이터셋"""

    def __init__(self, data_dir, metadata_df, max_frames=300):
        self.data_dir = Path(data_dir)
        self.metadata_df = metadata_df
        self.max_frames = max_frames

    def __len__(self):
        return len(self.metadata_df)

    def __getitem__(self, idx):
        row = self.metadata_df.iloc[idx]
        keypoints = self._load_and_process(row)
        label = row['label_encoded']

        return torch.FloatTensor(keypoints), torch.LongTensor([label])[0]

    def _load_and_process(self, row):
        video_id = row['id']
        keypoints = np.load(self.data_dir / f"{video_id}_keypoints.npy")

        # ✅ (frames, 48, 3) → (frames, 144) - 3D 좌표 대응
        keypoints = keypoints.reshape(keypoints.shape[0], -1)

        # 패딩/자르기
        if keypoints.shape[0] < self.max_frames:
            pad_size = self.max_frames - keypoints.shape[0]
            keypoints = np.vstack([
                keypoints,
                np.zeros((pad_size, keypoints.shape[1]))
            ])
        else:
            keypoints = keypoints[:self.max_frames]

        return keypoints


class PositionalEncoding(nn.Module):
    """Sinusoidal Positional Encoding (batch_first)"""
    def __init__(self, d_model, max_len=500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len]


class CNN_BiLSTM_Attention(nn.Module):
    """간소화된 CNN-BiLSTM-Attention 모델 (동작 변화점 탐지 통합)"""

    def __init__(self, input_size=147, num_classes=7,  # 기본값 147로 변경
                 cnn_channels=[64, 128, 256],
                 lstm_hidden=128,
                 dropout=0.5):  # Dropout 기본값 0.5로 강화
        super().__init__()

        # 🔥 1D-CNN Layers
        self.conv_layers = nn.ModuleList()
        in_channels = input_size

        for out_channels in cnn_channels:
            self.conv_layers.append(nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(),
                # nn.MaxPool1d(2, padding=1),  # MaxPool 제거로 시간 해상도 보존
                nn.Dropout(dropout * 0.5)
            ))
            in_channels = out_channels

        # 🔄 Bi-LSTM
        self.lstm = nn.LSTM(
            input_size=cnn_channels[-1],
            hidden_size=lstm_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout
        )

        # 🎯 Multi-Head Attention
        self.attention = nn.MultiheadAttention(
            embed_dim=lstm_hidden * 2,
            num_heads=8,
            dropout=dropout,
            batch_first=True
        )

        # 📊 Classification Head (원래 버전으로 복구)
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 256),  # 원래 크기로 복구
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

        # Layer Normalization
        self.layer_norm = nn.LayerNorm(lstm_hidden * 2)

        # 🔍 동작 변화점 가중치 학습
        self.temporal_weight = nn.Parameter(torch.tensor(0.1))  # 0.1로 초기화
        self.change_detector = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

        # Positional Encoding 추가 (LSTM 출력 차원과 동일)
        self.pos_encoding = PositionalEncoding(d_model=lstm_hidden * 2, max_len=500)

    def forward(self, x):
        batch_size, seq_len, features = x.size()

        # 🔥 1D-CNN: 지역적 패턴 추출
        x_cnn = x.transpose(1, 2)  # (batch, features, seq_len)

        for conv_layer in self.conv_layers:
            x_cnn = conv_layer(x_cnn)

        x_cnn = x_cnn.transpose(1, 2)  # (batch, reduced_seq_len, channels)

        # 🔄 Bi-LSTM: 시간적 의존성 학습 (원래 버전으로 복구)
        lstm_out, _ = self.lstm(x_cnn)  # Final Hidden State 사용 안함
        lstm_out = self.layer_norm(lstm_out)

        # Positional Encoding 추가
        lstm_out = self.pos_encoding(lstm_out)

        # 🔍 동작 변화점 탐지 (LSTM 출력에서)
        change_scores = self.change_detector(lstm_out).squeeze(-1)  # (batch, seq_len)

        # 🎯 Multi-Head Attention with 동작 변화점 가중치
        attn_out, attn_weights = self.attention(lstm_out, lstm_out, lstm_out)

        # 변화점 가중치 적용
        change_weights = change_scores.unsqueeze(-1) * self.temporal_weight  # (batch, seq_len, 1)
        weighted_attn = attn_out * (1 + change_weights)  # 변화점에서 강화

        # Global Average Pooling (원래 방식)
        context_vector = weighted_attn.mean(dim=1)  # (batch, lstm_hidden*2)

        # 📊 Classification (원래 방식으로 복구)
        output = self.classifier(context_vector)

        return output, attn_weights.mean(dim=1), change_scores


def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    for inputs, labels in tqdm(dataloader, desc="Training"):
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs, attention_weights, change_scores = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        # Temporal Weight clamp (최댓값 0.5)
        model.temporal_weight.data.clamp_(max=0.5)
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    return total_loss / len(dataloader), 100. * correct / total


def evaluate(model, dataloader, device):
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc="Evaluating"):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs, attention_weights, change_scores = model(inputs)

            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = 100. * correct / total
    return accuracy, all_preds, all_labels


def plot_confusion_matrix(y_true, y_pred, class_names, output_dir):
    """혼동행렬 시각화"""
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(output_dir / 'confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 상세 리포트 저장
    report = classification_report(
        y_true, y_pred,
        target_names=class_names,
        zero_division=0,
        output_dict=True
    )

    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(output_dir / 'classification_report.csv', index=True)
    print(f"📊 상세 리포트 저장: {output_dir}/classification_report.csv")


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔥 Device: {device}")

    # 데이터 로드
    data_dir = Path(args.data_dir)
    metadata = pd.read_csv(data_dir / "metadata.csv")

    print(f"\n📊 데이터 분포:")
    label_counts = metadata['label'].value_counts()
    for label, count in label_counts.items():
        print(f"  - {label}: {count}개")

    # 레이블 인코딩
    label_encoder = LabelEncoder()
    metadata['label_encoded'] = label_encoder.fit_transform(metadata['label'])
    num_classes = len(label_encoder.classes_)

    print(f"\n📂 클래스 정보:")
    print(f"  - 총 {num_classes}개 단어: {list(label_encoder.classes_)}")

    # Train/Val Split
    try:
        train_df, val_df = train_test_split(
            metadata, test_size=0.2,
            stratify=metadata['label_encoded'],
            random_state=42
        )
    except ValueError:
        print("  ⚠️ 일부 클래스의 데이터가 적어 stratify 불가, 랜덤 분할 사용")
        train_df, val_df = train_test_split(
            metadata, test_size=0.2, random_state=42
        )

    print(f"\n📂 데이터 분할:")
    print(f"  - Train: {len(train_df)}개")
    print(f"  - Val: {len(val_df)}개")

    # 데이터셋
    train_dataset = SignDataset(data_dir, train_df, args.max_frames)
    val_dataset = SignDataset(data_dir, val_df, args.max_frames)

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size,
        shuffle=True, num_workers=0,  # Windows에서 안정성을 위해 0으로 설정
        pin_memory=False
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=0,
        pin_memory=False
    )

    # 모델
    model = CNN_BiLSTM_Attention(
        input_size=147,  # 147차원(49개 랜드마크 × 3D)
        num_classes=num_classes,
        cnn_channels=args.cnn_channels,
        lstm_hidden=args.lstm_hidden,
        dropout=0.5  # Dropout 0.5로 고정
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n🧠 개선된 CNN-BiLSTM-Attention 모델 (3D 좌표 대응):")
    print(f"  - 입력 차원: 147 (49개 랜드마크 × 3D)")
    print(f"  - 파라미터: {total_params:,}개 ({total_params/1e6:.1f}M)")
    print(f"  - CNN 채널: {args.cnn_channels}")
    print(f"  - LSTM Hidden: {args.lstm_hidden}")
    print(f"  - Dropout: {args.dropout} (과적합 방지 강화)")
    print(f"  - Weight Decay: {args.weight_decay} (L2 정규화)")
    print(f"  - Max Frames: {args.max_frames}")

    # ✅ Loss & Optimizer (Label Smoothing으로 과적합 방지 강화)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)  # 0.2 → 0.1로 조정 (과적합 방지)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=0.1  # Weight Decay 0.1로 강화
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=3
    )

    # 학습
    print(f"\n🚀 간소화된 CNN-BiLSTM-Attention 학습 시작!")
    print(f"📊 동작 변화점 탐지 통합 모델")
    print("="*60)

    best_acc = 0
    patience_counter = 0
    history = []

    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)

    for epoch in range(args.epochs):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_acc, val_preds, val_labels = evaluate(model, val_loader, device)

        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Acc: {val_acc:.2f}%")
        print(f"  LR: {optimizer.param_groups[0]['lr']:.6f}")

        # 기록
        history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_acc': val_acc,
            'lr': optimizer.param_groups[0]['lr']
        })

        # 최고 모델 저장
        if val_acc > best_acc:
            best_acc = val_acc
            patience_counter = 0

            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'model': model,  # 전체 모델 객체도 함께 저장
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'label_encoder': label_encoder,
                'config': vars(args)
            }, output_dir / 'cnn_bilstm_attention_model.pth')

            print(f"  ✅ 최고 모델 저장! (Val Acc: {best_acc:.2f}%)")

            # 상세 분류 리포트 (일정 에포크 후)
            if epoch > 3:
                print(f"\n📊 클래스별 성능:")
                report = classification_report(
                    val_labels, val_preds,
                    target_names=label_encoder.classes_,
                    zero_division=0,
                    output_dict=True
                )

                for class_name in label_encoder.classes_:
                    if class_name in report:
                        precision = report[class_name]['precision']
                        recall = report[class_name]['recall']
                        f1 = report[class_name]['f1-score']
                        print(f"  {class_name:>8}: P={precision:.3f} R={recall:.3f} F1={f1:.3f}")
        else:
            patience_counter += 1
            print(f"  📊 개선 없음 ({patience_counter}/{args.patience})")

            if patience_counter >= args.patience:
                print(f"\n⏹️  Early Stopping!")
                break

        # Learning Rate 스케줄링
        scheduler.step(val_acc)

    # 최종 결과
    print(f"\n" + "="*60)
    print(f"✨ 최고 성능: {best_acc:.2f}%")
    print(f"📁 모델 저장: {output_dir}/cnn_bilstm_attention_model.pth")

    # 혼동행렬 생성
    if best_acc > 50:
        print(f"\n📊 혼동행렬 생성 중...")
        plot_confusion_matrix(val_labels, val_preds, label_encoder.classes_, output_dir)
        print(f"✅ 혼동행렬 저장: {output_dir}/confusion_matrix.png")

    # 학습 기록 저장
    history_df = pd.DataFrame(history)
    history_df.to_csv(output_dir / 'cnn_bilstm_history.csv', index=False)
    print(f"📈 학습 기록 저장: {output_dir}/cnn_bilstm_history.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="간소화된 CNN-BiLSTM-Attention 수화 분류기")

    # 데이터
    parser.add_argument("--data_dir", type=str, default="coordinates_output")
    parser.add_argument("--max_frames", type=int, default=300)

    # 모델 하이퍼파라미터
    parser.add_argument("--cnn_channels", type=int, nargs='+', default=[64, 128, 256])
    parser.add_argument("--lstm_hidden", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.5)

    # 학습 (개선된 기본값들)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=4)  # 8 → 4로 감소
    parser.add_argument("--lr", type=float, default=0.0005)  # 0.001 → 0.0005로 감소
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=8)

    # 시스템
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default="models")

    args = parser.parse_args()
    main(args)
