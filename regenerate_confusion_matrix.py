"""
Confusion Matrix 재생성 스크립트
한글 폰트가 적용된 혼동행렬을 다시 생성합니다.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import platform
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# 한글 폰트 설정 강화
def setup_korean_font():
    """한글 폰트 설정"""
    system = platform.system()

    if system == 'Windows':
        # Windows에서 사용 가능한 한글 폰트들
        korean_fonts = ['Malgun Gothic', 'NanumGothic', 'NanumBarunGothic', 'Gulim', 'Dotum']
    elif system == 'Darwin':  # macOS
        korean_fonts = ['AppleGothic', 'NanumGothic']
    else:  # Linux
        korean_fonts = ['NanumGothic', 'DejaVu Sans']

    # 사용 가능한 폰트 찾기
    available_fonts = [f.name for f in fm.fontManager.ttflist]

    for font in korean_fonts:
        if font in available_fonts:
            plt.rcParams['font.family'] = font
            plt.rcParams['axes.unicode_minus'] = False
            print(f"✅ 한글 폰트 설정: {font}")
            return font

    # 폰트를 찾지 못한 경우
    print("⚠️ 한글 폰트를 찾을 수 없습니다. 기본 폰트를 사용합니다.")
    plt.rcParams['axes.unicode_minus'] = False
    return None

# 폰트 설정 실행
used_font = setup_korean_font()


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

        # (frames, 57, 2) → (frames, 114)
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


class CNN_BiLSTM_Attention(nn.Module):
    """1D-CNN + Bi-LSTM + Attention 하이브리드 모델"""

    def __init__(self, input_size=114, num_classes=7,
                 cnn_channels=[64, 128, 256],
                 lstm_hidden=128,
                 dropout=0.3):
        super().__init__()

        # 🔥 1D-CNN Layers
        self.conv_layers = nn.ModuleList()
        in_channels = input_size

        for out_channels in cnn_channels:
            self.conv_layers.append(nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(),
                nn.MaxPool1d(2, padding=1),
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

        # 📊 Classification Head
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

        # Layer Normalization
        self.layer_norm = nn.LayerNorm(lstm_hidden * 2)

    def forward(self, x):
        # 🔥 1D-CNN
        x = x.transpose(1, 2)

        for conv_layer in self.conv_layers:
            x = conv_layer(x)

        x = x.transpose(1, 2)

        # 🔄 Bi-LSTM
        lstm_out, _ = self.lstm(x)
        lstm_out = self.layer_norm(lstm_out)

        # 🎯 Multi-Head Attention
        attn_out, attention_weights = self.attention(
            lstm_out, lstm_out, lstm_out
        )

        # Global Average Pooling
        context_vector = attn_out.mean(dim=1)

        # 📊 Classification
        output = self.classifier(context_vector)

        return output, attention_weights.mean(dim=1)


def evaluate_model(model, dataloader, device):
    """모델 평가 및 예측 결과 반환"""
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc="평가 중"):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs, _ = model(inputs)

            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return all_labels, all_preds


def plot_improved_confusion_matrix(y_true, y_pred, class_names, output_path, font_name=None):
    """개선된 혼동행렬 생성"""
    cm = confusion_matrix(y_true, y_pred)

    # 정규화된 혼동행렬도 생성
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    # 두 개의 서브플롯 생성
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))

    # 1. 원본 혼동행렬
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names, ax=ax1)
    ax1.set_title('Confusion Matrix (Count)', fontsize=14, pad=20)
    ax1.set_ylabel('실제 (Actual)', fontsize=12)
    ax1.set_xlabel('예측 (Predicted)', fontsize=12)

    # 2. 정규화된 혼동행렬
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names, ax=ax2)
    ax2.set_title('Normalized Confusion Matrix', fontsize=14, pad=20)
    ax2.set_ylabel('실제 (Actual)', fontsize=12)
    ax2.set_xlabel('예측 (Predicted)', fontsize=12)

    # 폰트 정보 추가
    if font_name:
        fig.suptitle(f'수화 인식 혼동행렬 (Font: {font_name})', fontsize=16, y=0.98)
    else:
        fig.suptitle('수화 인식 혼동행렬', fontsize=16, y=0.98)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"✅ 혼동행렬 저장: {output_path}")

    # 성능 통계 출력
    accuracy = np.trace(cm) / np.sum(cm)
    print(f"📊 전체 정확도: {accuracy:.2%}")

    print("\n📊 클래스별 정확도:")
    for i, class_name in enumerate(class_names):
        class_accuracy = cm[i, i] / cm[i].sum() if cm[i].sum() > 0 else 0
        print(f"  {class_name}: {class_accuracy:.2%} ({cm[i, i]}/{cm[i].sum()})")


def main():
    print("🎯 Confusion Matrix 재생성 시작!")
    print("=" * 60)

    # 설정
    data_dir = Path("coordinates_output")
    model_path = Path("models/cnn_bilstm_attention_model.pth")
    output_dir = Path("models")

    # 모델 파일 확인
    if not model_path.exists():
        print(f"❌ 모델 파일을 찾을 수 없습니다: {model_path}")
        return

    # 메타데이터 로드
    metadata_path = data_dir / "metadata.csv"
    if not metadata_path.exists():
        print(f"❌ 메타데이터를 찾을 수 없습니다: {metadata_path}")
        return

    metadata = pd.read_csv(metadata_path)
    print(f"📊 데이터 개수: {len(metadata)}개")

    # 디바이스 설정
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔥 Device: {device}")

    # 모델 로드
    print("\n📥 모델 로딩 중...")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    label_encoder = checkpoint['label_encoder']
    config = checkpoint.get('config', {})

    class_names = label_encoder.classes_
    num_classes = len(class_names)
    print(f"📂 클래스: {list(class_names)}")

    # 레이블 인코딩
    metadata['label_encoded'] = label_encoder.transform(metadata['label'])

    # 모델 초기화
    model = CNN_BiLSTM_Attention(
        input_size=114,
        num_classes=num_classes,
        cnn_channels=config.get('cnn_channels', [64, 128, 256]),
        lstm_hidden=config.get('lstm_hidden', 128),
        dropout=config.get('dropout', 0.3)
    ).to(device)

    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✅ 모델 로드 완료!")

    # 데이터셋 생성 (전체 데이터로)
    dataset = SignDataset(data_dir, metadata, max_frames=300)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=4)

    # 평가 실행
    print("\n🔍 모델 평가 중...")
    y_true, y_pred = evaluate_model(model, dataloader, device)

    # 혼동행렬 생성
    print("\n📊 혼동행렬 생성 중...")
    output_path = output_dir / 'confusion_matrix_korean.png'
    plot_improved_confusion_matrix(y_true, y_pred, class_names, output_path, used_font)

    # 상세 리포트 저장
    print("\n📋 분류 리포트 생성 중...")
    report = classification_report(
        y_true, y_pred,
        target_names=class_names,
        zero_division=0,
        output_dict=True
    )

    report_df = pd.DataFrame(report).transpose()
    report_path = output_dir / 'classification_report_korean.csv'
    report_df.to_csv(report_path, index=True, encoding='utf-8-sig')

    print(f"✅ 분류 리포트 저장: {report_path}")

    # 콘솔에 요약 출력
    print("\n" + "=" * 60)
    print("📊 최종 결과 요약")
    print("=" * 60)

    overall_accuracy = np.sum(np.array(y_true) == np.array(y_pred)) / len(y_true)
    print(f"🎯 전체 정확도: {overall_accuracy:.2%}")

    print(f"\n📁 생성된 파일:")
    print(f"  - 혼동행렬: {output_path}")
    print(f"  - 분류 리포트: {report_path}")

    print(f"\n✨ 완료! 한글이 적용된 혼동행렬이 생성되었습니다.")


if __name__ == "__main__":
    main()
