"""
t-SNE 특징 시각화 스크립트
CNN-BiLSTM-Attention 모델의 특징 공간에서 클래스별 분포를 시각화하여
"무한"과 "미국"이 왜 혼동되는지 분석합니다.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
import platform
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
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
            return font

    print("⚠️ 한글 폰트를 찾을 수 없습니다.")
    plt.rcParams['axes.unicode_minus'] = False
    return None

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
        label_name = row['label']

        return torch.FloatTensor(keypoints), torch.LongTensor([label])[0], label_name, row['id']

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

        return output, attention_weights.mean(dim=1), context_vector

    def extract_features(self, x):
        """특징 벡터 추출 (분류 레이어 이전까지)"""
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

        # Global Average Pooling - 이것이 핵심 특징 벡터
        context_vector = attn_out.mean(dim=1)

        return context_vector, attention_weights.mean(dim=1)


class FeatureAnalyzer:
    """특징 분석 및 t-SNE 시각화"""

    def __init__(self, model_path, data_dir):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🔥 Device: {self.device}")

        # 모델 로드
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        self.label_encoder = checkpoint['label_encoder']
        config = checkpoint.get('config', {})

        self.model = CNN_BiLSTM_Attention(
            input_size=114,
            num_classes=len(self.label_encoder.classes_),
            cnn_channels=config.get('cnn_channels', [64, 128, 256]),
            lstm_hidden=config.get('lstm_hidden', 128),
            dropout=config.get('dropout', 0.3)
        ).to(self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        print(f"✅ 모델 로드 완료!")
        print(f"📊 클래스: {list(self.label_encoder.classes_)}")

    def extract_all_features(self, dataloader):
        """모든 데이터의 특징 벡터 추출"""
        features = []
        labels = []
        label_names = []
        video_ids = []
        predictions = []

        print("🔍 특징 벡터 추출 중...")

        with torch.no_grad():
            for batch_data in tqdm(dataloader, desc="특징 추출"):
                inputs, batch_labels, batch_names, batch_ids = batch_data
                inputs = inputs.to(self.device)

                # 특징 벡터와 예측 결과 둘 다 추출
                feature_vectors, attention_weights = self.model.extract_features(inputs)
                outputs, _, _ = self.model(inputs)

                # 예측 클래스
                _, predicted = outputs.max(1)

                features.append(feature_vectors.cpu().numpy())
                labels.extend(batch_labels.numpy())
                label_names.extend(batch_names)
                video_ids.extend(batch_ids)
                predictions.extend(predicted.cpu().numpy())

        features = np.vstack(features)

        print(f"✅ 특징 추출 완료: {features.shape}")

        return {
            'features': features,
            'true_labels': np.array(labels),
            'label_names': label_names,
            'video_ids': video_ids,
            'predictions': np.array(predictions)
        }

    def create_tsne_visualization(self, data, output_dir, target_classes=None):
        """t-SNE 시각화 생성"""
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)

        features = data['features']
        true_labels = data['true_labels']
        label_names = data['label_names']
        predictions = data['predictions']

        # 특정 클래스만 분석하는 경우
        if target_classes:
            target_indices = [i for i, name in enumerate(label_names)
                            if name in target_classes]
            if not target_indices:
                print(f"❌ 지정된 클래스를 찾을 수 없습니다: {target_classes}")
                return

            features = features[target_indices]
            true_labels = true_labels[target_indices]
            label_names = [label_names[i] for i in target_indices]
            predictions = predictions[target_indices]

            print(f"🎯 분석 대상: {target_classes} ({len(features)}개 샘플)")

        # 특징 표준화
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)

        # t-SNE 실행
        print("🔮 t-SNE 실행 중... (시간이 걸릴 수 있습니다)")
        tsne = TSNE(
            n_components=2,
            perplexity=min(30, len(features) // 4),
            max_iter=1000,  # n_iter -> max_iter로 변경
            random_state=42,
            init='pca'
        )

        features_2d = tsne.fit_transform(features_scaled)
        print("✅ t-SNE 완료!")

        # 시각화 생성
        self._plot_tsne_results(
            features_2d, true_labels, label_names, predictions,
            output_dir, target_classes
        )

        # 혼동 분석
        if target_classes and len(target_classes) == 2:
            self._analyze_confusion(
                features_2d, true_labels, label_names, predictions,
                target_classes, output_dir
            )

    def _plot_tsne_results(self, features_2d, true_labels, label_names,
                          predictions, output_dir, target_classes):
        """t-SNE 결과 시각화"""

        # 1. 전체 클래스 분포
        plt.figure(figsize=(15, 5))

        # 서브플롯 1: 실제 라벨별 분포
        plt.subplot(1, 3, 1)
        unique_classes = list(set(label_names))
        colors = plt.cm.Set3(np.linspace(0, 1, len(unique_classes)))

        for i, class_name in enumerate(unique_classes):
            mask = np.array(label_names) == class_name
            plt.scatter(
                features_2d[mask, 0], features_2d[mask, 1],
                c=[colors[i]], label=class_name, alpha=0.7, s=50
            )

        plt.title('실제 라벨별 분포')
        plt.xlabel('t-SNE 1')
        plt.ylabel('t-SNE 2')
        plt.legend()
        plt.grid(True, alpha=0.3)

        # 서브플롯 2: 예측 결과별 분포
        plt.subplot(1, 3, 2)
        class_to_idx = {name: i for i, name in enumerate(self.label_encoder.classes_)}

        for i, class_name in enumerate(unique_classes):
            pred_mask = predictions == class_to_idx[class_name]
            plt.scatter(
                features_2d[pred_mask, 0], features_2d[pred_mask, 1],
                c=[colors[i]], label=f'예측: {class_name}', alpha=0.7, s=50
            )

        plt.title('예측 라벨별 분포')
        plt.xlabel('t-SNE 1')
        plt.ylabel('t-SNE 2')
        plt.legend()
        plt.grid(True, alpha=0.3)

        # 서브플롯 3: 오분류 하이라이트
        plt.subplot(1, 3, 3)

        # 정분류
        correct_mask = np.array([
            class_to_idx[name] == pred
            for name, pred in zip(label_names, predictions)
        ])

        plt.scatter(
            features_2d[correct_mask, 0], features_2d[correct_mask, 1],
            c='green', label='정분류', alpha=0.6, s=30
        )

        # 오분류
        plt.scatter(
            features_2d[~correct_mask, 0], features_2d[~correct_mask, 1],
            c='red', label='오분류', alpha=0.8, s=80, marker='x'
        )

        plt.title('분류 정확도')
        plt.xlabel('t-SNE 1')
        plt.ylabel('t-SNE 2')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.tight_layout()

        if target_classes:
            filename = f"tsne_analysis_{'_'.join(target_classes)}.png"
        else:
            filename = "tsne_analysis_all_classes.png"

        plt.savefig(output_dir / filename, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ t-SNE 시각화 저장: {output_dir / filename}")

    def _analyze_confusion(self, features_2d, true_labels, label_names,
                          predictions, target_classes, output_dir):
        """두 클래스 간 혼동 상세 분석"""

        class_to_idx = {name: i for i, name in enumerate(self.label_encoder.classes_)}

        # 각 클래스별 통계
        analysis_results = {}

        for class_name in target_classes:
            class_mask = np.array(label_names) == class_name
            class_features = features_2d[class_mask]
            class_preds = predictions[class_mask]

            # 정분류/오분류 분석
            correct_preds = class_preds == class_to_idx[class_name]
            accuracy = np.mean(correct_preds)

            # 오분류된 샘플들이 어느 클래스로 예측되었는지
            wrong_preds = class_preds[~correct_preds]
            wrong_classes = [self.label_encoder.classes_[pred] for pred in wrong_preds]

            analysis_results[class_name] = {
                'total_samples': len(class_features),
                'accuracy': accuracy,
                'wrong_predictions': wrong_classes,
                'feature_center': np.mean(class_features, axis=0),
                'feature_std': np.std(class_features, axis=0)
            }

        # 클래스 간 거리 분석
        centers = [analysis_results[cls]['feature_center'] for cls in target_classes]
        distance = np.linalg.norm(centers[0] - centers[1])

        # 결과 저장 및 출력
        print(f"\n{'='*60}")
        print(f"🔍 '{target_classes[0]}' vs '{target_classes[1]}' 혼동 분석")
        print(f"{'='*60}")

        for class_name in target_classes:
            result = analysis_results[class_name]
            print(f"\n📊 {class_name}:")
            print(f"  - 총 샘플: {result['total_samples']}개")
            print(f"  - 정확도: {result['accuracy']:.2%}")

            if result['wrong_predictions']:
                from collections import Counter
                wrong_counter = Counter(result['wrong_predictions'])
                print(f"  - 오분류 → {dict(wrong_counter)}")

        print(f"\n🔍 클래스 간 특징 공간 거리: {distance:.3f}")

        if distance < 1.0:
            print("⚠️  매우 가까운 거리 - 특징이 매우 유사함")
        elif distance < 2.0:
            print("⚠️  가까운 거리 - 특징이 유사함")
        else:
            print("✅ 적당한 거리 - 특징이 구별됨")

        # 분석 결과를 CSV로 저장
        analysis_df = pd.DataFrame.from_dict(analysis_results, orient='index')
        analysis_df.to_csv(output_dir / f"confusion_analysis_{'_'.join(target_classes)}.csv")

        print(f"\n✅ 상세 분석 결과 저장: confusion_analysis_{'_'.join(target_classes)}.csv")


def main():
    print("🎯 t-SNE 특징 시각화 시작!")
    print("="*60)

    # 설정
    data_dir = Path("coordinates_output")
    model_path = Path("models/cnn_bilstm_attention_model.pth")
    output_dir = Path("models/tsne_analysis")

    # 파일 확인
    if not model_path.exists():
        print(f"❌ 모델 파일을 찾을 수 없습니다: {model_path}")
        return

    if not (data_dir / "metadata.csv").exists():
        print(f"❌ 메타데이터를 찾을 수 없습니다: {data_dir}/metadata.csv")
        return

    # 메타데이터 로드
    metadata = pd.read_csv(data_dir / "metadata.csv")
    print(f"📊 총 데이터: {len(metadata)}개")
    print(f"📂 클래스: {list(metadata['label'].unique())}")

    # 분석기 초기화
    analyzer = FeatureAnalyzer(model_path, data_dir)

    # 레이블 인코딩
    metadata['label_encoded'] = analyzer.label_encoder.transform(metadata['label'])

    # 데이터셋 준비
    dataset = SignDataset(data_dir, metadata, max_frames=300)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=4)

    # 특징 추출
    print(f"\n🔍 모든 데이터의 특징 벡터 추출 중...")
    feature_data = analyzer.extract_all_features(dataloader)

    # 1. 전체 클래스 t-SNE 분석
    print(f"\n📊 전체 클래스 t-SNE 분석...")
    analyzer.create_tsne_visualization(feature_data, output_dir)

    # 2. "무한" vs "미국" 집중 분석
    print(f"\n🎯 '무한' vs '미국' 집중 분석...")
    analyzer.create_tsne_visualization(
        feature_data, output_dir, target_classes=['무한', '미국']
    )

    # 3. 다른 혼동되기 쉬운 클래스들도 분석
    print(f"\n🔍 기타 클래스 쌍 분석...")

    # 혼동행렬에서 높은 오분류를 보이는 다른 클래스 쌍들도 분석
    other_pairs = [
        ['수학', '월세'],  # 예시
        ['미국', '일요일'],  # 예시
    ]

    for pair in other_pairs:
        # 해당 클래스들이 실제로 존재하는지 확인
        if all(cls in metadata['label'].values for cls in pair):
            print(f"  📊 '{pair[0]}' vs '{pair[1]}' 분석...")
            analyzer.create_tsne_visualization(
                feature_data, output_dir, target_classes=pair
            )

    print(f"\n" + "="*60)
    print(f"✨ t-SNE 분석 완료!")
    print(f"📁 결과 저장 위치: {output_dir}")
    print(f"📊 생성된 파일들:")
    if output_dir.exists():
        for file in output_dir.glob("*.png"):
            print(f"  - {file.name}")
        for file in output_dir.glob("*.csv"):
            print(f"  - {file.name}")
    print("="*60)


if __name__ == "__main__":
    main()
