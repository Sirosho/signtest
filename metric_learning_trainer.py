"""
Metric Learning (Triplet Loss) + Bi-LSTM + Attention
파일 저장 방식 (좌표 증강)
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
import random
from augmentation import SignAugmentation
import argparse


class TripletDataset(Dataset):
    """Triplet Loss용 데이터셋"""

    def __init__(self, data_dir, metadata_df, max_frames=150, augment=True):
        self.data_dir = Path(data_dir)
        self.metadata_df = metadata_df
        self.max_frames = max_frames
        self.augment = augment
        self.augmenter = SignAugmentation(max_frames) if augment else None

        # 레이블별 인덱스
        self.label_to_indices = {}
        for idx, row in metadata_df.iterrows():
            label = row['label_encoded']
            if label not in self.label_to_indices:
                self.label_to_indices[label] = []
            self.label_to_indices[label].append(idx)

    def __len__(self):
        return len(self.metadata_df)

    def __getitem__(self, idx):
        # Anchor
        anchor_row = self.metadata_df.iloc[idx]
        anchor = self._load_and_process(anchor_row)
        label = anchor_row['label_encoded']

        # Positive (증강)
        if self.augment:
            positive = self.augmenter.augment(anchor.copy())
        else:
            positive = anchor.copy()

        # Negative (다른 클래스)
        negative_label = random.choice([l for l in self.label_to_indices.keys() if l != label])
        negative_idx = random.choice(self.label_to_indices[negative_label])
        negative_row = self.metadata_df.iloc[negative_idx]
        negative = self._load_and_process(negative_row)

        return (
            torch.FloatTensor(anchor),
            torch.FloatTensor(positive),
            torch.FloatTensor(negative)
        )

    def _load_and_process(self, row):
        """좌표 로드 및 전처리"""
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


class EmbeddingNet(nn.Module):
    """Bi-LSTM + Attention 임베딩 네트워크"""

    def __init__(self, input_size=114, hidden_size=256, embedding_size=128, num_layers=2, dropout=0.3):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )

        # Attention
        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

        # Embedding Head
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, embedding_size)
        )

    def forward(self, x):
        # x: (batch, seq_len, features)
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden*2)

        # Attention
        attention_weights = torch.softmax(self.attention(lstm_out), dim=1)
        context = torch.sum(attention_weights * lstm_out, dim=1)

        # Embedding
        embedding = self.fc(context)

        # L2 Normalization (중요!)
        embedding = F.normalize(embedding, p=2, dim=1)

        return embedding


class TripletLoss(nn.Module):
    """Triplet Loss"""

    def __init__(self, margin=0.5):
        super().__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative):
        pos_dist = F.pairwise_distance(anchor, positive)
        neg_dist = F.pairwise_distance(anchor, negative)

        # Triplet Loss
        loss = F.relu(pos_dist - neg_dist + self.margin)

        return loss.mean()


def train_epoch(model, dataloader, criterion, optimizer, device):
    """1 에포크 학습"""
    model.train()
    total_loss = 0
    pos_dists = []
    neg_dists = []

    for anchor, positive, negative in tqdm(dataloader, desc="Training"):
        anchor = anchor.to(device)
        positive = positive.to(device)
        negative = negative.to(device)

        optimizer.zero_grad()

        # Forward
        anchor_emb = model(anchor)
        positive_emb = model(positive)
        negative_emb = model(negative)

        # Loss
        loss = criterion(anchor_emb, positive_emb, negative_emb)
        loss.backward()

        # Gradient Clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        total_loss += loss.item()

        # 거리 기록
        with torch.no_grad():
            pos_dists.append(F.pairwise_distance(anchor_emb, positive_emb).mean().item())
            neg_dists.append(F.pairwise_distance(anchor_emb, negative_emb).mean().item())

    avg_loss = total_loss / len(dataloader)
    avg_pos_dist = np.mean(pos_dists)
    avg_neg_dist = np.mean(neg_dists)

    return avg_loss, avg_pos_dist, avg_neg_dist


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔥 Device: {device}")

    # 데이터 로드
    data_dir = Path(args.data_dir)
    metadata = pd.read_csv(data_dir / "metadata.csv")

    print(f"\n📊 데이터 정보:")
    print(f"  - 총 영상 수: {len(metadata)}개")
    print(f"  - 단어 종류: {metadata['label'].nunique()}개")

    # 레이블 인코딩
    from sklearn.preprocessing import LabelEncoder
    label_encoder = LabelEncoder()
    metadata['label_encoded'] = label_encoder.fit_transform(metadata['label'])

    # 데이터셋
    dataset = TripletDataset(
        data_dir,
        metadata,
        max_frames=args.max_frames,
        augment=args.augment
    )

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )

    # 모델
    model = EmbeddingNet(
        input_size=114,
        hidden_size=args.hidden_size,
        embedding_size=args.embedding_size,
        num_layers=args.num_layers,
        dropout=args.dropout
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n🧠 모델 정보:")
    print(f"  - 파라미터 수: {total_params:,}개 ({total_params/1e6:.1f}M)")
    print(f"  - 아키텍처: Bi-LSTM + Attention")
    print(f"  - 임베딩 차원: {args.embedding_size}")

    # Loss & Optimizer
    criterion = TripletLoss(margin=args.margin)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    # 학습
    print(f"\n🚀 학습 시작 ({args.epochs} 에포크, Early Stopping: {args.patience})")
    print("="*60)

    best_loss = float('inf')
    patience_counter = 0  # Early Stopping 카운터
    history = []

    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)

    for epoch in range(args.epochs):
        loss, pos_dist, neg_dist = train_epoch(model, dataloader, criterion, optimizer, device)
        scheduler.step()

        margin_gap = neg_dist - pos_dist

        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print(f"  Loss: {loss:.4f}")
        print(f"  Pos Distance: {pos_dist:.4f}")
        print(f"  Neg Distance: {neg_dist:.4f}")
        print(f"  Margin Gap: {margin_gap:.4f} (목표: {args.margin}+)")

        # 기록
        history.append({
            'epoch': epoch + 1,
            'loss': loss,
            'pos_dist': pos_dist,
            'neg_dist': neg_dist,
            'margin_gap': margin_gap
        })

        # 최고 모델 저장 및 Early Stopping 체크
        if loss < best_loss:
            best_loss = loss
            patience_counter = 0  # 개선되면 카운터 리셋
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': loss,
                'label_encoder': label_encoder,
                'config': vars(args)
            }, output_dir / 'metric_model.pth')
            print(f"  ✅ 최고 모델 저장!")
        else:
            patience_counter += 1
            print(f"  📊 개선 없음 ({patience_counter}/{args.patience})")

            # Early Stopping 체크
            if patience_counter >= args.patience:
                print(f"\n⏹️  Early Stopping! {args.patience} 에포크 동안 개선 없음")
                print(f"  최고 성능: Loss {best_loss:.4f}")
                break

    # 학습 기록 저장 (CSV)
    history_df = pd.DataFrame(history)
    history_df.to_csv(output_dir / 'history.csv', index=False, encoding='utf-8-sig')

    print("\n" + "="*60)
    print(f"✨ 학습 완료!")
    print(f"📁 모델 저장 위치: {output_dir}")
    print(f"📊 최종 Loss: {best_loss:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Metric Learning for Sign Language")

    # 데이터
    parser.add_argument("--data_dir", type=str, default="coordinates_output")
    parser.add_argument("--max_frames", type=int, default=300)  # 220 → 300으로 증가 (100% 커버)
    parser.add_argument("--augment", type=bool, default=True)

    # 모델
    parser.add_argument("--hidden_size", type=int, default=256)
    parser.add_argument("--embedding_size", type=int, default=256)  # 128 → 256으로 증가
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)

    # 학습
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--margin", type=float, default=0.8)  # 0.5 → 0.8로 증가
    parser.add_argument("--patience", type=int, default=5)  # Early Stopping 추가

    # 시스템
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--output_dir", type=str, default="models")

    args = parser.parse_args()
    main(args)
