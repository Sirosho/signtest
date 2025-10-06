# =============================================
# CNN-BiLSTM-Attention 모델 테스트 스크립트
# =============================================
# 기본 테스트:
#   python test_model.py --model_path models/cnn_bilstm_attention_model.pth --test_dir test_videos
# 주요 옵션:
#   --model_path      # 학습된 모델 경로
#   --test_dir        # 테스트 비디오 디렉토리 (기본: test_videos)
#   --max_frames 300  # 시퀀스 최대 길이 (학습 시와 동일해야 함)
#   --confidence 0.5  # 예측 신뢰도 임계값
#   --output_dir      # 결과 저장 디렉토리
# =============================================
# 코드 설명 (학습 모델 개선사항 반영)
# =============================================
# - 배치 크기 4, Learning Rate 0.0005로 안정적 학습 적용
# - Label Smoothing 0.1로 과적합 방지 개선
# - Final Hidden State 제거로 단순화된 구조 사용
# - test_videos 디렉토리의 로컬 비디오에서 좌표를 실시간 추출합니다.
# - 학습된 CNN-BiLSTM-Attention 모델로 수화 단어를 예측합니다.
# - 좌표 추출 방식은 학습 시와 동일 (coordinate_extractor.py와 같은 로직)
# - 예측 결과, 신뢰도, Attention 가중치 등을 출력합니다.
# - 결과를 CSV 파일로 저장하여 분석 가능합니다.
# =============================================

"""
학습된 CNN-BiLSTM-Attention 모델 테스트 스크립트
test_videos 디렉토리의 로컬 비디오로 수화 단어 예측

주요 특징:
- 실시간 좌표 추출 및 예측
- 학습 시와 동일한 좌표 처리 방식 사용
- 예측 결과 및 신뢰도 출력
- Attention 가중치 시각화 (선택적)
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from pathlib import Path
import cv2
import mediapipe as mp
import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import platform
from sklearn.preprocessing import LabelEncoder

# PyTorch 2.6+ 호환성을 위한 안전한 글로벌 설정
torch.serialization.add_safe_globals([LabelEncoder])

# 한글 폰트 설정
def setup_korean_font():
    """한글 폰트 설정"""
    system = platform.system()
    if system == 'Windows':
        korean_fonts = ['Malgun Gothic', 'NanumGothic', 'NanumBarunGothic']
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

setup_korean_font()


class CoordinateExtractor:
    """좌표 추출기 (학습 시와 동일한 로직)"""

    def __init__(self):
        self.mp_holistic = mp.solutions.holistic
        self.holistic = self.mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        # 학습 시와 동일한 Pose 인덱스
        self.pose_indices = [11, 12, 13, 14, 15, 16]  # 어깨, 팔꿈치, 손목

    def _smooth_z_coordinates(self, z_sequence):
        """Z축 좌표 이동평균(3프레임) 필터"""
        if len(z_sequence) < 3:
            return z_sequence
        smoothed = []
        for i in range(len(z_sequence)):
            if i == 0 or i == len(z_sequence) - 1:
                smoothed.append(z_sequence[i])
            else:
                avg = (z_sequence[i-1] + z_sequence[i] + z_sequence[i+1]) / 3
                smoothed.append(avg)
        return smoothed

    def extract_from_video(self, video_path: str) -> np.ndarray:
        """비디오에서 좌표 추출 (학습 시와 동일한 방식, Z축 평활화 포함)"""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"비디오를 열 수 없습니다: {video_path}")
        frames_data = []
        while True:
            success, frame = cap.read()
            if not success:
                break
            coords = self._process_frame(frame)
            if coords:
                frames_data.append(coords)
        cap.release()
        if len(frames_data) == 0:
            raise ValueError("좌표를 추출할 수 없습니다")
        frames_data = np.array(frames_data)  # (frames, 49, 3)
        # === Z축 평활화 적용 ===
        for landmark_idx in range(frames_data.shape[1]):
            z_seq = frames_data[:, landmark_idx, 2]
            smoothed_z = self._smooth_z_coordinates(z_seq)
            frames_data[:, landmark_idx, 2] = smoothed_z
        return frames_data

    def _process_frame(self, frame: np.ndarray) -> list:
        """프레임 처리 (학습 시와 동일한 로직)"""
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False
        results = self.holistic.process(image_rgb)

        if not hasattr(results, 'pose_landmarks') or results.pose_landmarks is None:
            return []

        pose_landmarks = results.pose_landmarks.landmark

        # 기준점: 어깨 중심 + 코 평균 (학습 시와 동일)
        left_shoulder = pose_landmarks[11]
        right_shoulder = pose_landmarks[12]
        nose = pose_landmarks[0]
        shoulder_center_x = (left_shoulder.x + right_shoulder.x) / 2
        shoulder_center_y = (left_shoulder.y + right_shoulder.y) / 2
        shoulder_center_z = (left_shoulder.z + right_shoulder.z) / 2
        stable_center_x = (shoulder_center_x + nose.x) / 2
        stable_center_y = (shoulder_center_y + nose.y) / 2
        stable_center_z = (shoulder_center_z + nose.z) / 2

        normalization_scale = 0.3
        keypoints = []

        # Pose 3D 상대좌표 (Z축 감쇠)
        for idx in self.pose_indices:
            lm = pose_landmarks[idx]
            rel_x = (lm.x - stable_center_x) / normalization_scale
            rel_y = (lm.y - stable_center_y) / normalization_scale
            rel_z = ((lm.z - stable_center_z) / normalization_scale) * 0.7
            keypoints.append([rel_x, rel_y, rel_z])

        # 왼손
        left_wrist_pos = None
        if hasattr(results, 'left_hand_landmarks') and results.left_hand_landmarks:
            hand_landmarks = results.left_hand_landmarks.landmark
            wrist = hand_landmarks[0]
            wrist_rel_x = (wrist.x - stable_center_x) / normalization_scale
            wrist_rel_y = (wrist.y - stable_center_y) / normalization_scale
            wrist_rel_z = ((wrist.z - stable_center_z) / normalization_scale) * 0.7
            left_wrist_pos = [wrist_rel_x, wrist_rel_y, wrist_rel_z]
            keypoints.append(left_wrist_pos)

            for i in range(1, 21):
                finger_lm = hand_landmarks[i]
                finger_rel_x = (finger_lm.x - wrist.x) / normalization_scale
                finger_rel_y = (finger_lm.y - wrist.y) / normalization_scale
                finger_rel_z = ((finger_lm.z - wrist.z) / normalization_scale) * 0.6
                keypoints.append([finger_rel_x, finger_rel_y, finger_rel_z])
        else:
            keypoints.extend([[0.0, 0.0, 0.0]] * 21)

        # 오른손
        right_wrist_pos = None
        if hasattr(results, 'right_hand_landmarks') and results.right_hand_landmarks:
            hand_landmarks = results.right_hand_landmarks.landmark
            wrist = hand_landmarks[0]
            wrist_rel_x = (wrist.x - stable_center_x) / normalization_scale
            wrist_rel_y = (wrist.y - stable_center_y) / normalization_scale
            wrist_rel_z = ((wrist.z - stable_center_z) / normalization_scale) * 0.7
            right_wrist_pos = [wrist_rel_x, wrist_rel_y, wrist_rel_z]
            keypoints.append(right_wrist_pos)

            for i in range(1, 21):
                finger_lm = hand_landmarks[i]
                finger_rel_x = (finger_lm.x - wrist.x) / normalization_scale
                finger_rel_y = (finger_lm.y - wrist.y) / normalization_scale
                finger_rel_z = ((finger_lm.z - wrist.z) / normalization_scale) * 0.6
                keypoints.append([finger_rel_x, finger_rel_y, finger_rel_z])
        else:
            keypoints.extend([[0.0, 0.0, 0.0]] * 21)

        # 양손 손목 3D 상대거리 추가
        if left_wrist_pos and right_wrist_pos:
            hand_distance = [
                right_wrist_pos[0] - left_wrist_pos[0],
                right_wrist_pos[1] - left_wrist_pos[1],
                right_wrist_pos[2] - left_wrist_pos[2]
            ]
            keypoints.append(hand_distance)
        else:
            keypoints.append([0.0, 0.0, 0.0])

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
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len]


class CNN_BiLSTM_Attention(nn.Module):
    """간소화된 CNN-BiLSTM-Attention 모델 (동작 변화점 탐지 통합)"""
    def __init__(self, input_size=147, num_classes=7, cnn_channels=None, lstm_hidden=128, dropout=0.5):
        if cnn_channels is None:
            cnn_channels = [64, 128, 256]
        super().__init__()
        self.conv_layers = nn.ModuleList()
        in_channels = input_size
        for out_channels in cnn_channels:
            self.conv_layers.append(nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(),
                nn.Dropout(dropout * 0.5)
            ))
            in_channels = out_channels
        self.lstm = nn.LSTM(
            input_size=cnn_channels[-1],
            hidden_size=lstm_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout
        )
        self.attention = nn.MultiheadAttention(
            embed_dim=lstm_hidden * 2,
            num_heads=8,
            dropout=dropout,
            batch_first=True
        )
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )
        self.layer_norm = nn.LayerNorm(lstm_hidden * 2)
        self.temporal_weight = nn.Parameter(torch.tensor(0.1))
        self.change_detector = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        self.pos_encoding = PositionalEncoding(d_model=lstm_hidden * 2, max_len=500)
    def forward(self, x):
        batch_size, seq_len, features = x.size()
        x_cnn = x.transpose(1, 2)
        for conv_layer in self.conv_layers:
            x_cnn = conv_layer(x_cnn)
        x_cnn = x_cnn.transpose(1, 2)
        lstm_out, _ = self.lstm(x_cnn)
        lstm_out = self.layer_norm(lstm_out)
        lstm_out = self.pos_encoding(lstm_out)
        change_scores = self.change_detector(lstm_out).squeeze(-1)
        attn_out, attn_weights = self.attention(lstm_out, lstm_out, lstm_out)
        change_weights = change_scores.unsqueeze(-1) * self.temporal_weight
        weighted_attn = attn_out * (1 + change_weights)
        context_vector = weighted_attn.mean(dim=1)
        output = self.classifier(context_vector)
        return output, attn_weights.mean(dim=1), change_scores


class SignLanguagePredictor:
    """수화 예측기 (저장된 전체 모델 객체 직접 사용)"""

    def __init__(self, model_path: str, device: str = 'auto'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else torch.device(device)
        print(f"🔥 모델 로딩: {model_path}")
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        self.model = checkpoint['model']  # 전체 모델 객체 직접 사용
        self.model = self.model.to(self.device)
        self.model.eval()
        self.label_encoder = checkpoint['label_encoder']
        self.config = checkpoint['config']
        self.max_frames = self.config['max_frames']
        print(f"✅ 모델 로드 완료!")
        print(f"  - Device: {self.device}")
        print(f"  - Classes: {list(self.label_encoder.classes_)}")
        print(f"  - Max Frames: {self.max_frames}")

        # 좌표 추출기
        self.extractor = CoordinateExtractor()

    def preprocess_keypoints(self, keypoints: np.ndarray) -> torch.Tensor:
        """좌표 전처리 (학습 시와 동일)"""
        # (frames, 49, 3) → (frames, 147)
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

        return torch.FloatTensor(keypoints).unsqueeze(0).to(self.device)

    def predict_video(self, video_path: str) -> dict:
        """비디오 예측"""
        try:
            # 좌표 추출
            print(f"📹 좌표 추출 중: {Path(video_path).name}")
            keypoints = self.extractor.extract_from_video(video_path)

            # 전처리
            input_tensor = self.preprocess_keypoints(keypoints)

            # 예측
            with torch.no_grad():
                outputs, _, _ = self.model(input_tensor)
                probabilities = torch.softmax(outputs, dim=1)
                predicted_class = torch.argmax(probabilities, dim=1).cpu().numpy()[0]
                confidence = probabilities[0, predicted_class].cpu().numpy()
                predicted_label = self.label_encoder.inverse_transform([predicted_class])[0]

            return {
                'video_path': str(video_path),
                'video_name': Path(video_path).name,
                'predicted_class': int(predicted_class),
                'predicted_label': predicted_label,
                'confidence': float(confidence),
                'all_probabilities': probabilities.cpu().numpy()[0].tolist(),
                'extracted_frames': keypoints.shape[0]
            }

        except Exception as e:
            return {
                'video_path': str(video_path),
                'video_name': Path(video_path).name,
                'error': str(e),
                'predicted_label': 'ERROR',
                'confidence': 0.0
            }


def get_test_videos(test_dir: str) -> list:
    """테스트 비디오 목록 가져오기"""
    test_path = Path(test_dir)
    if not test_path.exists():
        raise FileNotFoundError(f"테스트 디렉토리가 없습니다: {test_dir}")

    video_extensions = ['.mp4', '.mov', '.MP4', '.MOV', '.avi', '.AVI']
    videos = []

    for file_path in test_path.glob("*"):
        if file_path.suffix in video_extensions:
            videos.append(file_path)

    videos.sort(key=lambda x: x.name)
    return videos


def plot_attention_weights(attention_weights, change_scores, video_name, output_dir):
    """Attention 가중치 시각화"""
    if attention_weights is None or change_scores is None:
        return

    plt.figure(figsize=(15, 8))

    # Attention weights
    plt.subplot(2, 1, 1)
    plt.plot(attention_weights.mean(axis=0))  # 평균 attention
    plt.title(f'{video_name} - Attention Weights')
    plt.ylabel('Attention Score')
    plt.grid(True, alpha=0.3)

    # Change scores
    plt.subplot(2, 1, 2)
    plt.plot(change_scores[0])  # 첫 번째 배치
    plt.title(f'{video_name} - Change Detection Scores')
    plt.xlabel('Frame')
    plt.ylabel('Change Score')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / f"{Path(video_name).stem}_attention.png", dpi=300, bbox_inches='tight')
    plt.close()


def main(args):
    # 출력 디렉토리 생성
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)

    # 예측기 초기화
    predictor = SignLanguagePredictor(args.model_path)

    # 테스트 비디오 목록
    test_videos = get_test_videos(args.test_dir)
    print(f"\n📂 테스트 비디오: {len(test_videos)}개")
    for video in test_videos[:5]:  # 처음 5개만 출력
        print(f"  - {video.name}")
    if len(test_videos) > 5:
        print(f"  ... 외 {len(test_videos)-5}개")

    # 예측 실행
    print(f"\n🚀 예측 시작!")
    print("="*60)

    results = []
    correct_predictions = 0
    total_predictions = 0

    for video_path in tqdm(test_videos, desc="예측 중"):
        result = predictor.predict_video(video_path)
        results.append(result)

        # 실제 라벨 추출 (파일명에서)
        # 예: "무한_1.mp4" 또는 "무한.mp4" → "무한"
        video_name = video_path.stem
        actual_label = video_name.split('_')[0]

        # 한글-영어 매핑 (필요시)
        label_mapping = {
            'america': '미국',
            'infinity': '무한',
            'math': '수학',
            'monthlyRent': '월세',
            'sunday': '일요일'
        }
        actual_label = label_mapping.get(actual_label, actual_label)

        if 'error' not in result:
            predicted_label = result['predicted_label']
            confidence = result['confidence']

            # 정확도 계산
            is_correct = predicted_label == actual_label
            if is_correct:
                correct_predictions += 1
            total_predictions += 1

            # 결과 출력
            status = "✅" if is_correct else "❌"
            print(f"{status} {video_path.name}")
            print(f"  실제: {actual_label} | 예측: {predicted_label} | 신뢰도: {confidence:.3f}")

            # Attention 가중치 시각화 (높은 신뢰도만)
            if args.save_attention and confidence > 0.7:
                plot_attention_weights(
                    result.get('attention_weights'),
                    result.get('change_scores'),
                    video_path.name,
                    output_dir
                )
        else:
            print(f"❌ {video_path.name}")
            print(f"  오류: {result['error']}")

        # 결과에 실제 라벨 추가
        result['actual_label'] = actual_label
        result['is_correct'] = is_correct if 'error' not in result else False

    # 전체 정확도
    if total_predictions > 0:
        accuracy = correct_predictions / total_predictions * 100
        print(f"\n" + "="*60)
        print(f"📊 테스트 결과:")
        print(f"  - 전체 비디오: {len(test_videos)}개")
        print(f"  - 성공적 예측: {total_predictions}개")
        print(f"  - 정확한 예측: {correct_predictions}개")
        print(f"  - 정확도: {accuracy:.2f}%")

    # 결과 저장
    results_df = pd.DataFrame(results)
    csv_path = output_dir / 'test_results.csv'
    results_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"📁 결과 저장: {csv_path}")

    # 클래스별 성능 분석
    if total_predictions > 0:
        print(f"\n📊 클래스별 성능:")
        class_results = {}
        for _, row in results_df.iterrows():
            if 'error' not in row or pd.isna(row.get('error')):
                actual = row['actual_label']
                predicted = row['predicted_label']

                if actual not in class_results:
                    class_results[actual] = {'total': 0, 'correct': 0}

                class_results[actual]['total'] += 1
                if actual == predicted:
                    class_results[actual]['correct'] += 1

        for class_name, stats in class_results.items():
            if stats['total'] > 0:
                class_acc = stats['correct'] / stats['total'] * 100
                print(f"  {class_name:>8}: {stats['correct']}/{stats['total']} ({class_acc:.1f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CNN-BiLSTM-Attention 모델 테스트")

    # 필수 인자
    parser.add_argument("--model_path", type=str, required=True, help="학습된 모델 경로")
    parser.add_argument("--test_dir", type=str, default="test_videos", help="테스트 비디오 디렉토리")

    # 선택 인자
    parser.add_argument("--max_frames", type=int, default=300, help="최대 프레임 수")
    parser.add_argument("--confidence", type=float, default=0.5, help="신뢰도 임계값")
    parser.add_argument("--output_dir", type=str, default="test_results", help="결과 저장 디렉토리")
    parser.add_argument("--save_attention", action="store_true", help="Attention 가중치 시각화 저장")

    args = parser.parse_args()
    main(args)
