"""
로컬 영상 파일로 모델 테스트

사용법:
1. 인식 모드: python local_test.py --mode recognize --video test_videos/my_video.mp4
2. 퀴즈 모드: python local_test.py --mode quiz --video test_videos/my_video.mp4 --answer "안녕하세요"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path
import argparse
import pandas as pd


class EmbeddingNet(nn.Module):
    """Bi-LSTM + Attention (학습 시와 동일)"""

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

        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, embedding_size)
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        attention_weights = torch.softmax(self.attention(lstm_out), dim=1)
        context = torch.sum(attention_weights * lstm_out, dim=1)
        embedding = self.fc(context)
        embedding = F.normalize(embedding, p=2, dim=1)
        return embedding


class CoordinateExtractor:
    """MediaPipe로 좌표 추출"""

    def __init__(self):
        self.mp_holistic = mp.solutions.holistic
        self.holistic = self.mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.pose_indices = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]

    def extract_from_video(self, video_path, max_frames=150):
        """영상에서 좌표 추출 (FPS 자동 조정)"""
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"영상을 열 수 없습니다: {video_path}")

        # FPS 확인 및 frame_skip 자동 계산
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        target_fps = 30.0

        # 반올림하여 frame_skip 계산
        frame_skip = max(1, round(original_fps / target_fps))

        print(f"영상 FPS: {original_fps:.2f}, frame_skip: {frame_skip}, 목표: ~{target_fps}fps")

        keypoints_list = []
        frame_count = 0

        print(f"영상 처리 중... (최대 {max_frames}프레임)")

        while len(keypoints_list) < max_frames:
            success, frame = cap.read()
            if not success:
                break

            if frame_count % frame_skip == 0:
                keypoints = self._process_frame(frame)
                if keypoints is not None:
                    keypoints_list.append(keypoints)
                    if len(keypoints_list) % 10 == 0:
                        print(f"  진행: {len(keypoints_list)}/{max_frames}")

            frame_count += 1

        cap.release()

        if len(keypoints_list) == 0:
            raise ValueError("좌표를 추출할 수 없습니다. 사람이 감지되지 않았습니다.")

        actual_fps = len(keypoints_list) / (frame_count / original_fps) if frame_count > 0 else 0
        print(f"  완료! 총 {frame_count}프레임 중 {len(keypoints_list)}프레임 추출 (실제 {actual_fps:.1f}fps)")

        # (frames, 57, 2) → (frames, 114)
        keypoints = np.array(keypoints_list)
        keypoints = keypoints.reshape(keypoints.shape[0], -1)

        # 패딩
        if keypoints.shape[0] < max_frames:
            pad_size = max_frames - keypoints.shape[0]
            keypoints = np.vstack([keypoints, np.zeros((pad_size, keypoints.shape[1]))])

        return keypoints

    def _process_frame(self, frame):
        """단일 프레임 처리"""
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False
        results = self.holistic.process(image_rgb)

        if not hasattr(results, 'pose_landmarks') or results.pose_landmarks is None:
            return None

        keypoints = []

        # Pose (15개)
        for idx in self.pose_indices:
            lm = results.pose_landmarks.landmark[idx]
            keypoints.append([float(lm.x), float(lm.y)])

        # Left Hand (21개)
        if hasattr(results, 'left_hand_landmarks') and results.left_hand_landmarks:
            for lm in results.left_hand_landmarks.landmark:
                keypoints.append([float(lm.x), float(lm.y)])
        else:
            keypoints.extend([[0.0, 0.0]] * 21)

        # Right Hand (21개)
        if hasattr(results, 'right_hand_landmarks') and results.right_hand_landmarks:
            for lm in results.right_hand_landmarks.landmark:
                keypoints.append([float(lm.x), float(lm.y)])
        else:
            keypoints.extend([[0.0, 0.0]] * 21)

        return np.array(keypoints)


class MetricPredictor:
    """Metric Learning 모델 예측기"""

    def __init__(self, model_path, data_dir):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🔥 Device: {self.device}")

        # 모델 로드
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        self.label_encoder = checkpoint['label_encoder']
        config = checkpoint.get('config', {})

        self.model = EmbeddingNet(
            input_size=114,
            hidden_size=config.get('hidden_size', 256),
            embedding_size=config.get('embedding_size', 128),
            num_layers=config.get('num_layers', 2),
            dropout=config.get('dropout', 0.3)
        ).to(self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        print(f"✅ 모델 로드 완료 ({len(self.label_encoder.classes_)}개 단어)")

        # 정답 임베딩 미리 계산
        self.data_dir = Path(data_dir)
        self.answer_embeddings = self._precompute_embeddings()

    def _precompute_embeddings(self):
        """모든 정답 임베딩 계산"""
        metadata = pd.read_csv(self.data_dir / "metadata.csv")
        embeddings = {}

        print("📊 정답 임베딩 계산 중...")

        with torch.no_grad():
            for _, row in metadata.iterrows():
                video_id = row['id']
                label = row['label']

                # 좌표 로드
                keypoints = np.load(self.data_dir / f"{video_id}_keypoints.npy")
                keypoints = keypoints.reshape(keypoints.shape[0], -1)

                # 패딩
                if keypoints.shape[0] < 150:
                    pad_size = 150 - keypoints.shape[0]
                    keypoints = np.vstack([keypoints, np.zeros((pad_size, keypoints.shape[1]))])
                else:
                    keypoints = keypoints[:150]

                # 임베딩
                tensor = torch.FloatTensor(keypoints).unsqueeze(0).to(self.device)
                embedding = self.model(tensor).cpu().numpy()[0]
                embeddings[label] = embedding

        print(f"✅ {len(embeddings)}개 단어 임베딩 완료\n")
        return embeddings

    def recognize(self, keypoints, top_k=5):
        """수어 인식 (Top-K)"""
        # 전처리
        if keypoints.shape[0] < 150:
            pad_size = 150 - keypoints.shape[0]
            keypoints = np.vstack([keypoints, np.zeros((pad_size, keypoints.shape[1]))])
        else:
            keypoints = keypoints[:150]

        # 임베딩 추출
        with torch.no_grad():
            tensor = torch.FloatTensor(keypoints).unsqueeze(0).to(self.device)
            user_embedding = self.model(tensor).cpu().numpy()[0]

        # 거리 계산
        distances = {}
        for label, answer_emb in self.answer_embeddings.items():
            dist = np.linalg.norm(user_embedding - answer_emb)
            distances[label] = dist

        # Top-K
        sorted_results = sorted(distances.items(), key=lambda x: x[1])[:top_k]

        # 유사도로 변환
        results = []
        for label, dist in sorted_results:
            similarity = 1 / (1 + dist)
            results.append((label, similarity, dist))

        return results

    def check_quiz(self, answer_word, keypoints, threshold=0.3):
        """퀴즈 정답 체크"""
        if answer_word not in self.answer_embeddings:
            return {
                "error": f"'{answer_word}'는 학습되지 않은 단어입니다.",
                "available_words": list(self.answer_embeddings.keys())[:10]
            }

        # 전처리
        if keypoints.shape[0] < 150:
            pad_size = 150 - keypoints.shape[0]
            keypoints = np.vstack([keypoints, np.zeros((pad_size, keypoints.shape[1]))])
        else:
            keypoints = keypoints[:150]

        # 임베딩
        with torch.no_grad():
            tensor = torch.FloatTensor(keypoints).unsqueeze(0).to(self.device)
            user_embedding = self.model(tensor).cpu().numpy()[0]

        # 정답과 거리
        answer_embedding = self.answer_embeddings[answer_word]
        distance = np.linalg.norm(user_embedding - answer_embedding)
        similarity = 1 / (1 + distance)

        is_correct = distance < threshold

        # 피드백
        if is_correct:
            if similarity > 0.85:
                feedback = "🎉 완벽합니다!"
            elif similarity > 0.75:
                feedback = "👍 정답입니다!"
            else:
                feedback = "✅ 정답! 조금만 더 정확하게 해볼까요?"
        else:
            feedback = f"❌ 아쉽습니다! (유사도: {similarity * 100:.1f}%)\n"

            # 실제 예측된 단어 표시
            predictions = self.recognize(keypoints, top_k=3)
            feedback += f"\n실제 예측:\n"
            for i, (word, sim, _) in enumerate(predictions, 1):
                feedback += f"  {i}. {word} ({sim * 100:.1f}%)\n"

        return {
            "correct": bool(is_correct),
            "similarity": float(similarity),
            "distance": float(distance),
            "feedback": feedback
        }


def main():
    parser = argparse.ArgumentParser(description="로컬 영상 테스트")
    parser.add_argument("--mode", type=str, required=True, choices=['recognize', 'quiz'],
                        help="recognize: 수어 인식 / quiz: 정답 확인")
    parser.add_argument("--video", type=str, required=True, help="테스트 영상 경로")
    parser.add_argument("--answer", type=str, help="퀴즈 정답 (quiz 모드에서 필수)")
    parser.add_argument("--model", type=str, default="models/metric_model.pth", help="모델 경로")
    parser.add_argument("--data_dir", type=str, default="coordinates_output", help="좌표 데이터 경로")
    parser.add_argument("--top_k", type=int, default=5, help="상위 몇 개 예측")
    parser.add_argument("--threshold", type=float, default=0.3, help="퀴즈 임계값")

    args = parser.parse_args()

    # 영상 존재 확인
    if not Path(args.video).exists():
        print(f"❌ 영상을 찾을 수 없습니다: {args.video}")
        return

    # 퀴즈 모드 답 확인
    if args.mode == 'quiz' and not args.answer:
        print("❌ 퀴즈 모드는 --answer 인자가 필요합니다")
        return

    print("=" * 60)
    print(f"🎬 영상: {args.video}")
    print(f"📝 모드: {args.mode.upper()}")
    if args.mode == 'quiz':
        print(f"✏️  정답: {args.answer}")
    print("=" * 60)

    # 좌표 추출
    print("\n[1/3] 좌표 추출 중...")
    extractor = CoordinateExtractor()
    try:
        keypoints = extractor.extract_from_video(args.video)
        print(f"✅ 좌표 shape: {keypoints.shape}")
    except Exception as e:
        print(f"❌ 좌표 추출 실패: {e}")
        return

    # 모델 로드
    print(f"\n[2/3] 모델 로딩 중...")
    try:
        predictor = MetricPredictor(args.model, args.data_dir)
    except Exception as e:
        print(f"❌ 모델 로드 실패: {e}")
        return

    # 예측
    print(f"\n[3/3] 예측 중...")

    if args.mode == 'recognize':
        # 인식 모드
        results = predictor.recognize(keypoints, top_k=args.top_k)

        print("\n" + "=" * 60)
        print(f"🎯 수어 인식 결과 (Top-{args.top_k})")
        print("=" * 60)

        for i, (word, similarity, distance) in enumerate(results, 1):
            bar = '█' * int(similarity * 30)
            print(f"{i}. {word:20s} {bar} {similarity * 100:5.1f}% (거리: {distance:.3f})")

        best_word = results[0][0]
        best_sim = results[0][1]

        print("\n" + "=" * 60)
        print(f"📌 최종 예측: {best_word} (신뢰도: {best_sim * 100:.1f}%)")
        print("=" * 60)

    else:
        # 퀴즈 모드
        result = predictor.check_quiz(args.answer, keypoints, threshold=args.threshold)

        if 'error' in result:
            print(f"\n❌ {result['error']}")
            print(f"\n사용 가능한 단어 (일부): {', '.join(result['available_words'])}")
            return

        print("\n" + "=" * 60)
        print(f"📝 퀴즈 결과")
        print("=" * 60)
        print(f"정답 단어: {args.answer}")
        print(f"결과: {'✅ 정답' if result['correct'] else '❌ 오답'}")
        print(f"유사도: {result['similarity'] * 100:.1f}%")
        print(f"거리: {result['distance']:.3f} (임계값: {args.threshold})")
        print("\n" + result['feedback'])
        print("=" * 60)


if __name__ == "__main__":
    main()