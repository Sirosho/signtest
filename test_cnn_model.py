"""
CNN-BiLSTM-Attention 모델 테스트 스크립트
3D 상대좌표 기반 모델로 수화 인식 (학습 시와 동일한 좌표 추출 방식)

사용법:
python test_cnn_model.py --mode recognize --video test_videos/수학_01.MP4
python test_cnn_model.py --mode quiz --video test_videos/미국_01.MP4 --answer "미국"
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


class CNN_BiLSTM_Attention(nn.Module):
    """학습된 CNN-BiLSTM-Attention 모델과 동일한 구조"""

    def __init__(self, input_size=144, num_classes=7,  # 144차원 (48포인트 × 3D)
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

        # 🔍 동작 변화점 가중치 학습
        self.temporal_weight = nn.Parameter(torch.ones(1))
        self.change_detector = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        batch_size, seq_len, features = x.size()

        # 🔥 1D-CNN: 지역적 패턴 추출
        x_cnn = x.transpose(1, 2)  # (batch, features, seq_len)

        for conv_layer in self.conv_layers:
            x_cnn = conv_layer(x_cnn)

        x_cnn = x_cnn.transpose(1, 2)  # (batch, reduced_seq_len, channels)

        # 🔄 Bi-LSTM: 시간적 의존성 학습
        lstm_out, _ = self.lstm(x_cnn)  # (batch, seq_len, hidden*2)
        lstm_out = self.layer_norm(lstm_out)

        # 🔍 동작 변화점 탐지 (LSTM 출력에서)
        change_scores = self.change_detector(lstm_out).squeeze(-1)  # (batch, seq_len)

        # 🎯 Multi-Head Attention with 동작 변화점 가중치
        attn_out, attn_weights = self.attention(lstm_out, lstm_out, lstm_out)

        # 변화점 가중치 적용
        change_weights = change_scores.unsqueeze(-1) * self.temporal_weight  # (batch, seq_len, 1)
        weighted_attn = attn_out * (1 + change_weights)  # 변화점에서 강화

        # Global Average Pooling
        context_vector = weighted_attn.mean(dim=1)  # (batch, hidden*2)

        # 📊 Classification
        output = self.classifier(context_vector)

        return output, attn_weights.mean(dim=1), change_scores


class CoordinateExtractor:
    """학습 시와 동일한 3D 상대좌표 추출 방식"""

    def __init__(self):
        self.mp_holistic = mp.solutions.holistic
        self.holistic = self.mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        # ✅ 학습 시와 동일한 Pose 인덱스 (상체 중심)
        self.pose_indices = [11, 12, 13, 14, 15, 16]  # 어깨(11,12), 팔꿈치(13,14), 손목(15,16)

    def extract_from_video(self, video_path, max_frames=300):
        """영상에서 3D 상대좌표 추출 (학습 시와 동일)"""
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"영상을 열 수 없습니다: {video_path}")

        original_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"영상 FPS: {original_fps:.2f}, 총 프레임: {total_frames}")
        print(f"3D 상대좌표 추출 (최대 {max_frames}프레임)")

        keypoints_list = []
        frame_count = 0

        while len(keypoints_list) < max_frames:
            success, frame = cap.read()
            if not success:
                break

            keypoints = self._process_frame(frame)
            if keypoints:
                keypoints_list.append(keypoints)
                if len(keypoints_list) % 20 == 0:
                    print(f"  진행: {len(keypoints_list)}/{max_frames}")

            frame_count += 1

        cap.release()

        if len(keypoints_list) == 0:
            raise ValueError("좌표를 추출할 수 없습니다.")

        print(f"  완료! {len(keypoints_list)}프레임 추출")

        # (frames, 48, 3) → (frames, 144)
        keypoints = np.array(keypoints_list)
        keypoints = keypoints.reshape(keypoints.shape[0], -1)

        # 패딩
        if keypoints.shape[0] < max_frames:
            pad_size = max_frames - keypoints.shape[0]
            keypoints = np.vstack([keypoints, np.zeros((pad_size, keypoints.shape[1]))])

        return keypoints

    def _process_frame(self, frame):
        """✅ 학습 시와 동일한 계층적 3D 상대좌표 처리"""
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False
        results = self.holistic.process(image_rgb)

        if not hasattr(results, 'pose_landmarks') or results.pose_landmarks is None:
            return []

        pose_landmarks = results.pose_landmarks.landmark

        # 🎯 어깨 중심점 계산 (3D 전체 위치 기준)
        left_shoulder = pose_landmarks[11]   # 왼쪽 어깨
        right_shoulder = pose_landmarks[12]  # 오른쪽 어깨

        shoulder_center_x = (left_shoulder.x + right_shoulder.x) / 2
        shoulder_center_y = (left_shoulder.y + right_shoulder.y) / 2
        shoulder_center_z = (left_shoulder.z + right_shoulder.z) / 2

        # ✅ 학습 시와 동일한 고정 정규화 스케일
        normalization_scale = 0.3

        keypoints = []

        # ✅ 1. Pose 3D 상대좌표 (어깨 중심 기준, 고정 스케일)
        for idx in self.pose_indices:
            lm = pose_landmarks[idx]
            rel_x = (lm.x - shoulder_center_x) / normalization_scale
            rel_y = (lm.y - shoulder_center_y) / normalization_scale
            rel_z = (lm.z - shoulder_center_z) / normalization_scale
            keypoints.append([rel_x, rel_y, rel_z])

        # ✅ 2. 왼손 3D 처리: 고정 스케일 + 계층적 상대좌표
        if hasattr(results, 'left_hand_landmarks') and results.left_hand_landmarks:
            hand_landmarks = results.left_hand_landmarks.landmark

            # 손목 좌표 (0번 인덱스)
            wrist = hand_landmarks[0]

            # 손목 위치를 어깨 기준으로 정규화
            wrist_rel_x = (wrist.x - shoulder_center_x) / normalization_scale
            wrist_rel_y = (wrist.y - shoulder_center_y) / normalization_scale
            wrist_rel_z = (wrist.z - shoulder_center_z) / normalization_scale
            keypoints.append([wrist_rel_x, wrist_rel_y, wrist_rel_z])

            # 손가락 스케일을 Pose와 통일
            hand_scale = normalization_scale  # 0.3으로 통일

            # 손가락들은 손목 기준 3D 상대좌표
            for i in range(1, 21):  # 1~20번 인덱스 (손목 제외한 손가락들)
                finger_lm = hand_landmarks[i]

                finger_rel_x = (finger_lm.x - wrist.x) / hand_scale
                finger_rel_y = (finger_lm.y - wrist.y) / hand_scale
                finger_rel_z = (finger_lm.z - wrist.z) / hand_scale
                keypoints.append([finger_rel_x, finger_rel_y, finger_rel_z])
        else:
            # 손이 감지되지 않은 경우 3D 제로 패딩
            keypoints.extend([[0.0, 0.0, 0.0]] * 21)

        # ✅ 3. 오른손 3D 처리: 고정 스케일 + 계층적 상대좌표
        if hasattr(results, 'right_hand_landmarks') and results.right_hand_landmarks:
            hand_landmarks = results.right_hand_landmarks.landmark

            # 손목 좌표 (0번 인덱스)
            wrist = hand_landmarks[0]

            # 손목 위치를 어깨 기준으로 정규화
            wrist_rel_x = (wrist.x - shoulder_center_x) / normalization_scale
            wrist_rel_y = (wrist.y - shoulder_center_y) / normalization_scale
            wrist_rel_z = (wrist.z - shoulder_center_z) / normalization_scale
            keypoints.append([wrist_rel_x, wrist_rel_y, wrist_rel_z])

            # 손가락 스케일을 Pose와 통일
            hand_scale = normalization_scale  # 0.3으로 통일

            # 손가락들은 손목 기준 3D 상대좌표
            for i in range(1, 21):  # 1~20번 인덱스 (손목 제외한 손가락들)
                finger_lm = hand_landmarks[i]

                finger_rel_x = (finger_lm.x - wrist.x) / hand_scale
                finger_rel_y = (finger_lm.y - wrist.y) / hand_scale
                finger_rel_z = (finger_lm.z - wrist.z) / hand_scale
                keypoints.append([finger_rel_x, finger_rel_y, finger_rel_z])
        else:
            # 손이 감지되지 않은 경우 3D 제로 패딩
            keypoints.extend([[0.0, 0.0, 0.0]] * 21)

        return keypoints


class CNNPredictor:
    """학습된 CNN-BiLSTM-Attention 모델 예측기"""

    def __init__(self, model_path, data_dir):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🔥 Device: {self.device}")

        # 모델 로드
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        self.label_encoder = checkpoint['label_encoder']
        config = checkpoint.get('config', {})

        self.model = CNN_BiLSTM_Attention(
            input_size=144,  # 3D 좌표 144차원
            num_classes=len(self.label_encoder.classes_),
            cnn_channels=config.get('cnn_channels', [64, 128, 256]),
            lstm_hidden=config.get('lstm_hidden', 128),
            dropout=config.get('dropout', 0.3)
        ).to(self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        print(f"✅ CNN-BiLSTM-Attention 모델 로드 완료!")
        print(f"📊 학습된 단어: {list(self.label_encoder.classes_)}")

    def recognize(self, keypoints, top_k=5):
        """수화 인식"""
        # 전처리
        if keypoints.shape[0] < 300:
            pad_size = 300 - keypoints.shape[0]
            keypoints = np.vstack([keypoints, np.zeros((pad_size, keypoints.shape[1]))])
        else:
            keypoints = keypoints[:300]

        # 예측
        with torch.no_grad():
            tensor = torch.FloatTensor(keypoints).unsqueeze(0).to(self.device)
            outputs, attention_weights, change_scores = self.model(tensor)
            probabilities = torch.softmax(outputs, dim=1)[0]

        # 결과 정리
        results = []
        for i, (prob, class_name) in enumerate(zip(probabilities, self.label_encoder.classes_)):
            results.append((class_name, float(prob), i))

        # Top-K 정렬
        results.sort(key=lambda x: x[1], reverse=True)

        return results[:top_k], attention_weights[0].cpu().numpy()

    def check_quiz(self, answer_word, keypoints, threshold=0.7):
        """퀴즈 모드"""
        if answer_word not in self.label_encoder.classes_:
            return {
                "error": f"'{answer_word}'는 학습되지 않은 단어입니다.",
                "available_words": list(self.label_encoder.classes_)
            }

        results, attention = self.recognize(keypoints, top_k=3)
        predicted_word, confidence, _ = results[0]

        is_correct = predicted_word == answer_word

        # 피드백
        if is_correct:
            if confidence > 0.9:
                feedback = f"🎉 완벽합니다! (신뢰도: {confidence*100:.1f}%)"
            elif confidence > 0.8:
                feedback = f"👍 정답입니다! (신뢰도: {confidence*100:.1f}%)"
            else:
                feedback = f"✅ 정답! 조금 더 확실하게 해볼까요? (신뢰도: {confidence*100:.1f}%)"
        else:
            feedback = f"❌ 틀렸습니다. 예측: {predicted_word} (신뢰도: {confidence*100:.1f}%)\n"
            feedback += "\n상위 예측 결과:\n"
            for i, (word, conf, _) in enumerate(results, 1):
                feedback += f"  {i}. {word}: {conf*100:.1f}%\n"

        return {
            "correct": is_correct,
            "predicted": predicted_word,
            "confidence": confidence,
            "feedback": feedback
        }


def main():
    parser = argparse.ArgumentParser(description="CNN-BiLSTM-Attention 모델 테스트")
    parser.add_argument("--mode", type=str, required=True, choices=['recognize', 'quiz'],
                        help="recognize: 수화 인식 / quiz: 정답 확인")
    parser.add_argument("--video", type=str, required=True, help="테스트 영상 경로")
    parser.add_argument("--answer", type=str, help="퀴즈 정답 (quiz 모드)")
    parser.add_argument("--model", type=str, default="models/cnn_bilstm_attention_model.pth", help="모델 경로")
    parser.add_argument("--data_dir", type=str, default="coordinates_output", help="데이터 디렉토리")
    parser.add_argument("--top_k", type=int, default=5, help="상위 몇 개 예측")
    parser.add_argument("--threshold", type=float, default=0.7, help="퀴즈 임계값")

    args = parser.parse_args()

    # 영상 확인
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

    # [1/3] 좌표 추출
    print("\n[1/3] 3D 상대좌표 추출 중...")
    extractor = CoordinateExtractor()
    try:
        keypoints = extractor.extract_from_video(args.video)
        print(f"✅ 좌표 shape: {keypoints.shape}")
    except Exception as e:
        print(f"❌ 좌표 추출 실패: {e}")
        return

    # [2/3] 모델 로드
    print(f"\n[2/3] CNN-BiLSTM-Attention 모델 로딩 중...")
    try:
        predictor = CNNPredictor(args.model, args.data_dir)
    except Exception as e:
        print(f"❌ 모델 로드 실패: {e}")
        return

    # [3/3] 예측
    print(f"\n[3/3] 수화 인식 중...")

    if args.mode == 'recognize':
        # 인식 모드
        results, attention = predictor.recognize(keypoints, top_k=args.top_k)

        print("\n" + "=" * 60)
        print(f"🎯 CNN-BiLSTM-Attention 인식 결과")
        print("=" * 60)

        for i, (word, confidence, _) in enumerate(results, 1):
            bar = '█' * int(confidence * 50)
            print(f"{i}. {word:20s} {bar} {confidence * 100:5.1f}%")

        best_word, best_conf, _ = results[0]

        print("\n" + "=" * 60)
        print(f"📌 최종 예측: {best_word} (신뢰도: {best_conf * 100:.1f}%)")
        if best_conf > 0.8:
            print("🎉 매우 높은 신뢰도!")
        elif best_conf > 0.6:
            print("👍 높은 신뢰도")
        else:
            print("⚠️  낮은 신뢰도 - 추가 확인 필요")
        print("=" * 60)

    else:
        # 퀴즈 모드
        result = predictor.check_quiz(args.answer, keypoints, threshold=args.threshold)

        if 'error' in result:
            print(f"\n❌ {result['error']}")
            print(f"\n학습된 단어: {', '.join(result['available_words'])}")
            return

        print("\n" + "=" * 60)
        print(f"📝 퀴즈 결과")
        print("=" * 60)
        print(f"정답 단어: {args.answer}")
        print(f"예측 단어: {result['predicted']}")
        print(f"결과: {'✅ 정답' if result['correct'] else '❌ 오답'}")
        print(f"신뢰도: {result['confidence'] * 100:.1f}%")
        print(f"\n{result['feedback']}")
        print("=" * 60)


if __name__ == "__main__":
    main()
