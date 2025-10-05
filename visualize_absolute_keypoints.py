"""
MediaPipe 절대좌표 시각화 도구
정규화 없이 원본 x,y,z 좌표를 추출하여 시각화

사용법:
python visualize_absolute_keypoints.py --video 무한_01.MP4
"""

import cv2
import mediapipe as mp
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path
import argparse


class AbsoluteKeypointVisualizer:
    def __init__(self):
        self.mp_holistic = mp.solutions.holistic
        self.holistic = self.mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # 수어에 핵심적인 상체 Pose만 선택
        self.pose_indices = [11, 12, 13, 14, 15, 16]  # 어깨(11,12), 팔꿈치(13,14), 손목(15,16)

        # MediaPipe Pose 연결 (어깨, 팔꿈치, 손목만)
        self.pose_connections = [
            (0, 1),  # 왼쪽 어깨 - 오른쪽 어깨
            (0, 2),  # 왼쪽 어깨 - 왼쪽 팔꿈치
            (1, 3),  # 오른쪽 어깨 - 오른쪽 팔꿈치
            (2, 4),  # 왼쪽 팔꿈치 - 왼쪽 손목
            (3, 5),  # 오른쪽 팔꿈치 - 오른쪽 손목
        ]

        # MediaPipe Hand 연결 정보 (간소화)
        self.hand_connections = [
            # 엄지
            (0, 1), (1, 2), (2, 3), (3, 4),
            # 다른 손가락들은 손목에서 끝까지만
            (0, 8),   # 손목 -> 검지 끝
            (0, 12),  # 손목 -> 중지 끝
            (0, 16),  # 손목 -> 약지 끝
            (0, 20),  # 손목 -> 새끼 끝
        ]

        # 색상 정의
        self.colors = {
            'pose': '#FF6B6B',        # 빨강 - Pose
            'left_hand': '#4ECDC4',   # 청록 - 왼손
            'right_hand': '#45B7D1',  # 파랑 - 오른손
            'connections': '#95A5A6'  # 회색 - 연결선
        }

    def extract_absolute_keypoints(self, video_path: str) -> dict:
        """절대좌표 키포인트 추출"""
        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise ValueError(f"영상 파일을 열 수 없습니다: {video_path}")

        frames_data = []
        frame_count = 0

        print(f"절대좌표 추출 중: {video_path}")

        while True:
            success, frame = cap.read()
            if not success:
                break

            coords = self._process_frame_absolute(frame)
            if coords:
                frames_data.append(coords)

            frame_count += 1
            if frame_count % 30 == 0:
                print(f"  처리된 프레임: {frame_count}")

        cap.release()

        keypoints_array = np.array(frames_data)
        print(f"✅ 추출 완료: {keypoints_array.shape}")

        # 좌표 범위 출력
        if len(keypoints_array) > 0:
            all_coords = keypoints_array.reshape(-1, 3)
            print(f"📊 X 범위: {all_coords[:, 0].min():.3f} ~ {all_coords[:, 0].max():.3f}")
            print(f"📊 Y 범위: {all_coords[:, 1].min():.3f} ~ {all_coords[:, 1].max():.3f}")
            print(f"📊 Z 범위: {all_coords[:, 2].min():.3f} ~ {all_coords[:, 2].max():.3f}")

        return {
            "keypoints": keypoints_array,
            "video_path": video_path
        }

    def _process_frame_absolute(self, frame: np.ndarray) -> list:
        """절대좌표 추출 (정규화 없음)"""
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False

        # MediaPipe holistic 처리
        results = self.holistic.process(image_rgb)

        if not results.pose_landmarks:
            return []

        pose_landmarks = results.pose_landmarks.landmark
        keypoints = []

        # 1. Pose 절대좌표
        for idx in self.pose_indices:
            lm = pose_landmarks[idx]
            keypoints.append([lm.x, lm.y, lm.z])

        # 2. 왼손 절대좌표
        if results.left_hand_landmarks:
            hand_landmarks = results.left_hand_landmarks.landmark
            for i in range(21):
                finger_lm = hand_landmarks[i]
                keypoints.append([finger_lm.x, finger_lm.y, finger_lm.z])
        else:
            keypoints.extend([[0.0, 0.0, 0.0]] * 21)

        # 3. 오른손 절대좌표
        if results.right_hand_landmarks:
            hand_landmarks = results.right_hand_landmarks.landmark
            for i in range(21):
                finger_lm = hand_landmarks[i]
                keypoints.append([finger_lm.x, finger_lm.y, finger_lm.z])
        else:
            keypoints.extend([[0.0, 0.0, 0.0]] * 21)

        return keypoints

    def visualize_3d(self, keypoints_data: dict, fps: int = 30, save_path: str = None):
        """절대좌표 3D 시각화"""
        keypoints = keypoints_data["keypoints"]

        if len(keypoints) == 0:
            print("시각화할 키포인트 데이터가 없습니다.")
            return

        # 데이터 분리 (48개 포인트: Pose 6 + Left Hand 21 + Right Hand 21)
        pose_indices = list(range(0, 6))
        left_hand_indices = list(range(6, 27))
        right_hand_indices = list(range(27, 48))

        pose_data = keypoints[:, pose_indices, :]
        left_hand_data = keypoints[:, left_hand_indices, :]
        right_hand_data = keypoints[:, right_hand_indices, :]

        # 3D 플롯 설정
        fig = plt.figure(figsize=(15, 10))
        ax = fig.add_subplot(111, projection='3d')

        # 축 범위 설정 (MediaPipe는 0~1 범위)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_zlim(-0.5, 0.5)  # Z축은 상대적 깊이

        ax.set_xlabel('X (0~1)')
        ax.set_ylabel('Y (0~1)')
        ax.set_zlabel('Z (Depth)')
        ax.set_title(f'MediaPipe 절대좌표 시각화: {Path(keypoints_data["video_path"]).name}',
                     fontsize=14, fontweight='bold')

        # Y축 뒤집기 (이미지 좌표계)
        ax.invert_yaxis()

        # 범례
        ax.scatter([], [], [], c=self.colors['pose'], s=100, label='Pose', alpha=0)
        ax.scatter([], [], [], c=self.colors['left_hand'], s=60, label='왼손', alpha=0)
        ax.scatter([], [], [], c=self.colors['right_hand'], s=60, label='오른손', alpha=0)
        ax.legend(loc='upper right')

        # 플롯 요소들 초기화
        pose_scatter = ax.scatter([], [], [], c=self.colors['pose'], s=150, alpha=0.9)
        left_scatter = ax.scatter([], [], [], c=self.colors['left_hand'], s=80, alpha=0.8)
        right_scatter = ax.scatter([], [], [], c=self.colors['right_hand'], s=80, alpha=0.8)

        # 연결선들 초기화
        pose_lines = []
        left_lines = []
        right_lines = []

        for _ in self.pose_connections:
            line, = ax.plot([], [], [], color=self.colors['connections'], linewidth=4, alpha=0.8)
            pose_lines.append(line)

        for _ in self.hand_connections:
            line, = ax.plot([], [], [], color=self.colors['connections'], linewidth=2, alpha=0.6)
            left_lines.append(line)

        for _ in self.hand_connections:
            line, = ax.plot([], [], [], color=self.colors['connections'], linewidth=2, alpha=0.6)
            right_lines.append(line)

        # 프레임 정보 텍스트
        frame_text = ax.text2D(0.02, 0.98, '', transform=ax.transAxes,
                              fontsize=12, verticalalignment='top',
                              bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        def animate(frame_idx):
            if frame_idx >= len(keypoints):
                return

            # 현재 프레임 데이터
            curr_pose = pose_data[frame_idx]
            curr_left = left_hand_data[frame_idx]
            curr_right = right_hand_data[frame_idx]

            # 포인트 업데이트
            pose_scatter._offsets3d = (curr_pose[:, 0], curr_pose[:, 1], curr_pose[:, 2])

            # 유효한 손 데이터만 표시
            if not np.allclose(curr_left[0], 0):
                left_scatter._offsets3d = (curr_left[:, 0], curr_left[:, 1], curr_left[:, 2])
            else:
                left_scatter._offsets3d = ([], [], [])

            if not np.allclose(curr_right[0], 0):
                right_scatter._offsets3d = (curr_right[:, 0], curr_right[:, 1], curr_right[:, 2])
            else:
                right_scatter._offsets3d = ([], [], [])

            # Pose 연결선 업데이트
            for i, (start, end) in enumerate(self.pose_connections):
                if i < len(pose_lines) and start < len(curr_pose) and end < len(curr_pose):
                    x_vals = [curr_pose[start][0], curr_pose[end][0]]
                    y_vals = [curr_pose[start][1], curr_pose[end][1]]
                    z_vals = [curr_pose[start][2], curr_pose[end][2]]
                    pose_lines[i].set_data(x_vals, y_vals)
                    pose_lines[i].set_3d_properties(z_vals)

            # 왼손 연결선 업데이트 (유효한 데이터만)
            if not np.allclose(curr_left[0], 0):
                for i, (start, end) in enumerate(self.hand_connections):
                    if i < len(left_lines):
                        x_vals = [curr_left[start][0], curr_left[end][0]]
                        y_vals = [curr_left[start][1], curr_left[end][1]]
                        z_vals = [curr_left[start][2], curr_left[end][2]]
                        left_lines[i].set_data(x_vals, y_vals)
                        left_lines[i].set_3d_properties(z_vals)

            # 오른손 연결선 업데이트 (유효한 데이터만)
            if not np.allclose(curr_right[0], 0):
                for i, (start, end) in enumerate(self.hand_connections):
                    if i < len(right_lines):
                        x_vals = [curr_right[start][0], curr_right[end][0]]
                        y_vals = [curr_right[start][1], curr_right[end][1]]
                        z_vals = [curr_right[start][2], curr_right[end][2]]
                        right_lines[i].set_data(x_vals, y_vals)
                        right_lines[i].set_3d_properties(z_vals)

            # 프레임 정보 업데이트
            frame_text.set_text(f'Frame: {frame_idx + 1}/{len(keypoints)} | FPS: {fps} | 절대좌표')

            return ([pose_scatter, left_scatter, right_scatter, frame_text] +
                    pose_lines + left_lines + right_lines)

        # 애니메이션 생성
        anim = animation.FuncAnimation(
            fig, animate, frames=len(keypoints),
            interval=1000//fps, blit=False, repeat=True
        )

        if save_path:
            print(f"절대좌표 애니메이션 저장 중... (FPS: {fps})")
            writer = animation.PillowWriter(fps=fps)
            anim.save(save_path, writer=writer)
            print(f"저장 완료: {save_path}")
        else:
            plt.show()

        return anim


def main():
    parser = argparse.ArgumentParser(description="MediaPipe 절대좌표 시각화")
    parser.add_argument("--video", type=str, help="시각화할 비디오 파일명 (예: 무한_01.MP4)")
    parser.add_argument("--fps", type=int, default=30, help="FPS (기본값: 30)")
    parser.add_argument("--save", action="store_true", help="GIF로 저장")

    args = parser.parse_args()

    if not args.video:
        print("사용법: python visualize_absolute_keypoints.py --video 무한_01.MP4")
        return

    # 비디오 파일 경로 찾기
    local_dir = Path("localvideo")
    video_path = local_dir / args.video

    if not video_path.exists():
        print(f"비디오 파일을 찾을 수 없습니다: {video_path}")
        print(f"localvideo 디렉토리에서 사용 가능한 파일들:")
        for file in local_dir.glob("*.mp4") if local_dir.exists() else []:
            print(f"  - {file.name}")
        for file in local_dir.glob("*.MP4") if local_dir.exists() else []:
            print(f"  - {file.name}")
        return

    try:
        visualizer = AbsoluteKeypointVisualizer()

        # 절대좌표 추출
        keypoints_data = visualizer.extract_absolute_keypoints(video_path)

        # 시각화
        if args.save:
            output_path = f"absolute_{Path(args.video).stem}.gif"
            visualizer.visualize_3d(keypoints_data, args.fps, output_path)
        else:
            visualizer.visualize_3d(keypoints_data, args.fps)

    except Exception as e:
        print(f"오류: {e}")


if __name__ == "__main__":
    main()
