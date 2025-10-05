"""
3D 키포인트 시각화 도구
개선된 3D 좌표 데이터 (frames, 48, 3)를 애니메이션으로 시각화

사용법:
python visualize_3d_keypoints.py --id L_001  # 특정 파일 시각화
python visualize_3d_keypoints.py --id L_001 --save  # GIF로 저장
python visualize_3d_keypoints.py --list  # 사용 가능한 ID 목록 보기
python visualize_3d_keypoints.py --compare L_001,L_002  # 2개 비교
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D
import pandas as pd
from pathlib import Path
import argparse


class Keypoint3DVisualizer:
    def __init__(self, data_dir="coordinates_output"):
        self.data_dir = Path(data_dir)
        self.metadata_df = self._load_metadata()

        # 3D 데이터 구조에 맞는 인덱스 정의
        # (frames, 48, 3) = Pose(6) + Left_Hand(21) + Right_Hand(21)
        self.pose_indices = list(range(0, 6))           # 0~5: Pose 6개
        self.left_hand_indices = list(range(6, 27))     # 6~26: 왼손 21개
        self.right_hand_indices = list(range(27, 48))   # 27~47: 오른손 21개

        # MediaPipe Pose 연결 (어깨, 팔꿈치, 손목만)
        self.pose_connections = [
            (0, 1),  # 왼쪽 어깨 - 오른쪽 어깨
            (0, 2),  # 왼쪽 어깨 - 왼쪽 팔꿈치
            (1, 3),  # 오른쪽 어깨 - 오른쪽 팔꿈치
            (2, 4),  # 왼쪽 팔꿈치 - 왼쪽 손목
            (3, 5),  # 오른쪽 팔꿈치 - 오른쪽 손목
        ]

        # MediaPipe Hand 연결 정보
        self.hand_connections = [
            # 엄지
            (0, 1), (1, 2), (2, 3), (3, 4),
            # 검지
            (0, 5), (5, 6), (6, 7), (7, 8),
            # 중지
            (0, 9), (9, 10), (10, 11), (11, 12),
            # 약지
            (0, 13), (13, 14), (14, 15), (15, 16),
            # 새끼
            (0, 17), (17, 18), (18, 19), (19, 20)
        ]

        # 색상 정의
        self.colors = {
            'pose': '#FF6B6B',        # 빨강 - Pose
            'left_hand': '#4ECDC4',   # 청록 - 왼손
            'right_hand': '#45B7D1',  # 파랑 - 오른손
            'connections': '#95A5A6'  # 회색 - 연결선
        }

    def _load_metadata(self):
        """메타데이터 CSV 로드"""
        csv_path = self.data_dir / "metadata.csv"
        if not csv_path.exists():
            return pd.DataFrame()
        return pd.read_csv(csv_path, encoding='utf-8-sig')

    def list_available_ids(self):
        """사용 가능한 ID 목록 출력"""
        if self.metadata_df.empty:
            print("메타데이터가 없습니다.")
            return

        print("사용 가능한 3D 키포인트 ID:")
        print("-" * 50)
        for _, row in self.metadata_df.iterrows():
            print(f"{row['id']:8s} | {row['label']:10s} | {row['shape']}")

    def load_keypoints(self, keypoint_id):
        """3D 키포인트 데이터 로드"""
        keypoint_path = self.data_dir / f"{keypoint_id}_keypoints.npy"

        if not keypoint_path.exists():
            raise FileNotFoundError(f"키포인트 파일을 찾을 수 없습니다: {keypoint_path}")

        # 3D 키포인트 로드
        keypoints = np.load(keypoint_path)  # (frames, 48, 3)

        # 메타데이터에서 라벨 가져오기
        label = "Unknown"
        if not self.metadata_df.empty:
            row = self.metadata_df[self.metadata_df['id'] == keypoint_id]
            if not row.empty:
                label = row.iloc[0]['label']

        print(f"로드된 3D 키포인트: {keypoints.shape}")
        print(f"라벨: {label}")

        return keypoints, label

    def create_3d_animation(self, keypoint_id, save_path=None, fps=30):
        """3D 키포인트 애니메이션 생성"""
        keypoints, label = self.load_keypoints(keypoint_id)
        
        # 데이터 분리
        pose_data = keypoints[:, self.pose_indices, :]      # (frames, 6, 3)
        left_hand_data = keypoints[:, self.left_hand_indices, :]   # (frames, 21, 3)
        right_hand_data = keypoints[:, self.right_hand_indices, :] # (frames, 21, 3)

        # ✅ 손 데이터 크기 정규화 개선 (더 자연스러운 크기로)
        for frame_idx in range(len(keypoints)):
            # 왼손 크기 조정 - 더 큰 스케일로
            if not np.allclose(left_hand_data[frame_idx, 0], 0):
                wrist_pos = left_hand_data[frame_idx, 0]
                for finger_idx in range(1, 21):
                    finger_pos = left_hand_data[frame_idx, finger_idx]
                    # 손목 기준 상대 위치를 1.0배로 유지 (축소하지 않음)
                    relative_pos = (finger_pos - wrist_pos) * 1.0
                    left_hand_data[frame_idx, finger_idx] = wrist_pos + relative_pos

            # 오른손 크기 조정 - 더 큰 스케일로
            if not np.allclose(right_hand_data[frame_idx, 0], 0):
                wrist_pos = right_hand_data[frame_idx, 0]
                for finger_idx in range(1, 21):
                    finger_pos = right_hand_data[frame_idx, finger_idx]
                    # 손목 기준 상대 위치를 1.0배로 유지 (축소하지 않음)
                    relative_pos = (finger_pos - wrist_pos) * 1.0
                    right_hand_data[frame_idx, finger_idx] = wrist_pos + relative_pos

        # 3D 플롯 설정
        fig = plt.figure(figsize=(15, 10))
        ax = fig.add_subplot(111, projection='3d')

        # ✅ 축 범위 설정 개선 (더 넓은 범위로)
        all_data = keypoints.reshape(-1, 3)
        x_center = np.mean(all_data[:, 0])
        y_center = np.mean(all_data[:, 1])
        z_center = np.mean(all_data[:, 2])

        range_val = 3.0  # 더 넓은 범위로 설정
        ax.set_xlim(x_center - range_val, x_center + range_val)
        ax.set_ylim(y_center - range_val, y_center + range_val)
        ax.set_zlim(z_center - range_val, z_center + range_val)

        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z (Depth)')
        ax.set_title(f'3D 수화 키포인트: {label} (ID: {keypoint_id})', fontsize=14, fontweight='bold')

        # 범례를 위한 더미 플롯
        ax.scatter([], [], [], c=self.colors['pose'], s=100, label='Pose', alpha=0)
        ax.scatter([], [], [], c=self.colors['left_hand'], s=60, label='왼손', alpha=0)
        ax.scatter([], [], [], c=self.colors['right_hand'], s=60, label='오른손', alpha=0)
        ax.legend(loc='upper right')

        # 플롯 요소들 초기화
        pose_scatter = ax.scatter([], [], [], c=self.colors['pose'], s=150, alpha=0.9)
        left_scatter = ax.scatter([], [], [], c=self.colors['left_hand'], s=80, alpha=0.8)
        right_scatter = ax.scatter([], [], [], c=self.colors['right_hand'], s=80, alpha=0.8)

        # ✅ 연결선 간소화 - 주요 연결선만 그리기
        pose_lines = []
        # Pose 연결선은 유지
        for _ in self.pose_connections:
            line, = ax.plot([], [], [], color=self.colors['connections'], linewidth=4, alpha=0.8)
            pose_lines.append(line)

        # ✅ 손가락 연결선을 간소화 - 주요 뼈대만
        simplified_hand_connections = [
            # 엄지 (0-4)
            (0, 1), (1, 2), (2, 3), (3, 4),
            # 다른 손가락들은 손목에서 끝까지만
            (0, 8),   # 손목 -> 검지 끝
            (0, 12),  # 손목 -> 중지 끝
            (0, 16),  # 손목 -> 약지 끝
            (0, 20),  # 손목 -> 새끼 끝
        ]

        left_lines = []
        right_lines = []

        for _ in simplified_hand_connections:
            line, = ax.plot([], [], [], color=self.colors['connections'], linewidth=2, alpha=0.6)
            left_lines.append(line)

        for _ in simplified_hand_connections:
            line, = ax.plot([], [], [], color=self.colors['connections'], linewidth=2, alpha=0.6)
            right_lines.append(line)

        # 손목-팔꿈치 연결선
        left_wrist_line, = ax.plot([], [], [], color='orange', linewidth=3, alpha=0.9)
        right_wrist_line, = ax.plot([], [], [], color='orange', linewidth=3, alpha=0.9)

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
            left_scatter._offsets3d = (curr_left[:, 0], curr_left[:, 1], curr_left[:, 2])
            right_scatter._offsets3d = (curr_right[:, 0], curr_right[:, 1], curr_right[:, 2])

            # Pose 연결선 업데이트
            for i, (start, end) in enumerate(self.pose_connections):
                if i < len(pose_lines) and start < len(curr_pose) and end < len(curr_pose):
                    x_vals = [curr_pose[start][0], curr_pose[end][0]]
                    y_vals = [curr_pose[start][1], curr_pose[end][1]]
                    z_vals = [curr_pose[start][2], curr_pose[end][2]]
                    pose_lines[i].set_data(x_vals, y_vals)
                    pose_lines[i].set_3d_properties(z_vals)

            # ✅ 왼손 간소화된 연결선 업데이트
            if not np.allclose(curr_left[0], 0):
                for i, (start, end) in enumerate(simplified_hand_connections):
                    if i < len(left_lines) and start < len(curr_left) and end < len(curr_left):
                        x_vals = [curr_left[start][0], curr_left[end][0]]
                        y_vals = [curr_left[start][1], curr_left[end][1]]
                        z_vals = [curr_left[start][2], curr_left[end][2]]
                        left_lines[i].set_data(x_vals, y_vals)
                        left_lines[i].set_3d_properties(z_vals)

                # 왼쪽 팔꿈치-손목 연결
                if len(curr_pose) > 2:
                    x_vals = [curr_pose[2][0], curr_left[0][0]]
                    y_vals = [curr_pose[2][1], curr_left[0][1]]
                    z_vals = [curr_pose[2][2], curr_left[0][2]]
                    left_wrist_line.set_data(x_vals, y_vals)
                    left_wrist_line.set_3d_properties(z_vals)

            # ✅ 오른손 간소화된 연결선 업데이트
            if not np.allclose(curr_right[0], 0):
                for i, (start, end) in enumerate(simplified_hand_connections):
                    if i < len(right_lines) and start < len(curr_right) and end < len(curr_right):
                        x_vals = [curr_right[start][0], curr_right[end][0]]
                        y_vals = [curr_right[start][1], curr_right[end][1]]
                        z_vals = [curr_right[start][2], curr_right[end][2]]
                        right_lines[i].set_data(x_vals, y_vals)
                        right_lines[i].set_3d_properties(z_vals)

                # 오른쪽 팔꿈치-손목 연결
                if len(curr_pose) > 3:
                    x_vals = [curr_pose[3][0], curr_right[0][0]]
                    y_vals = [curr_pose[3][1], curr_right[0][1]]
                    z_vals = [curr_pose[3][2], curr_right[0][2]]
                    right_wrist_line.set_data(x_vals, y_vals)
                    right_wrist_line.set_3d_properties(z_vals)

            # 프레임 정보 업데이트
            frame_text.set_text(f'Frame: {frame_idx + 1}/{len(keypoints)} | FPS: {fps}')

            return ([pose_scatter, left_scatter, right_scatter, frame_text, left_wrist_line, right_wrist_line] +
                    pose_lines + left_lines + right_lines)

        # 애니메이션 생성 (30fps)
        anim = animation.FuncAnimation(
            fig, animate, frames=len(keypoints),
            interval=1000//fps, blit=False, repeat=True
        )

        if save_path:
            # GIF로 저장
            print(f"3D 애니메이션 저장 중... (FPS: {fps})")
            writer = animation.PillowWriter(fps=fps)
            anim.save(save_path, writer=writer)
            print(f"저장 완료: {save_path}")
        else:
            # 화면에 표시
            plt.show()

        return anim

    def create_comparison_video(self, keypoint_ids, save_path, fps=30):
        """여러 3D 키포인트를 나란히 비교하는 영상 생성"""
        if len(keypoint_ids) > 4:
            print("최대 4개까지 비교 가능합니다.")
            return

        fig = plt.figure(figsize=(8*len(keypoint_ids), 8))
        animations_data = []

        for i, keypoint_id in enumerate(keypoint_ids):
            keypoints, label = self.load_keypoints(keypoint_id)
            
            # 서브플롯 생성
            ax = fig.add_subplot(1, len(keypoint_ids), i+1, projection='3d')
            
            # 데이터 분리
            pose_data = keypoints[:, self.pose_indices, :]
            left_hand_data = keypoints[:, self.left_hand_indices, :]
            right_hand_data = keypoints[:, self.right_hand_indices, :]

            # 축 범위 설정
            all_data = keypoints.reshape(-1, 3)
            x_min, x_max = all_data[:, 0].min() - 0.5, all_data[:, 0].max() + 0.5
            y_min, y_max = all_data[:, 1].min() - 0.5, all_data[:, 1].max() + 0.5
            z_min, z_max = all_data[:, 2].min() - 0.5, all_data[:, 2].max() + 0.5

            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_min, y_max)
            ax.set_zlim(z_min, z_max)
            ax.set_title(f'{label} ({keypoint_id})', fontsize=12, fontweight='bold')

            # 플롯 요소들 초기화
            pose_scatter = ax.scatter([], [], [], c=self.colors['pose'], s=100, alpha=0.8)
            left_scatter = ax.scatter([], [], [], c=self.colors['left_hand'], s=70, alpha=0.8)
            right_scatter = ax.scatter([], [], [], c=self.colors['right_hand'], s=70, alpha=0.8)

            animations_data.append({
                'keypoints': keypoints,
                'pose_data': pose_data,
                'left_hand_data': left_hand_data,
                'right_hand_data': right_hand_data,
                'pose_scatter': pose_scatter,
                'left_scatter': left_scatter,
                'right_scatter': right_scatter,
                'ax': ax
            })

        max_frames = max(len(data['keypoints']) for data in animations_data)

        def animate_comparison(frame_idx):
            artists = []
            for data in animations_data:
                if frame_idx < len(data['keypoints']):
                    curr_pose = data['pose_data'][frame_idx]
                    curr_left = data['left_hand_data'][frame_idx]
                    curr_right = data['right_hand_data'][frame_idx]

                    data['pose_scatter']._offsets3d = (curr_pose[:, 0], curr_pose[:, 1], curr_pose[:, 2])
                    data['left_scatter']._offsets3d = (curr_left[:, 0], curr_left[:, 1], curr_left[:, 2])
                    data['right_scatter']._offsets3d = (curr_right[:, 0], curr_right[:, 1], curr_right[:, 2])
                    
                    artists.extend([data['pose_scatter'], data['left_scatter'], data['right_scatter']])
            return artists

        anim = animation.FuncAnimation(
            fig, animate_comparison, frames=max_frames,
            interval=1000//fps, blit=False, repeat=True
        )

        print(f"3D 비교 영상 저장 중... (FPS: {fps})")
        writer = animation.PillowWriter(fps=fps)
        anim.save(save_path, writer=writer)
        print(f"저장 완료: {save_path}")

        return anim


def main():
    parser = argparse.ArgumentParser(description="3D 키포인트 시각화 도구")
    parser.add_argument("--id", type=str, help="시각화할 키포인트 ID (예: L_001)")
    parser.add_argument("--list", action="store_true", help="사용 가능한 ID 목록 보기")
    parser.add_argument("--save", action="store_true", help="GIF로 저장")
    parser.add_argument("--output", type=str, help="출력 파일명 (기본값: 자동생성)")
    parser.add_argument("--fps", type=int, default=30, help="FPS (기본값: 30)")
    parser.add_argument("--compare", type=str, help="비교할 ID들 (쉼표로 구분: L_001,L_002)")
    parser.add_argument("--data_dir", type=str, default="coordinates_output", help="데이터 디렉토리")

    args = parser.parse_args()

    visualizer = Keypoint3DVisualizer(args.data_dir)

    if args.list:
        visualizer.list_available_ids()
        return

    if args.compare:
        # 비교 모드
        keypoint_ids = [id.strip() for id in args.compare.split(',')]
        output_path = args.output or f"3d_comparison_{'_'.join(keypoint_ids)}.gif"
        visualizer.create_comparison_video(keypoint_ids, output_path, args.fps)
        return

    if not args.id:
        print("--id 또는 --list 또는 --compare 옵션이 필요합니다.")
        parser.print_help()
        return

    try:
        if args.save:
            output_path = args.output or f"3d_{args.id}_keypoints.gif"
            visualizer.create_3d_animation(args.id, output_path, args.fps)
        else:
            visualizer.create_3d_animation(args.id, fps=args.fps)

    except FileNotFoundError as e:
        print(f"오류: {e}")
    except Exception as e:
        print(f"예상치 못한 오류: {e}")


if __name__ == "__main__":
    main()
