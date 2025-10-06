"""
상대좌표 기반 npy 파일 시각화 도구

- 목적: 특정 npy 파일(프레임별 상대좌표 데이터)을 절대좌표 변환 없이 2D/3D로 시각화하거나, 애니메이션으로 확인할 수 있습니다.
- 사용법:
    1. 터미널에서 실행하거나, 다른 파이썬 코드에서 import하여 사용
    2. 단일 프레임 시각화: plot_single_frame(data[프레임번호], frame_idx=프레임번호)
    3. 애니메이션: create_animation(data, save_path=None)
    4. 여러 npy 파일 중 원하는 파일만 선택해서 시각화할 수 있도록 main 함수에서 파일 선택 기능 제공

예시 실행:
    python relative_coordinate_visualizer.py
    (실행 후 파일 목록에서 번호로 선택)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.animation as animation

class RelativeCoordinateVisualizer:
    """상대좌표 기반 시각화"""
    def __init__(self):
        # 현재 좌표 구조: (49, 3) = 147차원
        self.pose_indices = list(range(6))      # Pose: 0~5 (6개)
        self.left_hand_indices = list(range(6, 27))   # 왼손: 6~26 (21개)
        self.right_hand_indices = list(range(27, 48)) # 오른손: 27~47 (21개)
        self.distance_index = 48                # 양손 거리: 48 (1개)

    def load_npy_data(self, npy_path: str) -> np.ndarray:
        """npy 파일 로드"""
        data = np.load(npy_path)
        print(f"데이터 shape: {data.shape}")
        return data.reshape(data.shape[0], 49, 3)  # (frames, 49, 3)

    def plot_single_frame(self, frame_data: np.ndarray, frame_idx: int = 0):
        """단일 프레임 시각화"""
        fig = plt.figure(figsize=(15, 5))
        # 2D 시각화 (X-Y 평면)
        ax1 = fig.add_subplot(131)
        self._plot_2d(ax1, frame_data, 'X-Y View')
        # 2D 시각화 (X-Z 평면)
        ax2 = fig.add_subplot(132)
        self._plot_2d_xz(ax2, frame_data, 'X-Z View')
        # 3D 시각화
        ax3 = fig.add_subplot(133, projection='3d')
        self._plot_3d(ax3, frame_data, f'3D View (Frame {frame_idx})')
        plt.tight_layout()
        plt.show()

    def _plot_2d(self, ax, frame_data, title):
        """2D 시각화 (X-Y)"""
        pose_points = frame_data[self.pose_indices]
        ax.scatter(pose_points[:, 0], pose_points[:, 1],
                  c='red', s=100, label='Pose', alpha=0.8)
        left_hand = frame_data[self.left_hand_indices]
        ax.scatter(left_hand[:, 0], left_hand[:, 1],
                  c='blue', s=50, label='왼손', alpha=0.6)
        right_hand = frame_data[self.right_hand_indices]
        ax.scatter(right_hand[:, 0], right_hand[:, 1],
                  c='green', s=50, label='오른손', alpha=0.6)
        if len(left_hand) > 0 and len(right_hand) > 0:
            ax.plot([left_hand[0, 0], right_hand[0, 0]],
                   [left_hand[0, 1], right_hand[0, 1]],
                   'k--', alpha=0.5, label='양손 연결')
        ax.set_xlabel('X (상대좌표)')
        ax.set_ylabel('Y (상대좌표)')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')

    def _plot_2d_xz(self, ax, frame_data, title):
        """2D 시각화 (X-Z)"""
        pose_points = frame_data[self.pose_indices]
        ax.scatter(pose_points[:, 0], pose_points[:, 2],
                  c='red', s=100, label='Pose', alpha=0.8)
        left_hand = frame_data[self.left_hand_indices]
        ax.scatter(left_hand[:, 0], left_hand[:, 2],
                  c='blue', s=50, label='왼손', alpha=0.6)
        right_hand = frame_data[self.right_hand_indices]
        ax.scatter(right_hand[:, 0], right_hand[:, 2],
                  c='green', s=50, label='오른손', alpha=0.6)
        ax.set_xlabel('X (상대좌표)')
        ax.set_ylabel('Z (상대좌표)')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)

    def _plot_3d(self, ax, frame_data, title):
        """3D 시각화"""
        pose_points = frame_data[self.pose_indices]
        ax.scatter(pose_points[:, 0], pose_points[:, 1], pose_points[:, 2],
                  c='red', s=100, label='Pose', alpha=0.8)
        left_hand = frame_data[self.left_hand_indices]
        ax.scatter(left_hand[:, 0], left_hand[:, 1], left_hand[:, 2],
                  c='blue', s=50, label='왼손', alpha=0.6)
        right_hand = frame_data[self.right_hand_indices]
        ax.scatter(right_hand[:, 0], right_hand[:, 1], right_hand[:, 2],
                  c='green', s=50, label='오른손', alpha=0.6)
        ax.set_xlabel('X (상대좌표)')
        ax.set_ylabel('Y (상대좌표)')
        ax.set_zlabel('Z (상대좌표)')
        ax.set_title(title)
        ax.legend()

    def create_animation(self, data: np.ndarray, save_path: str = None):
        """애니메이션 생성"""
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        def animate(frame_idx):
            ax.clear()
            self._plot_3d(ax, data[frame_idx], f'Frame {frame_idx}')
            ax.set_xlim([-2, 2])
            ax.set_ylim([-2, 2])
            ax.set_zlim([-1, 1])
        ani = animation.FuncAnimation(fig, animate, frames=len(data),
                                    interval=100, repeat=True)
        if save_path:
            ani.save(save_path, writer='pillow', fps=10)
            print(f"애니메이션 저장: {save_path}")
        plt.show()
        return ani

    def select_npy_file(self, directory: str = '.') -> str:
        """디렉토리 내 npy 파일 목록에서 하나를 선택"""
        npy_files = [f for f in os.listdir(directory) if f.endswith('.npy')]
        if not npy_files:
            print('npy 파일이 없습니다.')
            return None
        print('\n[선택 가능한 npy 파일 목록]')
        for idx, fname in enumerate(npy_files):
            print(f'  {idx}: {fname}')
        while True:
            try:
                sel = int(input('시각화할 파일 번호를 입력하세요: '))
                if 0 <= sel < len(npy_files):
                    return os.path.join(directory, npy_files[sel])
            except Exception:
                pass
            print('잘못된 입력입니다. 다시 시도하세요.')

# 사용 예제
if __name__ == "__main__":
    visualizer = RelativeCoordinateVisualizer()
    # coordinates_output 폴더에서 npy 파일 선택
    npy_dir = './coordinates_output'  # npy 파일들이 모여있는 폴더
    npy_path = visualizer.select_npy_file(npy_dir)
    if npy_path:
        data = visualizer.load_npy_data(npy_path)
        # 프레임 수 확인 후 프레임 선택
        print(f"총 프레임 수: {data.shape[0]}")
        try:
            frame_idx = int(input(f"시각화할 프레임 번호(0~{data.shape[0]-1}) 입력: "))
        except Exception:
            frame_idx = 0
        visualizer.plot_single_frame(data[frame_idx], frame_idx=frame_idx)
        # 애니메이션 여부
        ani_yn = input("애니메이션으로 전체 시퀀스를 보시겠습니까? (y/n): ").strip().lower()
        if ani_yn == 'y':
            visualizer.create_animation(data)
