"""
수어에 안전한 데이터 증강
- 좌우반전 ❌ (다른 단어가 됨)
- 크기, 위치, 속도, 노이즈, 작은 회전만 사용
"""

import numpy as np
import random


class SignAugmentation:
    """수어 데이터 증강기"""

    def __init__(self, max_frames=150):
        self.max_frames = max_frames

    def augment(self, keypoints):
        """
        안전한 증강 적용

        Args:
            keypoints: (frames, 114) 형태

        Returns:
            augmented: 증강된 좌표
        """
        augmented = keypoints.copy()

        # 여러 증강 동시 적용 (확률적)

        # 1. 크기 변화 (80% 확률)
        if random.random() < 0.8:
            augmented = self._scale(augmented)

        # 2. 위치 이동 (80% 확률)
        if random.random() < 0.8:
            augmented = self._translate(augmented)

        # 3. 노이즈 (50% 확률)
        if random.random() < 0.5:
            augmented = self._add_noise(augmented)

        # 4. 속도 변화 (60% 확률)
        if random.random() < 0.6:
            augmented = self._change_speed(augmented)

        # 5. 매우 작은 회전 (30% 확률, ±3도만)
        if random.random() < 0.3:
            augmented = self._rotate(augmented)

        # 범위 제한 (0~1)
        augmented = np.clip(augmented, 0, 1)

        return augmented

    def _scale(self, keypoints):
        """크기 변화 (카메라 거리)"""
        scale = random.uniform(0.92, 1.08)
        center = keypoints.mean(axis=0)
        return (keypoints - center) * scale + center

    def _translate(self, keypoints):
        """위치 이동 (화면 내 위치)"""
        dx = random.uniform(-0.04, 0.04)
        dy = random.uniform(-0.04, 0.04)

        translated = keypoints.copy()
        # x 좌표만 이동 (0, 2, 4, 6, ...)
        translated[:, 0::2] += dx
        # y 좌표만 이동 (1, 3, 5, 7, ...)
        translated[:, 1::2] += dy

        return translated

    def _add_noise(self, keypoints):
        """작은 노이즈 (카메라 흔들림)"""
        noise = np.random.normal(0, 0.008, keypoints.shape)
        return keypoints + noise

    def _change_speed(self, keypoints):
        """속도 변화 (사람마다 수어 속도 다름)"""
        factor = random.uniform(0.9, 1.1)
        new_length = int(len(keypoints) * factor)
        new_length = max(15, min(self.max_frames, new_length))

        # 보간
        indices = np.linspace(0, len(keypoints)-1, new_length).astype(int)
        resampled = keypoints[indices]

        # 패딩
        if len(resampled) < self.max_frames:
            pad_size = self.max_frames - len(resampled)
            resampled = np.vstack([
                resampled,
                np.zeros((pad_size, keypoints.shape[1]))
            ])

        return resampled

    def _rotate(self, keypoints):
        """매우 작은 회전 (±3도, 몸이 약간 틀어진 경우)"""
        angle = random.uniform(-3, 3) * np.pi / 180
        cos_a, sin_a = np.cos(angle), np.sin(angle)

        # 중심점
        x_coords = keypoints[:, 0::2]
        y_coords = keypoints[:, 1::2]
        center_x = x_coords.mean()
        center_y = y_coords.mean()

        rotated = keypoints.copy()

        # 각 키포인트 회전
        for i in range(0, keypoints.shape[1], 2):
            x = keypoints[:, i] - center_x
            y = keypoints[:, i+1] - center_y

            rotated[:, i] = x * cos_a - y * sin_a + center_x
            rotated[:, i+1] = x * sin_a + y * cos_a + center_y

        return rotated