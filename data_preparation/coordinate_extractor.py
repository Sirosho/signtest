"""
DB에서 영상 범위를 지정해서 좌표 추출하는 간단한 스크립트
로컬 영상도 처리 가능

사용법:
python data_preparation\coordinate_extractor.py --start 1 --end 100
python data_preparation\coordinate_extractor.py --ids 1,2,3,5,8
python data_preparation\coordinate_extractor.py --local  # 로컬 영상 처리
"""

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import pymysql
from dotenv import load_dotenv
import argparse
import os
import random
from pathlib import Path

load_dotenv()

class CoordinateExtractor:
    def __init__(self):
        self.mp_holistic = mp.solutions.holistic
        self.holistic = self.mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        # ✅ 개선: 수어에 핵심적인 상체 Pose만 선택 (어깨, 팔꿈치, 손목)
        # 기존 15개 → 6개로 축소하여 잡음 제거
        self.pose_indices = [11, 12, 13, 14, 15, 16]  # 어깨(11,12), 팔꿈치(13,14), 손목(15,16)

    def extract_from_url(self, url: str) -> dict:
        """URL에서 직접 스트리밍하여 좌표 추출 (모든 프레임 처리)"""
        cap = cv2.VideoCapture(url)

        if not cap.isOpened():
            raise ValueError("영상을 열 수 없습니다")

        # 메타데이터
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        original_fps = cap.get(cv2.CAP_PROP_FPS)

        frames_data = []
        frame_count = 0
        extracted = 0

        while True:
            success, frame = cap.read()
            if not success:
                break

            # 모든 프레임 처리 (frame_skip 로직 제거)
            coords = self._process_frame(frame)
            if coords:
                frames_data.append(coords)
                extracted += 1

            frame_count += 1

        cap.release()

        return {
            "keypoints": np.array(frames_data),
            "metadata": {
                "total_frames": total_frames,
                "original_fps": original_fps,
                "actual_fps": original_fps,  # 모든 프레임을 처리하므로 원본 FPS와 동일
                "frame_skip": 1,  # 프레임 스킵 없음을 의미
                "extracted_frames": extracted
            }
        }

    def extract_from_file(self, file_path: str) -> dict:
        """로컬 파일에서 좌표 추출 (모든 프레임 처리)"""
        cap = cv2.VideoCapture(str(file_path))

        if not cap.isOpened():
            raise ValueError(f"영상 파일을 열 수 없습니다: {file_path}")

        # 메타데이터
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        original_fps = cap.get(cv2.CAP_PROP_FPS)

        frames_data = []
        frame_count = 0
        extracted = 0

        while True:
            success, frame = cap.read()
            if not success:
                break

            # 모든 프레임 처리
            coords = self._process_frame(frame)
            if coords:
                frames_data.append(coords)
                extracted += 1

            frame_count += 1

        cap.release()

        return {
            "keypoints": np.array(frames_data),
            "metadata": {
                "total_frames": total_frames,
                "original_fps": original_fps,
                "actual_fps": original_fps,
                "frame_skip": 1,
                "extracted_frames": extracted
            }
        }

    def _process_frame(self, frame: np.ndarray) -> list:
        """✅ 개선된 계층적 3D 상대좌표: 고정 스케일 사용으로 인체 비율 보정"""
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

        # ✅ 어깨 너비 대신 고정된 정규화 스케일 사용 (인체 비율 보정)
        # MediaPipe 좌표는 0~1 범위이므로, 적절한 고정 스케일 사용
        normalization_scale = 0.3  # 경험적으로 적절한 스케일 값

        keypoints = []

        # ✅ 1. Pose 3D 상대좌표 (어깨 중심 기준, 고정 스케일)
        for idx in self.pose_indices:
            lm = pose_landmarks[idx]
            rel_x = (lm.x - shoulder_center_x) / normalization_scale
            rel_y = (lm.y - shoulder_center_y) / normalization_scale
            rel_z = (lm.z - shoulder_center_z) / normalization_scale
            keypoints.append([rel_x, rel_y, rel_z])

        # ✅ 2. 개선된 왼손 3D 처리: 고정 스케일 + 계층적 상대좌표
        if hasattr(results, 'left_hand_landmarks') and results.left_hand_landmarks:
            hand_landmarks = results.left_hand_landmarks.landmark

            # 손목 좌표 (0번 인덱스)
            wrist = hand_landmarks[0]

            # ✅ 손목 위치를 어깨 기준으로 정규화 (고정 스케일 사용)
            wrist_rel_x = (wrist.x - shoulder_center_x) / normalization_scale
            wrist_rel_y = (wrist.y - shoulder_center_y) / normalization_scale
            wrist_rel_z = (wrist.z - shoulder_center_z) / normalization_scale
            keypoints.append([wrist_rel_x, wrist_rel_y, wrist_rel_z])

            # ✅ 손가락 스케일을 Pose와 통일 (스케일 불균형 해결)
            hand_scale = normalization_scale  # 0.3으로 통일 (기존 0.15에서 변경)

            # 손가락들은 손목 기준 3D 상대좌표 (세밀한 모양 보존)
            for i in range(1, 21):  # 1~20번 인덱스 (손목 제외한 손가락들)
                finger_lm = hand_landmarks[i]

                # ✅ 손목 기준 3D 상대좌표로 손가락 모양 정확히 캐치
                finger_rel_x = (finger_lm.x - wrist.x) / hand_scale
                finger_rel_y = (finger_lm.y - wrist.y) / hand_scale
                finger_rel_z = (finger_lm.z - wrist.z) / hand_scale
                keypoints.append([finger_rel_x, finger_rel_y, finger_rel_z])
        else:
            # 손이 감지되지 않은 경우 3D 제로 패딩
            keypoints.extend([[0.0, 0.0, 0.0]] * 21)

        # ✅ 3. 개선된 오른손 3D 처리: 고정 스케일 + 계층적 상대좌표
        if hasattr(results, 'right_hand_landmarks') and results.right_hand_landmarks:
            hand_landmarks = results.right_hand_landmarks.landmark

            # 손목 좌표 (0번 인덱스)
            wrist = hand_landmarks[0]

            # ✅ 손목 위치를 어깨 기준으로 정규화 (고정 스케일 사용)
            wrist_rel_x = (wrist.x - shoulder_center_x) / normalization_scale
            wrist_rel_y = (wrist.y - shoulder_center_y) / normalization_scale
            wrist_rel_z = (wrist.z - shoulder_center_z) / normalization_scale
            keypoints.append([wrist_rel_x, wrist_rel_y, wrist_rel_z])

            # ✅ 손가락 스케일을 Pose와 통일 (스케일 불균형 해결)
            hand_scale = normalization_scale  # 0.3으로 통일 (기존 0.15에서 변경)

            # 손가락들은 손목 기준 3D 상대좌표
            for i in range(1, 21):  # 1~20번 인덱스 (손목 제외한 손가락들)
                finger_lm = hand_landmarks[i]

                # ✅ 손목 기준 3D 상대좌표로 손가락 모양 정확히 캐치
                finger_rel_x = (finger_lm.x - wrist.x) / hand_scale
                finger_rel_y = (finger_lm.y - wrist.y) / hand_scale
                finger_rel_z = (finger_lm.z - wrist.z) / hand_scale
                keypoints.append([finger_rel_x, finger_rel_y, finger_rel_z])
        else:
            # 손이 감지되지 않은 경우 3D 제로 패딩
            keypoints.extend([[0.0, 0.0, 0.0]] * 21)

        return keypoints


def get_videos_from_db(start_id=None, end_id=None, video_ids=None):
    """DB에서 영상 정보 조회"""
    connection = pymysql.connect(
        host=os.getenv("DB_HOST", "localhost"),
        port=int(os.getenv("DB_PORT", "3306")),
        user=os.getenv("DB_USER", "root"),
        password=os.getenv("DB_PASSWORD", ""),
        database=os.getenv("DB_NAME", "test"),
        charset='utf8mb4'
    )

    try:
        with connection.cursor(pymysql.cursors.DictCursor) as cursor:
            if video_ids:
                placeholders = ','.join(['%s'] * len(video_ids))
                query = f"SELECT id, gloss, url FROM sign WHERE id IN ({placeholders})"
                cursor.execute(query, video_ids)
            elif start_id and end_id:
                query = "SELECT id, gloss, url FROM sign WHERE id BETWEEN %s AND %s ORDER BY id"
                cursor.execute(query, (start_id, end_id))
            else:
                raise ValueError("start_id/end_id 또는 video_ids를 지정해야 합니다")

            return cursor.fetchall()
    finally:
        connection.close()


def get_local_videos():
    """로컬 영상 파일 목록 조회"""
    local_dir = Path("localvideo")

    if not local_dir.exists():
        print(f"로컬 영상 디렉토리가 없습니다: {local_dir}")
        return []

    # 기존 로컬 ID의 최대 번호 확인
    csv_path = Path("coordinates_output") / "metadata.csv"
    max_local_num = 0

    if csv_path.exists():
        try:
            df = pd.read_csv(csv_path, encoding='utf-8-sig')
            local_ids = df[df['id'].astype(str).str.startswith('L_')]['id'].astype(str)
            for local_id in local_ids:
                try:
                    num = int(local_id.split('_')[1])
                    max_local_num = max(max_local_num, num)
                except (IndexError, ValueError):
                    continue
        except Exception as e:
            print(f"기존 CSV 파일 읽기 실패: {e}")

    video_extensions = ['.mp4', '.mov', '.MP4', '.MOV']
    videos = []
    current_num = max_local_num + 1

    # 파일명으로 정렬하여 일관된 순서 보장
    video_files = []
    for file_path in local_dir.glob("*"):
        if file_path.suffix in video_extensions:
            video_files.append(file_path)

    video_files.sort(key=lambda x: x.name)

    for file_path in video_files:
        # 파일명에서 단어 추출 (예: "무한_01.MP4" -> "무한")
        word = file_path.stem.split('_')[0]

        # 로컬 ID 생성: L_ + 3자리 순차번호 (L_001, L_002, ...)
        local_id = f"L_{current_num:03d}"

        videos.append({
            'id': local_id,
            'gloss': word,
            'file_path': file_path
        })

        current_num += 1

    return videos


def save_data(video_id, keypoints, metadata, label, output_dir):
    """데이터 저장"""
    # numpy 파일로 좌표 저장
    numpy_path = output_dir / f"{video_id}_keypoints.npy"
    np.save(numpy_path, keypoints)

    # 통합 메타데이터 CSV에 추가
    csv_path = output_dir / "metadata.csv"

    new_row = {
        "id": video_id,
        "label": label,
        "shape": str(keypoints.shape),
        **metadata
    }

    # 기존 파일이 있으면 읽어서 추가, 없으면 새로 생성
    if csv_path.exists():
        df = pd.read_csv(csv_path, encoding='utf-8-sig')
        # 중복 ID 제거
        df = df[df['id'] != video_id]
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    else:
        df = pd.DataFrame([new_row])

    # ID를 문자열로 변환하여 정렬 (숫자/문자 혼합 정렬 문제 해결)
    df['id'] = df['id'].astype(str)
    df = df.sort_values('id')
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')


def main(start_id=None, end_id=None, video_ids=None, frame_skip=2, process_local=False):
    """메인 실행 함수"""
    # 출력 디렉토리 생성
    output_dir = Path("coordinates_output")
    output_dir.mkdir(exist_ok=True)

    videos = []

    if process_local:
        # 로컬 영상 처리
        videos = get_local_videos()
        print(f"로컬 영상 {len(videos)}개 발견")
    else:
        # DB에서 영상 목록 가져오기
        videos = get_videos_from_db(start_id, end_id, video_ids)
        print(f"DB에서 {len(videos)}개 영상 조회")

    if not videos:
        print("처리할 영상이 없습니다.")
        return

    print(f"총 {len(videos)}개 영상 처리 시작")
    print("="*50)

    extractor = CoordinateExtractor()

    for idx, video in enumerate(videos, 1):
        video_id = video['id']
        title = video['gloss']

        print(f"[{idx}/{len(videos)}] ID: {video_id}, 제목: {title}")

        try:
            # 좌표 추출
            if process_local:
                # 로컬 파일에서 추출
                result = extractor.extract_from_file(video['file_path'])
            else:
                # URL에서 추출
                url = video['url']
                result = extractor.extract_from_url(url)

            if len(result["keypoints"]) == 0:
                print(f"  ✗ 실패: 좌표를 추출할 수 없음")
                continue

            # 데이터 저장
            save_data(video_id, result["keypoints"], result["metadata"], title, output_dir)

            shape = result["keypoints"].shape
            print(f"  ✓ 성공: {shape[0]}프레임, shape={shape}")

        except Exception as e:
            print(f"  ✗ 실패: {e}")

    print("="*50)
    print(f"완료! 저장 위치: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DB 및 로컬 영상에서 좌표 추출")
    parser.add_argument("--start", type=int, help="시작 ID (DB 모드)")
    parser.add_argument("--end", type=int, help="끝 ID (DB 모드)")
    parser.add_argument("--ids", type=str, help="특정 ID들 (쉼표로 구분: 1,2,3)")
    parser.add_argument("--local", action="store_true", help="로컬 영상 처리 모드")
    parser.add_argument("--skip", type=int, default=2, help="프레임 건너뛰기 (기본: 2)")

    args = parser.parse_args()

    if args.local:
        main(frame_skip=args.skip, process_local=True)
    elif args.ids:
        video_ids = [int(x.strip()) for x in args.ids.split(',')]
        main(video_ids=video_ids, frame_skip=args.skip)
    elif args.start and args.end:
        main(start_id=args.start, end_id=args.end, frame_skip=args.skip)
    else:
        print("사용법:")
        print("  API 범위 지정: python coordinate_extractor.py --start 1 --end 100")
        print("  API 특정 ID: python coordinate_extractor.py --ids 1,2,3,5,8")
        print("  로컬 영상 (localvideo 디렉토리): python coordinate_extractor.py --local")
