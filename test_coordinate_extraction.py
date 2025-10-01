"""
MariaDB에서 영상 정보 가져와서 좌표 추출 테스트

사용법:
python test_coordinate_extraction.py --start 1 --end 10
python test_coordinate_extraction.py --ids 1,2,3,5,8
"""

import cv2
import mediapipe as mp
import numpy as np
import json
import requests
import tempfile
import os
from pathlib import Path
import pymysql
from dotenv import load_dotenv
import argparse
import pandas as pd

load_dotenv()

class SimpleCoordinateExtractor:
    def __init__(self):
        self.mp_holistic = mp.solutions.holistic
        self.holistic = self.mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        # 상체 Pose 15개 포인트 인덱스
        self.pose_indices = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]

    def download_video(self, url: str) -> str:
        """URL에서 영상을 임시 파일로 다운로드"""
        print(f"영상 다운로드 중...")

        response = requests.get(url, stream=True, timeout=60)
        response.raise_for_status()

        # 임시 파일 생성
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        temp_path = temp_file.name

        # 청크 단위로 다운로드
        total_size = int(response.headers.get('content-length', 0))
        downloaded = 0

        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                temp_file.write(chunk)
                downloaded += len(chunk)
                if total_size > 0:
                    progress = (downloaded / total_size) * 100
                    print(f"\r다운로드: {progress:.1f}%", end='')

        temp_file.close()
        print(f"\n다운로드 완료")
        return temp_path

    def extract_coordinates(self, video_path: str, frame_skip: int = 2) -> dict:
        """영상에서 좌표 추출 (30fps로 고정)"""
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError("영상을 열 수 없습니다")

        # 메타데이터
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        target_fps = 30.0  # 30fps로 고정

        # 원본 FPS에 따라 frame_skip 자동 조정
        if original_fps > 30:
            # 원본이 30fps보다 높으면 30fps가 되도록 30
            auto_skip = int(original_fps / target_fps)
            frame_skip = max(frame_skip, auto_skip)

        print(f"영상 정보: {total_frames}프레임, 원본 {original_fps:.2f}fps → 목표 {target_fps}fps")
        print(f"좌표 추출 시작 (frame_skip={frame_skip})...")

        frames_data = []
        frame_count = 0
        extracted = 0

        while True:
            success, frame = cap.read()
            if not success:
                break

            # frame_skip에 따라 처리
            if frame_count % frame_skip == 0:
                coords = self._process_frame(frame)

                if coords:
                    frames_data.append({
                        "frame_number": frame_count,
                        "keypoints": coords
                    })
                    extracted += 1

            frame_count += 1

            # 진행률 출력
            if frame_count % 30 == 0:
                progress = (frame_count / total_frames) * 100
                print(f"\r진행: {progress:.1f}% ({extracted}개 추출)", end='')

        cap.release()

        # 실제 달성한 FPS 계산
        actual_fps = (extracted / (total_frames / original_fps)) if total_frames > 0 else 0

        print(f"\n추출 완료: {extracted}개 (실제 FPS: {actual_fps:.1f})")

        return {
            "metadata": {
                "total_frames": total_frames,
                "original_fps": original_fps,
                "target_fps": target_fps,
                "actual_fps": actual_fps,
                "frame_skip": frame_skip,
                "extracted_frames": extracted
            },
            "frames": frames_data
        }

    def extract_coordinates_streaming(self, url: str, frame_skip: int = 2) -> dict:
        """URL에서 직접 스트리밍하여 좌표 추출 (30fps로 고정)"""
        print(f"영상 스트리밍 시작: {url}")

        # URL에서 직접 VideoCapture 열기
        cap = cv2.VideoCapture(url)

        if not cap.isOpened():
            raise ValueError("영상 스트림을 열 수 없습니다")

        # 메타데이터
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        target_fps = 30.0  # 30fps로 고정

        # 원본 FPS에 따라 frame_skip 자동 조정
        if original_fps > 30:
            auto_skip = int(original_fps / target_fps)
            frame_skip = max(frame_skip, auto_skip)

        print(f"영상 정보: {total_frames}프레임, 원본 {original_fps:.2f}fps → 목표 {target_fps}fps")
        print(f"스트리밍 좌표 추출 시작 (frame_skip={frame_skip})...")

        frames_data = []
        frame_count = 0
        extracted = 0

        while True:
            success, frame = cap.read()
            if not success:
                break

            # frame_skip에 따라 처리
            if frame_count % frame_skip == 0:
                coords = self._process_frame(frame)

                if coords:
                    frames_data.append({
                        "frame_number": frame_count,
                        "keypoints": coords
                    })
                    extracted += 1

            frame_count += 1

            # 진행률 출력 (스트리밍에서는 total_frames가 정확하지 않을 수 있음)
            if frame_count % 30 == 0:
                if total_frames > 0:
                    progress = (frame_count / total_frames) * 100
                    print(f"\r진행: {progress:.1f}% ({extracted}개 추출)", end='')
                else:
                    print(f"\r프레임: {frame_count} ({extracted}개 추출)", end='')

        cap.release()

        # 실제 달성한 FPS 계산
        if total_frames > 0:
            actual_fps = (extracted / (total_frames / original_fps)) if original_fps > 0 else 0
        else:
            # 스트리밍에서 total_frames를 알 수 없는 경우
            duration_estimate = frame_count / original_fps if original_fps > 0 else 0
            actual_fps = extracted / duration_estimate if duration_estimate > 0 else 0

        print(f"\n스트리밍 추출 완료: {extracted}개 (실제 FPS: {actual_fps:.1f})")

        return {
            "metadata": {
                "total_frames": frame_count,  # 실제 처리된 프레임 수
                "original_fps": original_fps,
                "target_fps": target_fps,
                "actual_fps": actual_fps,
                "frame_skip": frame_skip,
                "extracted_frames": extracted,
                "streaming": True  # 스트리밍 방식 표시
            },
            "frames": frames_data
        }

    def _process_frame(self, frame: np.ndarray) -> list:
        """단일 프레임 처리"""
        # BGR → RGB
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False

        # MediaPipe 처리
        results = self.holistic.process(image_rgb)

        if not hasattr(results, 'pose_landmarks') or results.pose_landmarks is None:
            return []  # None 대신 빈 리스트 반환

        # 57개 포인트: Pose(15) + Left Hand(21) + Right Hand(21)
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

        return keypoints

    def save_numpy_csv(self, data: dict, output_path_base: str, title: str = None):
        """numpy와 CSV로 데이터 저장"""
        # 좌표 데이터를 numpy 배열로 변환
        frames = data["frames"]
        if not frames:
            print("저장할 프레임 데이터가 없습니다.")
            return

        # 좌표 배열 생성: (프레임수, 57개 포인트, 2개 좌표)
        keypoints_array = np.array([frame["keypoints"] for frame in frames])
        frame_numbers = np.array([frame["frame_number"] for frame in frames])

        # numpy 파일로 좌표 저장
        numpy_path = f"{output_path_base}_keypoints.npy"
        np.save(numpy_path, keypoints_array)
        print(f"좌표 numpy 저장: {numpy_path} (shape: {keypoints_array.shape})")

        # 프레임 번호도 numpy로 저장
        frame_nums_path = f"{output_path_base}_frame_numbers.npy"
        np.save(frame_nums_path, frame_numbers)

        # 메타데이터 + 라벨을 CSV로 저장
        metadata = data["metadata"].copy()
        if title:
            metadata["label"] = title

        metadata_df = pd.DataFrame([metadata])
        metadata_csv_path = f"{output_path_base}_metadata.csv"
        metadata_df.to_csv(metadata_csv_path, index=False, encoding='utf-8-sig')
        print(f"메타데이터 CSV 저장: {metadata_csv_path}")

        if title:
            print(f"라벨 '{title}' 포함됨")

    def save_keypoints_only(self, data: dict, output_path_base: str):
        """키포인트만 numpy로 저장 (프레임 번호 제거)"""
        frames = data["frames"]
        if not frames:
            print("저장할 프레임 데이터가 없습니다.")
            return

        # 좌표 배열 생성: (프레임수, 57개 포인트, 2개 좌표)
        keypoints_array = np.array([frame["keypoints"] for frame in frames])

        # numpy 파일로 좌표만 저장
        numpy_path = f"{output_path_base}_keypoints.npy"
        np.save(numpy_path, keypoints_array)
        print(f"좌표 numpy 저장: {numpy_path} (shape: {keypoints_array.shape})")

        return keypoints_array.shape  # shape 정보 반환

    def cleanup(self, temp_path: str):
        """임시 파일 삭제"""
        if os.path.exists(temp_path):
            os.remove(temp_path)
            print(f"임시 파일 삭제: {temp_path}")


class DatabaseConnector:
    def __init__(self):
        self.host = os.getenv("DB_HOST", "localhost")
        self.port = int(os.getenv("DB_PORT", "3306"))
        self.user = os.getenv("DB_USER", "root")
        self.password = os.getenv("DB_PASSWORD", "")
        self.database = os.getenv("DB_NAME", "test")  # 스키마 이름: test

    def get_videos(self, start_id=None, end_id=None, video_ids=None):
        """DB에서 영상 정보 조회"""
        connection = pymysql.connect(
            host=self.host,
            port=self.port,
            user=self.user,
            password=self.password,
            database=self.database,
            charset='utf8mb4'
        )

        try:
            with connection.cursor(pymysql.cursors.DictCursor) as cursor:
                # 테이블 이름: sign_language_data
                if video_ids:
                    # 특정 ID들 조회
                    placeholders = ','.join(['%s'] * len(video_ids))
                    query = f"SELECT id, title, video_url FROM sign_language_data WHERE id IN ({placeholders})"
                    cursor.execute(query, video_ids)
                elif start_id and end_id:
                    # 범위 조회
                    query = "SELECT id, title, video_url FROM sign_language_data WHERE id BETWEEN %s AND %s ORDER BY id"
                    cursor.execute(query, (start_id, end_id))
                else:
                    raise ValueError("start_id/end_id 또는 video_ids를 지정해야 합니다")

                videos = cursor.fetchall()
                return videos
        finally:
            connection.close()


def test_from_database(start_id=None, end_id=None, video_ids=None, frame_skip=2, use_streaming=False):
    """DB에서 영상 가져와서 테스트"""

    # 출력 디렉토리 생성
    output_dir = Path("coordinates_output")
    output_dir.mkdir(exist_ok=True)

    # DB 연결
    db = DatabaseConnector()

    try:
        videos = db.get_videos(start_id, end_id, video_ids)

        if not videos:
            print("조회된 영상이 없습니다.")
            return

        method_text = "스트리밍" if use_streaming else "다운로드"
        print(f"\n총 {len(videos)}개 영상 처리 시작 ({method_text} 방식)\n")
        print("="*70)

        # 좌표 추출기
        extractor = SimpleCoordinateExtractor()

        # 통합 메타데이터를 위한 리스트
        all_metadata = []
        results = []

        for idx, video in enumerate(videos, 1):
            video_id = video['id']
            title = video['title']
            url = video['video_url']

            print(f"\n[{idx}/{len(videos)}] ID: {video_id}, 제목: {title}")
            print("-"*70)

            temp_path = None

            try:
                if use_streaming:
                    # 스트리밍 방식
                    data = extractor.extract_coordinates_streaming(url, frame_skip=frame_skip)
                else:
                    # 다운로드 방식
                    temp_path = extractor.download_video(url)
                    data = extractor.extract_coordinates(temp_path, frame_skip=frame_skip)

                # 키포인트만 numpy로 저장
                output_path_base = output_dir / str(video_id)
                keypoints_shape = extractor.save_keypoints_only(data, str(output_path_base))

                # 메타데이터 수집 (통합 CSV용)
                metadata = data["metadata"].copy()
                metadata["id"] = video_id
                metadata["label"] = title
                metadata["keypoints_shape"] = str(keypoints_shape)
                metadata["method"] = "streaming" if use_streaming else "download"  # 처리 방법 기록
                all_metadata.append(metadata)

                # 결과 기록
                success_rate = (data['metadata']['extracted_frames'] /
                                (data['metadata']['total_frames']//frame_skip)) * 100

                results.append({
                    "id": video_id,
                    "title": title,
                    "status": "성공",
                    "extracted_frames": data['metadata']['extracted_frames'],
                    "success_rate": f"{success_rate:.1f}%"
                })

                print(f"✓ 성공 (성공률: {success_rate:.1f}%)")

            except Exception as e:
                results.append({
                    "id": video_id,
                    "title": title,
                    "status": "실패",
                    "error": str(e)
                })
                print(f"✗ 실패: {e}")

            finally:
                # 임시 파일 정리 (다운로드 방식에서만)
                if temp_path and not use_streaming:
                    extractor.cleanup(temp_path)

            print("-"*70)

        # 통합 메타데이터 CSV 저장
        if all_metadata:
            metadata_df = pd.DataFrame(all_metadata)
            # 컬럼 순서 정리
            available_columns = ['id', 'label', 'total_frames', 'original_fps', 'target_fps', 'actual_fps',
                          'frame_skip', 'extracted_frames', 'keypoints_shape']

            # method 컬럼이 있으면 포함
            if 'method' in metadata_df.columns:
                available_columns.append('method')

            metadata_df = metadata_df[available_columns]

            integrated_csv_path = output_dir / "integrated_metadata.csv"

            try:
                # 기존 파일이 있는지 확인
                if integrated_csv_path.exists():
                    # 기존 데이터 읽기
                    existing_df = pd.read_csv(integrated_csv_path, encoding='utf-8-sig')

                    # 중복 ID 제거 (새 데이터 우선)
                    existing_df = existing_df[~existing_df['id'].isin(metadata_df['id'])]

                    # 기존 데이터와 새 데이터 합치기
                    combined_df = pd.concat([existing_df, metadata_df], ignore_index=True)

                    # ID 순으로 정렬
                    combined_df = combined_df.sort_values('id')

                    print(f"기존 메타데이터에 {len(metadata_df)}개 항목 추가")
                else:
                    combined_df = metadata_df
                    print(f"새 메타데이터 파일 생성: {len(metadata_df)}개 항목")

                # CSV 저장
                combined_df.to_csv(integrated_csv_path, index=False, encoding='utf-8-sig')
                print(f"통합 메타데이터 CSV 저장: {integrated_csv_path}")

            except PermissionError:
                # 권한 오류 시 타임스탬프가 포함된 파일명으로 저장
                timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
                alternative_path = output_dir / f"integrated_metadata_{timestamp}.csv"
                metadata_df.to_csv(alternative_path, index=False, encoding='utf-8-sig')
                print(f"권한 오류로 대체 파일로 저장: {alternative_path}")
                print("원본 파일이 다른 프로그램에서 열려있을 수 있습니다.")

            except Exception as e:
                print(f"CSV 저장 중 오류: {e}")
                # JSON으로 대체 저장
                timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
                json_path = output_dir / f"metadata_backup_{timestamp}.json"
                metadata_df.to_json(json_path, orient='records', indent=2, force_ascii=False)
                print(f"백업 JSON 저장: {json_path}")
        # 최종 요약
        print("\n" + "="*70)
        print("최종 요약")
        print("="*70)

        successful = sum(1 for r in results if r['status'] == '성공')
        failed = sum(1 for r in results if r['status'] == '실패')

        print(f"총 처리: {len(results)}개")
        print(f"성공: {successful}개")
        print(f"실패: {failed}개")
        print(f"\n저장 위치: {output_dir}/")

        # 상세 결과
        print("\n상세 결과:")
        for r in results:
            if r['status'] == '성공':
                print(f"  [{r['id']}] {r['title']}: {r['extracted_frames']}프레임 ({r['success_rate']})")
            else:
                print(f"  [{r['id']}] {r['title']}: 실패 - {r['error']}")

    except Exception as e:
        print(f"오류 발생: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DB에서 영상 좌표 추출")
    parser.add_argument("--start", type=int, help="시작 ID")
    parser.add_argument("--end", type=int, help="끝 ID")
    parser.add_argument("--ids", type=str, help="특정 ID들 (쉼표로 구분: 1,2,3)")
    parser.add_argument("--skip", type=int, default=2, help="프레임 건너뛰기 (기본: 2)")
    parser.add_argument("--streaming", action="store_true", help="스트리밍 방식으로 처리")

    args = parser.parse_args()

    if args.ids:
        # 특정 ID들
        video_ids = [int(x.strip()) for x in args.ids.split(',')]
        test_from_database(video_ids=video_ids, frame_skip=args.skip, use_streaming=args.streaming)
    elif args.start and args.end:
        # 범위 지정
        test_from_database(start_id=args.start, end_id=args.end, frame_skip=args.skip, use_streaming=args.streaming)
    else:
        print("사용법:")
        print("  범위 지정: python test_coordinate_extraction.py --start 1 --end 10")
        print("  특정 ID: python test_coordinate_extraction.py --ids 1,2,3,5,8")
        print("  프레임 건너뛰기: --skip 2 (기본값)")
        print("  스트리밍 방식: --streaming")
