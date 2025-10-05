"""
CSV 파일과 실제 NPY 파일들을 동기화하는 스크립트
실제 존재하는 NPY 파일들만 CSV에 남기고 나머지는 제거
"""

import pandas as pd
from pathlib import Path
import glob

def fix_metadata():
    # 실제 존재하는 NPY 파일 목록 가져오기
    npy_files = glob.glob("coordinates_output/*_keypoints.npy")
    existing_ids = set()

    for file_path in npy_files:
        # 파일명에서 ID 추출 (예: "L_001_keypoints.npy" -> "L_001")
        filename = Path(file_path).stem
        video_id = filename.replace("_keypoints", "")
        existing_ids.add(video_id)

    print(f"실제 존재하는 NPY 파일 수: {len(existing_ids)}개")
    print(f"ID 목록: {sorted(existing_ids)}")

    # CSV 파일 읽기
    csv_path = "coordinates_output/metadata.csv"
    df = pd.read_csv(csv_path, encoding='utf-8-sig')

    print(f"\n수정 전 CSV 행 수: {len(df)}개")

    # 실제 존재하는 파일들만 필터링
    df_filtered = df[df['id'].astype(str).isin(existing_ids)]

    print(f"수정 후 CSV 행 수: {len(df_filtered)}개")
    print(f"제거된 행 수: {len(df) - len(df_filtered)}개")

    # 백업 생성
    backup_path = "coordinates_output/metadata_backup.csv"
    df.to_csv(backup_path, index=False, encoding='utf-8-sig')
    print(f"\n원본 CSV 백업: {backup_path}")

    # 수정된 CSV 저장
    df_filtered.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"수정된 CSV 저장: {csv_path}")

    # 단어별 통계
    print(f"\n📊 단어별 데이터 수:")
    label_counts = df_filtered['label'].value_counts()
    for label, count in label_counts.items():
        print(f"  - {label}: {count}개")

    print(f"\n✅ 동기화 완료!")

if __name__ == "__main__":
    fix_metadata()
