"""
현재 데이터의 프레임 길이 분포 분석 추후에 삭제
"""

import pandas as pd
import numpy as np
from pathlib import Path

def analyze_frame_lengths():
    # 메타데이터 로드
    metadata = pd.read_csv("coordinates_output/metadata.csv")

    frame_lengths = []

    for _, row in metadata.iterrows():
        video_id = row['id']
        label = row['label']

        # NPY 파일에서 프레임 수 확인
        keypoints = np.load(f"coordinates_output/{video_id}_keypoints.npy")
        frame_count = keypoints.shape[0]
        frame_lengths.append({
            'id': video_id,
            'label': label,
            'frames': frame_count
        })

    df = pd.DataFrame(frame_lengths)

    print("📊 프레임 길이 분석")
    print("=" * 50)
    print(f"총 영상 수: {len(df)}개")
    print(f"최소 프레임: {df['frames'].min()}개")
    print(f"최대 프레임: {df['frames'].max()}개")
    print(f"평균 프레임: {df['frames'].mean():.1f}개")
    print(f"중간값: {df['frames'].median():.1f}개")

    print(f"\n프레임 구간별 분포:")
    bins = [0, 100, 150, 200, 250, 300, float('inf')]
    labels = ['~100', '101-150', '151-200', '201-250', '251-300', '300+']

    df['frame_range'] = pd.cut(df['frames'], bins=bins, labels=labels, right=False)
    distribution = df['frame_range'].value_counts().sort_index()

    for range_name, count in distribution.items():
        percentage = count / len(df) * 100
        print(f"  {range_name:>8}: {count:3d}개 ({percentage:5.1f}%)")

    print(f"\n150프레임 초과 영상:")
    over_150 = df[df['frames'] > 150].sort_values('frames', ascending=False)

    if len(over_150) > 0:
        print(f"총 {len(over_150)}개 ({len(over_150)/len(df)*100:.1f}%)")
        for _, row in over_150.head(10).iterrows():
            print(f"  {row['id']:>8} ({row['label']:>6}): {row['frames']}프레임")
        if len(over_150) > 10:
            print(f"  ... 외 {len(over_150)-10}개")
    else:
        print("없음")

    # 권장 max_frames 계산
    percentile_95 = np.percentile(df['frames'], 95)
    percentile_99 = np.percentile(df['frames'], 99)

    print(f"\n권장 max_frames:")
    print(f"  95% 커버: {int(percentile_95)}프레임")
    print(f"  99% 커버: {int(percentile_99)}프레임")
    print(f"  현재 설정: 150프레임 ({len(df[df['frames'] <= 150])/len(df)*100:.1f}% 커버)")

if __name__ == "__main__":
    analyze_frame_lengths()
