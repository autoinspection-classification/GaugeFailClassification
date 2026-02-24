#!/usr/bin/env python3
import pandas as pd
import sys

def show_overlap_videos(csv_file1, csv_file2):
    df1 = pd.read_csv(csv_file1)
    df2 = pd.read_csv(csv_file2)
    
    merged = pd.merge(df1[['video_path', 'is_ood']], 
                     df2[['video_path', 'is_ood']], 
                     on='video_path', 
                     suffixes=('_1', '_2'))
    
    # Find videos detected by both
    both_detected = merged[(merged['is_ood_1'] == 1) & (merged['is_ood_2'] == 1)]
    
    print(f"Videos detected as OOD by BOTH models:")
    for _, row in both_detected.iterrows():
        print(f"  {row['video_path']}")
    
    print(f"\nTotal: {len(both_detected)} videos")

if __name__ == "__main__":
    show_overlap_videos(sys.argv[1], sys.argv[2])
