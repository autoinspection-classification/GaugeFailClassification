#!/usr/bin/env python3
"""
Extended script to calculate detection rate from CSV files or JSON files with is_ood data.
Usage: python calculate_detection_rate.py --input_file <file_path>
       python calculate_detection_rate.py --results_dir <directory_path>
       python calculate_detection_rate.py --results_dir <directory_path> --return_all
"""

import sys
import pandas as pd
import json
import argparse
import os
from pathlib import Path

def calculate_detection_rate_from_csv(csv_file):
    """
    Calculate detection rate from CSV file with is_ood column.
    
    Args:
        csv_file (str): Path to CSV file
        
    Returns:
        dict: Dictionary with detection statistics
    """
    try:
        # Read CSV file
        df = pd.read_csv(csv_file)
        
        # Check if is_ood column exists
        if 'is_ood' not in df.columns:
            print(f"Error: 'is_ood' column not found in {csv_file}")
            print(f"Available columns: {list(df.columns)}")
            return None
        
        # Calculate statistics
        total_videos = len(df)
        detected_ood = df['is_ood'].sum()  # Count of 1s in is_ood column
        detection_rate = (detected_ood / total_videos) * 100 if total_videos > 0 else 0
        
        # Get the metric name from the file path
        metric_name = csv_file.split('/')[-2] if '/' in csv_file else 'unknown'
        
        results = {
            'metric': metric_name,
            'total_videos': total_videos,
            'detected_ood': int(detected_ood),
            'detection_rate': round(detection_rate, 2),
            'file_type': 'csv',
            'file_path': csv_file
        }
        
        return results
        
    except FileNotFoundError:
        print(f"Error: File {csv_file} not found")
        return None
    except Exception as e:
        print(f"Error reading {csv_file}: {e}")
        return None

def calculate_detection_rate_from_json(json_file):
    """
    Calculate detection rate from JSON file with is_ood data.
    
    Args:
        json_file (str): Path to JSON file
        
    Returns:
        dict: Dictionary with detection statistics
    """
    try:
        # Read JSON file
        with open(json_file, 'r') as f:
            data = json.load(f)
        
        # Check if data is a list of dictionaries
        if not isinstance(data, list):
            print(f"Error: Expected list of dictionaries in {json_file}")
            return None
        
        # Check if is_ood field exists in the data
        if not data or 'is_ood' not in data[0]:
            print(f"Error: 'is_ood' field not found in {json_file}")
            if data:
                print(f"Available fields: {list(data[0].keys())}")
            return None
        
        # Calculate statistics
        total_videos = len(data)
        detected_ood = sum(1 for item in data if item.get('is_ood', False))
        detection_rate = (detected_ood / total_videos) * 100 if total_videos > 0 else 0
        
        # Get the metric name from the file path
        # For JSON files, we need to go up one level from the file to get the metric name
        path_parts = Path(json_file).parts
        if len(path_parts) >= 2:
            metric_name = path_parts[-2]  # Parent directory name
        else:
            metric_name = 'unknown'
        
        results = {
            'metric': metric_name,
            'total_videos': total_videos,
            'detected_ood': int(detected_ood),
            'detection_rate': round(detection_rate, 2),
            'file_type': 'json',
            'file_path': json_file
        }
        
        return results
        
    except FileNotFoundError:
        print(f"Error: File {json_file} not found")
        return None
    except json.JSONDecodeError as e:
        print(f"Error parsing JSON in {json_file}: {e}")
        return None
    except Exception as e:
        print(f"Error reading {json_file}: {e}")
        return None

def calculate_detection_rate(input_file):
    """
    Calculate detection rate from either CSV or JSON file.
    
    Args:
        input_file (str): Path to CSV or JSON file
        
    Returns:
        dict: Dictionary with detection statistics
    """
    file_ext = Path(input_file).suffix.lower()
    
    if file_ext == '.csv':
        return calculate_detection_rate_from_csv(input_file)
    elif file_ext == '.json':
        return calculate_detection_rate_from_json(input_file)
    else:
        print(f"Error: Unsupported file format '{file_ext}'. Supported formats: .csv, .json")
        return None

def process_results_directory(results_dir):
    """
    Process all result files in a directory and calculate detection rates.
    Handles both old format (results.csv) and new format (test_results.json).
    
    Args:
        results_dir (str): Path to directory containing result files
        
    Returns:
        list: List of detection rate results for each metric
    """
    results = []
    results_path = Path(results_dir)
    
    if not results_path.exists():
        print(f"Error: Directory {results_dir} not found")
        return results
    
    # Look for subdirectories containing result files
    for subdir in results_path.iterdir():
        if subdir.is_dir():
            # Check for new format (JSON)
            json_file = subdir / 'test_results.json'
            if json_file.exists():
                result = calculate_detection_rate_from_json(str(json_file))
                if result:
                    results.append(result)
            else:
                # Check for old format (CSV)
                csv_file = subdir / 'results.csv'
                if csv_file.exists():
                    result = calculate_detection_rate_from_csv(str(csv_file))
                    if result:
                        results.append(result)
    
    return results

def get_all_results_from_directory(results_dir):
    """
    Get all detection rate results from a directory and return them as a list.
    
    Args:
        results_dir (str): Path to directory containing result files
        
    Returns:
        list: List of all detection rate results
    """
    return process_results_directory(results_dir)

def main():
    parser = argparse.ArgumentParser(description='Calculate detection rate from CSV or JSON files')
    parser.add_argument('--input_file', help='Path to CSV or JSON file with is_ood data')
    parser.add_argument('--results_dir', help='Path to directory containing multiple result subdirectories')
    parser.add_argument('--verbose', '-v', action='store_true', help='Show detailed output')
    parser.add_argument('--summary', '-s', action='store_true', help='Show summary table when processing directory')
    parser.add_argument('--return_all', action='store_true', help='Return all results as a list (for programmatic use)')
    
    args = parser.parse_args()
    
    if not args.input_file and not args.results_dir:
        parser.error("Either --input_file or --results_dir must be specified")
    
    if args.input_file and args.results_dir:
        parser.error("Cannot specify both --input_file and --results_dir")
    
    if args.input_file:
        # Process single file
        results = calculate_detection_rate(args.input_file)
        
        if results:
            if args.verbose:
                print(f"\n=== Detection Rate Analysis ===")
                print(f"Metric: {results['metric']}")
                print(f"File type: {results['file_type']}")
                print(f"File path: {results['file_path']}")
                print(f"Total videos: {results['total_videos']}")
                print(f"Detected as OOD: {results['detected_ood']}")
                print(f"Detection rate: {results['detection_rate']}%")
            else:
                print(f"{results['detection_rate']}%")
            
            # If return_all is specified, return the result as a list
            if args.return_all:
                return [results]
        else:
            sys.exit(1)
    
    elif args.results_dir:
        # Process directory
        all_results = process_results_directory(args.results_dir)
        
        if not all_results:
            print("No valid result files found in directory")
            sys.exit(1)
        
        if args.return_all:
            # Return all results as a list for programmatic use
            return all_results
        
        if args.summary:
            # Show summary table
            print(f"\n=== Detection Rate Summary (% flagged as OOD) ===")
            print(f"{'Metric':<40} {'Total':<8} {'OOD':<10} {'Rate':<8}")
            print("-" * 70)
            for result in sorted(all_results, key=lambda x: x['detection_rate'], reverse=True):
                print(f"{result['metric']:<40} {result['total_videos']:<8} {result['detected_ood']:<10} {result['detection_rate']:<8}%")

            # Calculate overall statistics
            total_videos = sum(r['total_videos'] for r in all_results)
            total_detected = sum(r['detected_ood'] for r in all_results)
            overall_rate = (total_detected / total_videos) * 100 if total_videos > 0 else 0

            print("-" * 70)
            print(f"{'OVERALL':<40} {total_videos:<8} {total_detected:<10} {overall_rate:<8.2f}%")
        else:
            # Show individual results
            for result in all_results:
                if args.verbose:
                    print(f"\n=== {result['metric']} ===")
                    print(f"File path: {result['file_path']}")
                    print(f"Total videos: {result['total_videos']}")
                    print(f"Detected as OOD: {result['detected_ood']}")
                    print(f"Detection rate: {result['detection_rate']}%")
                else:
                    print(f"{result['metric']}: {result['detection_rate']}%")

if __name__ == "__main__":
    main()
