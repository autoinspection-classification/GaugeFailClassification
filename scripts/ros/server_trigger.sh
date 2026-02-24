#!/bin/bash
echo "Starting automatic OOD detection monitor..."

# Directory to monitor (relative to script location)
MONITOR_DIR="$(dirname "$0")/../robot_commands"

# File to track processed image pairs
PROCESSED_FILE="$(dirname "$0")/../processed_ood_pairs.txt"
touch "$PROCESSED_FILE"

# Path to fail_server script
FAIL_SERVER_SCRIPT="$(dirname "$0")/fail_server.py"

while true; do
    echo "Checking for new image pairs to process..."
    
    # Get list of PNG files
    png_files=($MONITOR_DIR/*.png)
    
    if [ ${#png_files[@]} -ge 2 ]; then
        # Sort files by timestamp (assuming filename contains timestamp)
        sorted_files=($(printf '%s\n' "${png_files[@]}" | sort))
        
        # Process consecutive pairs
        for i in $(seq 0 $((${#sorted_files[@]} - 2))); do
            prev_image="${sorted_files[$i]}"
            curr_image="${sorted_files[$((i+1))]}"
            
            prev_name=$(basename "$prev_image")
            curr_name=$(basename "$curr_image")
            
            # Create a pair identifier
            pair_id="${prev_name}_${curr_name}"
            
            # Check if this pair has been processed
            if grep -q "$pair_id" "$PROCESSED_FILE"; then
                continue
            fi
            
            echo "Processing image pair: $prev_name -> $curr_name"
            echo "Running OOD detection..."
            
            # Run the fail_server script with these two images
            python3 "$FAIL_SERVER_SCRIPT" "$prev_image" "$curr_image"
            
            if [ $? -eq 0 ]; then
                echo "OOD detection completed for pair: $pair_id"
                echo "$pair_id" >> "$PROCESSED_FILE"
            else
                echo "OOD detection failed for pair: $pair_id"
            fi
        done
    fi
    
    echo "Monitor cycle complete at $(date)"
    sleep 5
done