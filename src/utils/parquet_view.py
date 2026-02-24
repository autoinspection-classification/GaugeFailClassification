import pandas as pd
import numpy as np
import sys

# Example call
# python src/parquet_view.py data/test-datamodule/4c6d254e-080b-47f0-b65a-ebdeb655c70d.1736422137073319984.1736422450726799840.1736422309505352329.1736422357769581597.protocolv2.Phase\ A/episode.parquet 

# Get the filepath as the first command line arg
filepath = sys.argv[1]

df = pd.read_parquet(filepath, engine='pyarrow')
# Print the first X lines
X = 10
print(df.head(X))
# And the last X lines
print(df.tail(X))

# Then state the shape of every column
for col in df.columns:
    # Look at the first row's entry for each column
    # Try to numpy it, if it is a tensor (not a (1,) shape) then
    # report this shape, otherwise report the original type
    row_index = 3
    try:
        data = df[col].iloc[row_index]
        entry = np.array(data)
        if entry.shape == ():
            print(f'{col}: {type(data)}')
        else:
            print(f'{col}: {type(data)}, shape={entry.shape}')
    except Exception as e:
        print(f'{col}: {type(data)}')

    # We tend to find that each observation is 47 dimensional, and each action is 31 dimensional

# As discussed with Sean Cheong at Watney:
# Only do joins on the timestamp column (not the unix timestamps)
# Mp4s are not synbced to eachother (chest left/right are not synced up)
# To get the data associated with a specific state is to:
# 1) get the timestamp of the desired state/action from the parquet file
# 2) decode the latest frame from each video using the video timestamp (pts) that is less than or equal to the parquet timestamp