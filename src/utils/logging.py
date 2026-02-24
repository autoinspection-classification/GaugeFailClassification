import wandb 
import os
import numpy as np
import pickle
import tempfile
import matplotlib.pyplot as plt
import datetime
import sys
import io

from pathlib import Path

from pytorch_lightning.loggers import WandbLogger

# ----------------------------------------------------------------

def get_utils_folder():
    # Get the path to the utils folder
    current_file_path = os.path.abspath(__file__)
    utils_folder = os.path.dirname(current_file_path)
    return utils_folder

def get_src_folder():
    # Get the path to the src folder
    utils_folder = get_utils_folder()
    src_folder = os.path.dirname(utils_folder)
    return src_folder

def get_repo_folder():
    # Get the path to the repo folder
    src_folder = get_src_folder()
    repo_folder = os.path.dirname(src_folder)
    return repo_folder

def get_datasets_folder():
    # Get the path to the repo folder
    src_folder = get_src_folder()

    return str(Path(src_folder) / "data" / "datasets")

def get_assets_folder():
    # Get the path to the assets folder
    repo_folder = get_repo_folder()
    assets_folder = os.path.join(repo_folder, "assets")
    return assets_folder

# ----------------------------------------------------------------
    
def get_wandb_logger(entity_name, project_name, run_name):
    # This closes up the old run
    run = init_new_wandb_run(entity_name, project_name, run_name)
    return WandbLogger(
        project=project_name,
        name=run.name,
    )

# ----------------------------------------------------------------

def get_timestamp():
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")  
    return timestamp

def init_new_wandb_run(entity, project_name, name_prefix):
    run_name = f"{name_prefix}-{get_timestamp()}"
    # Finish old run, start new one
    wandb.finish()
    # and setup pytorch lightning logger (we use standard wandb
    # to log test images, and pytorch lightning's wrapper for 
    # use in other pytorch lightning callback functions).
    # It is important that they are logging to the same place
    run = wandb.init(
        entity=entity,
        project=project_name,
        name=run_name,
        #mode="offline",
    )
    return run
