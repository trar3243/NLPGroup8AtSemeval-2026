# Semeval2026 nlpgroup8 Code Submission

These are instructions for running our training and inference code. If you run into any issues, please do not hesitate to reach out to me, trar3243@colorado.edu

## Directory Layout
There are 6 subdirectories, as follows: 
* `training_subtask_2b`
* `inference_subtask_1`
* `training_subtask_2a`
* `training_subtask_1`
* `inference_subtask_2a`
* `inference_subtask_2b`

As suggested by the names, these 6 directories are training and inference subtask combinations. Although there is a lot in common between the contents for most of them, they were separated for simplicity.

## System Requirements

### Packages
Across all subtasks, the following packages must be installed: `torch`, `transformers`, `pandas`, `scikit-learn`, `torchmetrics`, `seaborn`.

* Within each of the subdirectories (at the first layer in each subdirectory) is an install shell script called `installDependencies.sh`. You can run this to install all needed packages if desired.

### Hardware
All subtasks were trained and evaluated on a machine with 16GB of RAM. 

* **Subtask 1:** Runs on the CPU for both training and inference. 
* **Subtask 2a and 2b:** Run on a GPU for both training and inference. Training in particular for subtask 2a on a local CPU runs into segmentation faults. 
    * **GPU used:** PNY NVIDIA RTX2000 BLACKWELL (4352 CUDA cores, 136 Tensor cores, 34 RT cores, 16GB of VRAM).
    * For these subtasks, it is expected that `torch.cuda.is_available()` evaluates to true on these scripts. 

## Running Scripts

### Downloading Model Weights and Data
* **Model Weights:** Available on Zenodo. Download the `Inference.zip` file for inference at [https://doi.org/10.5281/zenodo.18778021](https://doi.org/10.5281/zenodo.18778021).
* **Data:** The test and training data are hosted by the Task2 Administrators. This repository expects a `Data/` directory under each primary directory, with subfolders that can be downloaded from their site. 

### Running Inference Scripts (Reproducing Submission)
For each subtask, the script run will create a new `pred_subtask_X.csv` file. 

**Subtask 1:**
1. Change current working directory: `cd inference_subtask_1`
2. Recursively copy the Artifacts directory: `cp -r /path/to/Artifacts/ ./`
   After doing this, your directory layout should look like:
       installDependencies.sh
       Data/
       Artifacts/
       ClassDefinition/
       Main/
3. Add the `SEMROOT` global environment variable: `source ./.env`
4. Run the script: `python3 ./Main/main_subtask_1.py`

**Subtask 2a:**
1. Change current working directory: `cd inference_subtask_2a`
2. Recursively copy the Artifacts directory: `cp -r /path/to/Artifacts/ ./`
3. Add the `SEMROOT` global environment variable: `source ./.env`
4. Run the script: `python3 Main/main_subtask_2a.py`

**Subtask 2b:**
1. Change current working directory: `cd inference_subtask_2b`
2. Recursively copy the Artifacts directory: `cp -r /path/to/Artifacts/ ./`
3. Add the `SEMROOT` global environment variable: `source ./.env`
4. Run the script: `python3 ./Main/main_subtask_2b.py`

### Running Training Scripts
The `Artifacts` directory does not need to be downloaded for running the training scripts. The training scripts will, once an epoch and immediately after initial init, write out their models to a newly-created `Artifacts` directory.

For all training subtasks, follow these instructions: 
1. Change current working directory to the training directory for whichever subtask you choose (e.g., `cd training_subtask_2b`).
2. Source in the .env file: `source ./.env`
3. Run the relevant script: `python3 ./Main/main_subtask_X.py` (All main driver scripts follow similar naming paradigms).

**NOTE - Expected Training Times:**
* **Subtask 1:** Over a day
* **Subtask 2a:** ~2 hours
* **Subtask 2b:** ~30 minutes

## Model Weights
* **Subtask 1 uses:** `Artifacts/subtask_1/epoch=4/models.pt`
* **Subtask 2a uses:** `Artifacts/subtask_2a/epoch=5/models.pt`
* **Subtask 2b uses:** `Artifacts/subtask_2b/epoch=4_saved/models.pt`
