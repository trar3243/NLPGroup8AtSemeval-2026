# Semeval2026 nlpgroup8 code submission 
These are instructions for running our training and inference code. If you run into any issues, please do not hesitate to reach out to me, trar3243@colorado.edu 

Directory layout:
    There are 6 subdirectories, as follows: 
        training_subtask_2b/
        inference_subtask_1/
        training_subtask_2a/
        training_subtask_1/
        inference_subtask_2a/
        inference_subtask_2b/
    As suggested by the names, these 6 directories are training X subtask combinations. Although there is a lot in common between the contents for most of them, they were seperated to deal with some backwards compatability issues. 

System requirements:
    Packages:
        Across all subtasks, the following packages must be installed: torch, transformers, pandas, scikit-learn, torchmetrics, seaborn
            Within each of the subdirectories (at the first layer in each subdirectory) is an install shell script called installDependencies.sh. You can run this to install all needed packages if desired.
    Hardware: 
        All subtasks were trained and evaluated on a machine with 16GB of RAM. 
        Subtask1 runs on the cpu for both training and inference. 
        Subtask2a and subtask2b run on a GPU for both training and inference. Training in particular for subtask2a on my local CPU runs into segmentation faults. 
            GPU used: PNY NVIDIA RTX2000 BLACKWELL
                4352 CUDA cores, 136 Tensor cores, 34 RT cores, 16GB of VRAM 
            For these subtasks, it is expected that "torch.cuda.is_available()" evaluates to true on these scripts. 

Running scripts:
    Downloading model weights:
        The model weights are available on Zenodo. Download the Inference.zip file for inference. You ought to be able to find these at https://doi.org/10.5281/zenodo.18778021
    The test and training data are hosted by the Task2 Administrators. This repository expects a Data/ directory under each primary directory, with subfolders that can be downloaded from their site. 
    Running inference scripts on test data to reproduce submission:
        
        subtask 1:
            Change current working directory to inference_subtask_1 
            Recursively copy the "Artifacts" directory to your current working directory (cp -r /path/to/Artifacts/ ./). After you have done this, you should see the following directory layout:
                $ ls -ltr ./
                installDependencies.sh
                Data/
                Artifacts/
                ClassDefinition/
                Main/
            Add the SEMROOT global environment variable. There is a hidden file in the current directory (inference_subtask_1) called ".env". run the command "source ./.env". This will set the global environment variable SEMROOT to your current working directory.
            Run the script: python3 ./Main/main_subtask_1.py
                This script run will create a new pred_subtask_1.csv file. This ought to be identical to the corresponding file we submitted in January. 
        
        subtask 2a:
            Change current working directory to inference_subtask_2a 
            Recursively copy the "Artifacts" directory to your current working directory (cp -r /path/to/Artifacts/ ./). After you have done this, you should see the following directory layout:
                $ ls -ltr ./
                installDependencies.sh
                Data/
                Artifacts/
                ClassDefinition/
                Main/
            Add the SEMROOT global environment variable. There is a hidden file in the current directory (inference_subtask_2a) called ".env". run the command "source ./.env". This will set the global environment variable SEMROOT to your current working directory.
            Run the script: python3 Main/main_subtask_2a.py
                This script run will create a new pred_subtask_2a.csv file. This ought to be identical to the corresponding file we submitted in January. 
        
        subtask 2b:
            Change current working directory to inference_subtask_2b 
            Recursively copy the "Artifacts" directory to your current working directory (cp -r /path/to/Artifacts/ ./). After you have done this, you should see the following directory layout:
                $ ls -ltr ./
                total 57
                installDependencies.sh
                Data/
                Artifacts/
                ClassDefinition/
                Main/
            Add the SEMROOT global environment variable. There is a hidden file in the current directory (inference_subtask_2b) called ".env". run the command "source ./.env". This will set the global environment variable SEMROOT to your current working directory.
            Run the script: python3 ./Main/main_subtask_2b.py
                This script run will create a new pred_subtask_2b.csv file. This ought to be identical to the corresponding file we submitted in January. 

    Running training scripts:
        The Artifacts directory does not need to be downloaded for running the training scripts. The training scripts will, once an epoch and immediately after initial init, write out their models to a newly-created "Artifacts" directory.
        For all training subtasks, follow these instructions: 
            Change current working directory to the training directory for whichever subtask you choose (for example, training_subtask_2b)
            As in inference, source in the .env file (source ./.env)
            Run the relevant script (for example, "python3 ./Main/main_subtask_2b.py". All main driver scripts follow similar naming paradigms.)
        NOTE: the subtask 1 training took over a day on my machine. Subtask 2a takes approximately two hours, and subtask 2b takes approximately 30 minutes. 

Model weights: 
    Subtask 1 uses: Artifacts/subtask_1/epoch=4/models.pt
    Subtask 2a uses: Artifacts/subtask_2a/epoch=5/models.pt
    Subtask 2b uses: Artifacts/subtask_2b/epoch=4_saved/models.pt 
