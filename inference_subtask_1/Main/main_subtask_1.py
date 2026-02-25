import sys, os, random
import torch
import torch.nn.functional as F
from torchmetrics.classification import F1Score, Accuracy, Precision, Recall
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from collections import Counter
import csv

SEMROOT = os.environ['SEMROOT']
sys.path.append(SEMROOT)

from ClassDefinition.Utils import Logger, ArgumentParser
from ClassDefinition.Roberta import Roberta
from ClassDefinition.Dataset import DatasetSubtask1, BatchSubtask1, Entry 
from ClassDefinition.AffectClassifier import VersionAAffectClassifier, VersionBAffectClassifier, VersionDAffectClassifier, VersionGAffectClassifier, VersionHAffectClassifier
from Main.evaluation import evaluate_arousal_mae, dataset_analysis   

required_arguments = []
optional_arguments = {
    "dataPath": f"{SEMROOT}/Data/TRAIN_RELEASE_3SEP2025/train_subtask1.csv",
    "numEpochs": 5,
    "batchSize": 16,
    "learningRate": 1e-3,
    "modelSaveRoot": f"{SEMROOT}/Artifacts/subtask_1/",
    "modelSaveSpecific": f"{SEMROOT}/Artifacts/subtask_1/epoch=4/models.pt",
    # "devSetPath": f"{SEMROOT}/Data/devset_subtask_1.csv",
    "devSetPath": f"{SEMROOT}/DATA/TEST/test_subtask1.csv",
    "trainSetPath": f"{SEMROOT}/Data/trainset_subtask_1.csv",
    "mode": "eval"
}
g_Logger = Logger(__name__)
g_ArgParse = ArgumentParser()
print = g_Logger.print

USAGE = """
main.py
"""


def initialize(inputArguments):
    print(f"ScriptName: {__file__}")
    g_ArgParse.setArguments(inputArguments, required_arguments, optional_arguments)
    if(g_ArgParse.get("mode") not in ["train", "eval"]):
        raise Exception(f"Supplied mode {g_ArgParse.get('mode')} not in train,eval")
    g_ArgParse.printArguments()

def getOrdinalLabel(true_class_indices, num_bins):
    batch_size = true_class_indices.size(0)
    K = num_bins - 1  # number of ordinal output units

    thresholds = torch.arange(K, device=true_class_indices.device).unsqueeze(0)  
    indices_expanded = true_class_indices.unsqueeze(1)                           

    ordinal_matrix = (indices_expanded > thresholds).float()
    return ordinal_matrix

def trainingLoop(
    modelA,modelB,modelD,modelG,modelH,
    optimizerA,optimizerB,optimizerD,optimizerG,optimizerH,
    dataset: DatasetSubtask1,
):
    batch_size = int(g_ArgParse.get("batchSize"))
    num_epochs = int(g_ArgParse.get("numEpochs"))

    dataset.setTrainBatchList(batch_size)
    train_batch_list = dataset.getTrainBatchList()

    criterionA = torch.nn.SmoothL1Loss() 
    criterionB = torch.nn.SmoothL1Loss() 
    criterionD = torch.nn.CrossEntropyLoss()
    criterionG = torch.nn.BCEWithLogitsLoss()
    criterionH = torch.nn.BCEWithLogitsLoss()
    number_of_batches = len(train_batch_list)
    evaluate_arousal_mae(modelA, modelB, modelD, modelG, modelH, dataset, int(g_ArgParse.get("batchSize")))
    epoch_save_path = g_ArgParse.get("modelSaveRoot") + f"epoch=0/models.pt" 
    save_model_and_bins(
        modelA, modelB, modelD,modelG,modelH,
        dataset.robertaA, dataset.robertaB, dataset.robertaD, dataset.robertaG, dataset.robertaH,
        epoch_save_path
    )
    print("Beginning training loop")
        
    for epoch in range(num_epochs):
        dataset.shuffle()
        train_losses = []
        modelA.train()
        modelB.train()
        modelD.train()
        modelG.train()
        modelH.train()
        dataset.robertaA.getModel().train()
        dataset.robertaB.getModel().train()
        dataset.robertaD.getModel().train()
        dataset.robertaG.getModel().train()
        dataset.robertaH.getModel().train()

        for j in range(number_of_batches):
            if j % 10 == 0:
                print(
                    f"\tEpoch:{epoch+1}/{num_epochs}\tbatch:{j}/{number_of_batches}"
                )

            batch = train_batch_list[j]

            # CLS embeddings
            cls_embeddingsA = batch.getClsEmbeddingsA()
            cls_embeddingsB = batch.getClsEmbeddingsB()
            cls_embeddingsD = batch.getClsEmbeddingsD()
            cls_embeddingsG = batch.getClsEmbeddingsG()
            cls_embeddingsH = batch.getClsEmbeddingsH()
            user_indices = batch.getUserIndices()
            is_words = batch.getIsWords()

            # labels
            arousalLabels = batch.arousalLabelList
            valenceLabels = batch.valenceLabelList
            
            arousalLabelsA = (arousalLabels + 1)/2
            valenceLabelsA = (valenceLabels + 2)/4
            
            arousalLabelsB = arousalLabels
            valenceLabelsB = valenceLabels
            
            arousalLabelsD = (arousalLabels + 1).to(torch.long)
            valenceLabelsD = (valenceLabels + 2).to(torch.long)
            
            arousalLabelsG = getOrdinalLabel(arousalLabelsD, 3)
            valenceLabelsG = getOrdinalLabel(valenceLabelsD, 5)

            # Version H uses the same ordinal labels as G
            arousalLabelsH = arousalLabelsG
            valenceLabelsH = valenceLabelsG

            optimizerA.zero_grad()
            optimizerB.zero_grad()
            optimizerD.zero_grad()
            optimizerG.zero_grad()
            optimizerH.zero_grad()

            # model predictions (removed lexicon)
            predictionsA = modelA(cls_embeddingsA, user_indices, is_words)
            predictionsB = modelB(cls_embeddingsB, user_indices, is_words)
            predictionsD = modelD(cls_embeddingsD, user_indices, is_words)
            predictionsG = modelG(cls_embeddingsG, user_indices, is_words)
            predictionsH = modelH(cls_embeddingsH, user_indices, is_words)

            # losses
            valence_loss_A = criterionA(predictionsA["valence"], valenceLabelsA)
            arousal_loss_A = criterionA(predictionsA["arousal"], arousalLabelsA)
            lossA = valence_loss_A + arousal_loss_A
            lossA.backward()

            valence_loss_B = criterionB(predictionsB["valence"], valenceLabelsB)
            arousal_loss_B = criterionB(predictionsB["arousal"], arousalLabelsB)
            lossB = valence_loss_B + arousal_loss_B
            lossB.backward()

            valence_loss_D = criterionD(predictionsD["valence"], valenceLabelsD)
            arousal_loss_D = criterionD(predictionsD["arousal"], arousalLabelsD)
            lossD = valence_loss_D + arousal_loss_D
            lossD.backward()

            # Version G: ordinal BCE-with-logits
            valence_loss_G = criterionG(predictionsG["valence"], valenceLabelsG)
            arousal_loss_G = criterionG(predictionsG["arousal"], arousalLabelsG)
            lossG = valence_loss_G + arousal_loss_G
            lossG.backward()


            # Version H: dual ordinal
            valence_loss_H = criterionH(predictionsH["valence"], valenceLabelsH)
            arousal_loss_H = criterionH(predictionsH["arousal"], arousalLabelsH)
            lossH = valence_loss_H + arousal_loss_H
            lossH.backward()

            # gradient clipping
            torch.nn.utils.clip_grad_norm_(modelA.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(dataset.robertaA.getParameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(modelB.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(dataset.robertaB.getParameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(modelD.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(dataset.robertaD.getParameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(modelG.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(dataset.robertaG.getParameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(modelH.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(dataset.robertaH.getParameters(), 1.0)

            # optimizers
            optimizerA.step()
            optimizerB.step()
            optimizerD.step()
            optimizerG.step()
            optimizerH.step()

            train_losses.extend([lossA.item(), lossB.item(), lossD.item(), lossG.item(), lossH.item()])

        avg_train_loss = sum(train_losses) / max(len(train_losses), 1)
        print(f"Epoch {epoch+1}/{num_epochs} average train loss: {avg_train_loss:.4f}")
        
        evaluate_arousal_mae(modelA, modelB, modelD, modelG, modelH, dataset, int(g_ArgParse.get("batchSize")))
        
        epoch_save_path = g_ArgParse.get("modelSaveRoot") + f"epoch={epoch+1}/models.pt" 
        save_model_and_bins(
            modelA, modelB, modelD,modelG,modelH,
            dataset.robertaA, dataset.robertaB, dataset.robertaD, dataset.robertaG, dataset.robertaH,
            epoch_save_path
        )


def save_model_and_bins(
        modelA, modelB, modelD, modelG, modelH, 
        robertaA, robertaB, robertaD, robertaG, robertaH,
        path
    ):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "modelA": modelA.state_dict(),
        "modelB": modelB.state_dict(),
        "modelD": modelD.state_dict(),
        "modelG": modelG.state_dict(),
        "modelH": modelH.state_dict(),
        "robertaA": robertaA.getModel().state_dict(),
        "robertaB": robertaB.getModel().state_dict(),
        "robertaD": robertaD.getModel().state_dict(),
        "robertaG": robertaG.getModel().state_dict(),
        "robertaH": robertaH.getModel().state_dict()
    }, path)
    print(f"Saved models to {path}")



def main(inputArguments):
    initialize(inputArguments)
    eval_mode = (g_ArgParse.get("mode") == "eval")
    dataPath = g_ArgParse.get("dataPath") 
    robertaA = Roberta()
    robertaB = Roberta()
    robertaD = Roberta()
    robertaG = Roberta()
    robertaH = Roberta()

    dataset = DatasetSubtask1(
        dataPath, 
        robertaA, robertaB, robertaD, robertaG, robertaH,
        eval_mode=eval_mode, devSetPath=g_ArgParse.get("devSetPath"), trainSetPath=g_ArgParse.get("trainSetPath")
    )
    dataset.printSetDistribution()

    modelA = VersionAAffectClassifier(dataset.number_of_users)
    modelB = VersionBAffectClassifier(dataset.number_of_users)
    modelD = VersionDAffectClassifier(dataset.number_of_users)
    modelG = VersionGAffectClassifier(dataset.number_of_users)
    modelH = VersionHAffectClassifier(dataset.number_of_users)

    if(eval_mode):
        print("Working in eval mode. Evaluating presaved models.")
        checkpoint = torch.load(g_ArgParse.get("modelSaveSpecific"), map_location="cpu")
        modelA.load_state_dict(checkpoint["modelA"])
        modelB.load_state_dict(checkpoint["modelB"])
        modelD.load_state_dict(checkpoint["modelD"])
        modelG.load_state_dict(checkpoint["modelG"])
        modelH.load_state_dict(checkpoint["modelH"])
        robertaA.getModel().load_state_dict(checkpoint["robertaA"])
        robertaB.getModel().load_state_dict(checkpoint["robertaB"])
        robertaD.getModel().load_state_dict(checkpoint["robertaD"])
        robertaG.getModel().load_state_dict(checkpoint["robertaG"])
        robertaH.getModel().load_state_dict(checkpoint["robertaH"])
        evaluate_arousal_mae(modelA, modelB, modelD, modelG, modelH, dataset, int(g_ArgParse.get("batchSize")))
        # dataset_analysis(dataset)
    else:
        print("Working in training mode.")
        learning_rate = float(g_ArgParse.get("learningRate"))

        optimizerA = torch.optim.AdamW([
            {"params": modelA.parameters(), "lr": learning_rate},
            {"params": robertaA.getParameters(), "lr": 2e-5},
        ])
        optimizerB = torch.optim.AdamW([
            {"params": modelB.parameters(), "lr": learning_rate},
            {"params": robertaB.getParameters(), "lr": 2e-5},
        ])
        optimizerD = torch.optim.AdamW([
            {"params": modelD.parameters(), "lr": learning_rate},
            {"params": robertaD.getParameters(), "lr": 2e-5},
        ])

        optimizerG = torch.optim.AdamW([
            {"params": modelG.parameters(), "lr": learning_rate},
            {"params": robertaG.getParameters(), "lr": 2e-5}
        ])

        optimizerH = torch.optim.AdamW([
            {"params": modelH.parameters(), "lr": learning_rate},
            {"params": robertaH.getParameters(), "lr": 2e-5},  # separate encoder for H
        ])
    
        dataset.writeOutDevSet()
        dataset.writeOutTrainSet()

        trainingLoop(
            modelA, modelB, modelD, modelG, modelH,
            optimizerA, optimizerB, optimizerD, optimizerG, optimizerH, 
            dataset
        )
    


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except Exception as e:
        g_Logger.logger.exception(e)
        exit(1)
