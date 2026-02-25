import sys, os, random
import gc 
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
from ClassDefinition.Dataset import DatasetSubtask2a, BatchSubtask2a, Entry 
from ClassDefinition.DecoderTransformerModel import AffectScoreDecoder 

required_arguments = []
optional_arguments = {
    "dataPath": f"{SEMROOT}/Data/TRAIN_RELEASE_3SEP2025/train_subtask2a.csv",
    "numEpochs": 10,
    "batchSize": 4,
    "learningRate": 1e-4,
    "modelSaveRoot": f"{SEMROOT}/Artifacts/subtask_2a/",
    "modelSaveSpecific": f"{SEMROOT}/Artifacts/subtask_2a/epoch=5/models.pt",
    "devSetPath": f"{SEMROOT}/Data/TEST/subtask2a_forecasting_user_marker.csv",
    "trainSetPath": f"{SEMROOT}/Data/trainset_subtask_2a.csv",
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

def dev_evaluation_subtask_2a(model, dataset, batch_size, device):
    model.eval()
    dataset.roberta.getModel().eval()
    
    target_users = {6,8,11,16,21,27,29,30,38,41,46,47,50,51,56,59,66,68,74,76,78,86,88,90,93,95,96,98,109,113,114,116,121,128,137,142,144,146,148,153,161,162,167,176,178,182}
    
    # Store {user_id: (latest_pred_v, latest_pred_a)}
    forecast_results = {}

    dataset.setDevBatchList(batch_size)
    arousal_change_predictions = []
    valence_change_predictions = []
    arousal_change_labels = []
    valence_change_labels = []

    with torch.no_grad():
        for dev_batch in dataset.getDevBatchList():
            x_text, x_score, x_is_words, padding_mask = dev_batch.getInputs(device)
            targets = dev_batch.getLabels(device) 

            predictions = model(x_text, x_score, x_is_words, padding_mask=padding_mask)
            pred_v = predictions["valence"]
            pred_a = predictions["arousal"]

            # i is the index within the current batch
            for i, context in enumerate(dev_batch.sample_list):
                # The 'context' is the list of entries the model just looked at.
                # The last entry in this context is the one we want the ID for.
                uid = context[-1].user_id
                
                if uid in target_users:
                    # Overwrite with the latest prediction found for this user
                    #Because windows are created chronologically, the last one seen is the "Final Delta"
                    forecast_results[uid] = (pred_v[i].item(), pred_a[i].item())

            arousal_change_predictions.append(pred_a)
            valence_change_predictions.append(pred_v)
            arousal_change_labels.append(targets[:, 1])
            valence_change_labels.append(targets[:, 0])

    arousal_change_predictions = torch.cat(arousal_change_predictions, dim=0)
    valence_change_predictions = torch.cat(valence_change_predictions, dim=0)
    arousal_change_labels = torch.cat(arousal_change_labels, dim=0)
    valence_change_labels = torch.cat(valence_change_labels, dim=0)

    valence_mae = (valence_change_predictions - valence_change_labels).abs().mean()
    arousal_mae = (arousal_change_predictions - arousal_change_labels).abs().mean()
    
    print(f"Dev MAE — Valence: {valence_mae:.4f}, Arousal: {arousal_mae:.4f}")
    
    p_arousal = torch.corrcoef(
        torch.stack([arousal_change_predictions, arousal_change_labels])
    )[0,1]

    p_valence = torch.corrcoef(
        torch.stack([valence_change_predictions, valence_change_labels])
    )[0,1]
            
    print(f"Pearson R (arousal): {p_arousal:.4f}")
    print(f"Pearson R (valence): {p_valence:.4f}")

    if forecast_results:
        csv_path = "pred_subtask2a.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["user_id", "pred_state_change_valence", "pred_state_change_arousal"])
            for uid in sorted(forecast_results.keys()):
                v, a = forecast_results[uid]
                writer.writerow([uid, round(v, 4), round(a, 4)])
        print(f"Saved forecasting deltas for {len(forecast_results)} users.")

    return valence_mae, arousal_mae

def affective_loss(pred, target):
    mse = F.mse_loss(pred, target)

    # Center the data
    vx = pred - torch.mean(pred)
    vy = target - torch.mean(target)

    # Calculate variance with a slightly larger epsilon for stability
    pred_norm = torch.norm(vx, p=2)
    target_norm = torch.norm(vy, p=2)

    #A add a check to avoid division by near zero.
    if pred_norm < 1e-6 or target_norm < 1e-6:
        return mse + torch.tensor(1.0, device=pred.device) # Return 1.0 (no correlation) + MSE

    pearson = 1 - (torch.sum(vx * vy) / (pred_norm * target_norm + 1e-8))
    return 0.1 * mse + 0.9 * pearson

def trainingLoop(
    model,
    optimizer,
    dataset: DatasetSubtask2a,
    device
):
    batch_size = int(g_ArgParse.get("batchSize"))
    num_epochs = int(g_ArgParse.get("numEpochs"))

    dataset.setTrainBatchList(batch_size)
    train_batch_list = dataset.getTrainBatchList()

    criterion = affective_loss # torch.nn.HuberLoss() # affective_loss # torch.nn.MSELoss() # affective_loss() # torch.nn.SmoothL1Loss() 
    # scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

    number_of_batches = len(train_batch_list)
    dev_evaluation_subtask_2a(model, dataset, batch_size, device)
    epoch_save_path = g_ArgParse.get("modelSaveRoot") + f"epoch=0/models.pt" 
    save_model_and_bins(
        model, 
        dataset.roberta,
        epoch_save_path
    )
    print("Beginning training loop")
        
    for epoch in range(num_epochs):
        # dataset.shuffle()
        train_losses = []
        model.train()
        dataset.roberta.getModel().train()

        for j in range(number_of_batches):
            if j % 50 == 0:
                print(f"\tEpoch:{epoch+1}/{num_epochs}\tbatch:{j}/{number_of_batches}")

            batch = train_batch_list[j]

            
            # optimizer.zero_grad()

            ####
            # features to model:
            #   CLS 
            #   is_words 
            #   scores 
            x_text, x_score, x_is_words, padding_mask = batch.getInputs(device)
            x_text = x_text.to(device)
            x_score = x_score.to(device)
            x_is_words = x_is_words.to(device)
            padding_mask = padding_mask.to(device)
            targets = batch.getLabels(device) # (B, 2) -> [valence_diff, arousal_diff]
            

            predictions = model(x_text, x_score, x_is_words, padding_mask=padding_mask)

            pred_v, pred_a = predictions["valence"], predictions["arousal"]
            true_v, true_a = targets[:, 0], targets[:, 1]
            
            v_loss = criterion(pred_v, true_v)
            a_loss = criterion(pred_a, true_a)
            loss = (v_loss + a_loss)/8 
            ####

            loss.backward()

            # gradient clipping
            
            # hardware issues make our batches smaller, so we carry gradients so it's not all spiky 
            if (j + 1) % 8 == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                torch.nn.utils.clip_grad_norm_(dataset.roberta.getParameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
            if ((j + 1) % 2 == 0):
                gc.collect()
                torch.cuda.empty_cache()
            
            train_losses.append(loss.item())

            del batch, x_text, x_score, x_is_words, padding_mask, targets, predictions

            if j % 50 == 0:
                print(f"\tValence loss: {v_loss}")
                print(f"\tArousal loss: {a_loss}")

        avg_train_loss = sum(train_losses) / max(len(train_losses), 1)
        print(f"Epoch {epoch+1}/{num_epochs} average train loss: {avg_train_loss:.4f}")
        
        dev_evaluation_subtask_2a(model, dataset, batch_size, device)
        
        epoch_save_path = g_ArgParse.get("modelSaveRoot") + f"epoch={epoch+1}/models.pt" 
        save_model_and_bins(
            model,
            dataset.roberta,
            epoch_save_path
        )


def save_model_and_bins(
        model,
        roberta,
        path
    ):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "roberta": roberta.getModel().state_dict()
    }, path)
    print(f"Saved models to {path}")



def main(inputArguments):
    initialize(inputArguments)
    eval_mode = (g_ArgParse.get("mode") == "eval")
    dataPath = g_ArgParse.get("dataPath") 
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    roberta = Roberta(device)
    print(f"Device: {device}")

    dataset = DatasetSubtask2a(
        dataPath, 
        roberta,
        eval_mode=eval_mode, devSetPath=g_ArgParse.get("devSetPath"), trainSetPath=g_ArgParse.get("trainSetPath")
    )
    dataset.printSetDistribution()

    model = AffectScoreDecoder()
    model.to(device)

    if(eval_mode):
        print("Working in eval mode. Evaluating presaved models.")
        checkpoint = torch.load(g_ArgParse.get("modelSaveSpecific"), map_location=device)
        model.load_state_dict(checkpoint["model"])
        roberta.getModel().load_state_dict(checkpoint["roberta"])
        # evaluate_arousal_mae(modelA, modelB, modelD, modelG, modelH, dataset, int(g_ArgParse.get("batchSize")))
        batch_size = int(g_ArgParse.get("batchSize"))
        dev_evaluation_subtask_2a(model, dataset, batch_size, device)
        # dataset_analysis(dataset)
    else:
        print("Working in training mode.")
        learning_rate = float(g_ArgParse.get("learningRate"))

        optimizer = torch.optim.AdamW([
            {"params": model.parameters(), "lr": learning_rate},
            {"params": roberta.getParameters(), "lr": 2e-5}] # ,weight_decay=0.01
        )
    
        dataset.writeOutDevSet()
        dataset.writeOutTrainSet()

        trainingLoop(
            model,
            optimizer,
            dataset,
            device
        )
    


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except Exception as e:
        g_Logger.logger.exception(e)
        exit(1)
