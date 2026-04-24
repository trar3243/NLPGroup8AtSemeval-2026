import sys, os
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

g_Logger = Logger(__name__)
print = g_Logger.print


def plot_confusion(confusion, title, axes):
    plt.figure(figsize=(6,5))
    sns.heatmap(confusion, annot=True, fmt="d", cmap="Blues",
                xticklabels=axes, yticklabels=axes)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    # plt.show()



def evaluate_arousal_mae(
    modelA: torch.nn.Module,
    modelB: torch.nn.Module,
    modelD: torch.nn.Module,
    modelG: torch.nn.Module,
    modelH: torch.nn.Module,
    dataset: DatasetSubtask1,
    batch_size: int
) -> float:

    modelA.eval()
    modelB.eval()
    modelD.eval()
    modelG.eval()
    modelH.eval()
    dataset.robertaA.getModel().eval()
    dataset.robertaB.getModel().eval()
    dataset.robertaD.getModel().eval()
    dataset.robertaG.getModel().eval()

    dataset.setDevBatchList(batch_size)
    arousal_predictions = []
    valence_predictions = []
    arousal_predictions_A = []
    valence_predictions_A = []
    arousal_predictions_B = []
    valence_predictions_B = []
    arousal_predictions_D = []
    valence_predictions_D = []
    arousal_predictions_G = []
    valence_predictions_G = []
    arousal_predictions_H = []
    valence_predictions_H = []
    arousal_labels=[]
    valence_labels=[]

    arousal_predictions_continuous_A = []
    valence_predictions_continuous_A = []
    arousal_predictions_continuous_B = []
    valence_predictions_continuous_B = []
    arousal_predictions_continuous_D = []
    valence_predictions_continuous_D = []
    arousal_predictions_continuous_G = []
    valence_predictions_continuous_G = []
    arousal_predictions_continuous_H = []
    valence_predictions_continuous_H = []
    arousal_predictions_continuous = []
    valence_predictions_continuous = []

    with torch.no_grad():
        for dev_batch in dataset.getDevBatchList():
            cls_embeddingsA = dev_batch.getClsEmbeddingsA()
            cls_embeddingsB = dev_batch.getClsEmbeddingsB()
            cls_embeddingsD = dev_batch.getClsEmbeddingsD()
            cls_embeddingsG = dev_batch.getClsEmbeddingsG()
            cls_embeddingsH = dev_batch.getClsEmbeddingsH()
            user_indices = dev_batch.getUserIndices()
            is_words = dev_batch.getIsWords()

            # class labels
            arousalLabels = (dev_batch.arousalLabelList + 1.0).to(torch.long)
            valenceLabels = (dev_batch.valenceLabelList + 2.0).to(torch.long)


            # get predictions of the model
            predictionsA = modelA(cls_embeddingsA, user_indices, is_words)
            predictionsB = modelB(cls_embeddingsB, user_indices, is_words)
            predictionsD = modelD(cls_embeddingsD, user_indices, is_words)
            predictionsG = modelG(cls_embeddingsG, user_indices, is_words)
            predictionsH = modelH(cls_embeddingsH, user_indices, is_words)

            predictionsAArousal = torch.round(predictionsA["arousal"] * 2)
            predictionsAValence = torch.round(predictionsA["valence"] * 4)
            predictionsAArousalCont = predictionsA["arousal"] * 2
            predictionsAValenceCont = predictionsA["valence"] * 4

            predictionsBArousal = torch.round(
                torch.clamp(predictionsB["arousal"] + 1,
                min=0, max=2)
            )
            predictionsBValence = torch.round(
                torch.clamp(predictionsB["valence"] + 2,
                min=0, max=4)
            )
            predictionsBArousalCont = torch.clamp(predictionsB["arousal"] + 1,min=0.0, max=2.0)
            predictionsBValenceCont = torch.clamp(predictionsB["valence"] + 2,min=0.0, max=4.0)

            predictionsDArousal = predictionsD["arousal"].argmax(dim=-1)
            predictionsDValence = predictionsD["valence"].argmax(dim=-1)
            predictionsDArousalProb = torch.softmax(predictionsD["arousal"], dim=-1)
            predictionsDValenceProb = torch.softmax(predictionsD["valence"], dim=-1)
            arousal_classes = torch.arange(3, device=predictionsDArousalProb.device).float()
            valence_classes = torch.arange(5, device=predictionsDArousalProb.device).float()
            predictionsDArousalCont = (predictionsDArousalProb * arousal_classes).sum(dim=-1) # weighted sums
            predictionsDValenceCont = (predictionsDValenceProb * valence_classes).sum(dim=-1)

            predictionsGArousal = (torch.sigmoid(predictionsG["arousal"]) > 0.5).sum(dim=1)
            predictionsGValence = (torch.sigmoid(predictionsG["valence"]) > 0.5).sum(dim=1)
            predictionsGArousalCont = (torch.sigmoid(predictionsG["arousal"])).sum(dim=1) # sum of the probabilities
            predictionsGValenceCont = (torch.sigmoid(predictionsG["valence"])).sum(dim=1)


            predictionsHArousal = (torch.sigmoid(predictionsH["arousal"]) > 0.5).sum(dim=1)
            predictionsHValence = (torch.sigmoid(predictionsH["valence"]) > 0.5).sum(dim=1)
            predictionsHArousalCont = (torch.sigmoid(predictionsH["arousal"])).sum(dim=1) # sum of the probabilities
            predictionsHValenceCont = (torch.sigmoid(predictionsH["valence"])).sum(dim=1)

            arousal_predictions_A.append(predictionsAArousal.to(torch.long))
            valence_predictions_A.append(predictionsAValence.to(torch.long))
            arousal_predictions_B.append(predictionsBArousal.to(torch.long))
            valence_predictions_B.append(predictionsBValence.to(torch.long))
            arousal_predictions_D.append(predictionsDArousal.to(torch.long))
            valence_predictions_D.append(predictionsDValence.to(torch.long))
            arousal_predictions_G.append(predictionsGArousal.to(torch.long))
            valence_predictions_G.append(predictionsGValence.to(torch.long))
            arousal_predictions_H.append(predictionsHArousal.to(torch.long))
            valence_predictions_H.append(predictionsHValence.to(torch.long))

            arousal_predictions_continuous_A.append(predictionsAArousalCont.to(torch.float32))
            valence_predictions_continuous_A.append(predictionsAValenceCont.to(torch.float32))
            arousal_predictions_continuous_B.append(predictionsBArousalCont.to(torch.float32))
            valence_predictions_continuous_B.append(predictionsBValenceCont.to(torch.float32))
            arousal_predictions_continuous_D.append(predictionsDArousalCont.to(torch.float32))
            valence_predictions_continuous_D.append(predictionsDValenceCont.to(torch.float32))
            arousal_predictions_continuous_G.append(predictionsGArousalCont.to(torch.float32))
            valence_predictions_continuous_G.append(predictionsGValenceCont.to(torch.float32))
            arousal_predictions_continuous_H.append(predictionsHArousalCont.to(torch.float32))
            valence_predictions_continuous_H.append(predictionsHValenceCont.to(torch.float32))

            arousalVotes = torch.stack([
                predictionsAArousal.to(torch.long),
                predictionsBArousal.to(torch.long),
                predictionsDArousal.to(torch.long),
                predictionsGArousal.to(torch.long),
                predictionsHArousal.to(torch.long)], dim=0
            )
            valenceVotes = torch.stack([
                predictionsAValence.to(torch.long),
                predictionsBValence.to(torch.long),
                predictionsDValence.to(torch.long),
                predictionsGValence.to(torch.long),
                predictionsHValence.to(torch.long)], dim=0
            )
            arousalVotesCont = torch.stack([
                predictionsAArousalCont.to(torch.float32),
                predictionsBArousalCont.to(torch.float32),
                predictionsDArousalCont.to(torch.float32),
                predictionsGArousalCont.to(torch.float32),
                predictionsHArousalCont.to(torch.float32)], dim=0
            )
            valenceVotesCont = torch.stack([
                predictionsAValenceCont.to(torch.float32),
                predictionsBValenceCont.to(torch.float32),
                predictionsDValenceCont.to(torch.float32),
                predictionsGValenceCont.to(torch.float32),
                predictionsHValenceCont.to(torch.float32)], dim=0
            )

            arousal_predicted = torch.mode(arousalVotes, dim=0).values
            valence_predicted = torch.mode(valenceVotes, dim=0).values
            arousal_predicted_cont = torch.mean(arousalVotesCont, dim=0)
            valence_predicted_cont = torch.mean(valenceVotesCont, dim=0)

            arousal_predictions.append(arousal_predicted)
            valence_predictions.append(valence_predicted)
            arousal_predictions_continuous.append(arousal_predicted_cont)
            valence_predictions_continuous.append(valence_predicted_cont)

            valence_labels.append((dev_batch.valenceLabelList + 2.0).to(torch.long))
            arousal_labels.append((dev_batch.arousalLabelList + 1.0).to(torch.long))


    arousal_predictions = torch.cat(arousal_predictions, dim=0)
    valence_predictions = torch.cat(valence_predictions, dim=0)
    arousal_predictions_A = torch.cat(arousal_predictions_A, dim=0)
    valence_predictions_A = torch.cat(valence_predictions_A, dim=0)
    arousal_predictions_B = torch.cat(arousal_predictions_B, dim=0)
    valence_predictions_B = torch.cat(valence_predictions_B, dim=0)
    arousal_predictions_D = torch.cat(arousal_predictions_D, dim=0)
    valence_predictions_D = torch.cat(valence_predictions_D, dim=0)
    arousal_predictions_G = torch.cat(arousal_predictions_G, dim=0)
    valence_predictions_G = torch.cat(valence_predictions_G, dim=0)
    arousal_predictions_H = torch.cat(arousal_predictions_H, dim=0)
    valence_predictions_H = torch.cat(valence_predictions_H, dim=0)
    arousal_labels = torch.cat(arousal_labels, dim=0)
    valence_labels = torch.cat(valence_labels, dim=0)

    valence_predictions_continuous = torch.cat(valence_predictions_continuous, dim=0)
    arousal_predictions_continuous = torch.cat(arousal_predictions_continuous, dim=0)
    valence_predictions_continuous_A = torch.cat(valence_predictions_continuous_A, dim=0)
    arousal_predictions_continuous_A = torch.cat(arousal_predictions_continuous_A, dim=0)
    valence_predictions_continuous_B = torch.cat(valence_predictions_continuous_B, dim=0)
    arousal_predictions_continuous_B = torch.cat(arousal_predictions_continuous_B, dim=0)
    valence_predictions_continuous_D = torch.cat(valence_predictions_continuous_D, dim=0)
    arousal_predictions_continuous_D = torch.cat(arousal_predictions_continuous_D, dim=0)
    valence_predictions_continuous_G = torch.cat(valence_predictions_continuous_G, dim=0)
    arousal_predictions_continuous_G = torch.cat(arousal_predictions_continuous_G, dim=0)
    valence_predictions_continuous_H = torch.cat(valence_predictions_continuous_H, dim=0)
    arousal_predictions_continuous_H = torch.cat(arousal_predictions_continuous_H, dim=0)

    n = max(1, len(arousal_predictions) // 10)
    print(f"Valence predictions: {valence_predictions[:n]}")
    print(f"Valence labels     : {valence_labels[:n]}")
    print(f"Arousal predictions: {arousal_predictions[:n]}")
    print(f"Arousal labels     : {arousal_labels[:n]}")

    #MAE
    valence_mae = (valence_predictions.float() - valence_labels.float()).abs().mean()
    arousal_mae = (arousal_predictions.float() - arousal_labels.float()).abs().mean()
    print(f"Dev MAE — Valence: {valence_mae:.4f}, Arousal: {arousal_mae:.4f}")

    #F1: this can be finnicky
    f1_sets = {
        "Composite": (arousal_predictions, valence_predictions),
        "A": (arousal_predictions_A, valence_predictions_A),
        "B": (arousal_predictions_B, valence_predictions_B),
        "D": (arousal_predictions_D, valence_predictions_D),
        "G": (arousal_predictions_G, valence_predictions_G),
        "H": (arousal_predictions_H, valence_predictions_H),
    }

    f1ScoreArousal = None
    f1ScoreValence = None

    for name, (a_preds, v_preds) in f1_sets.items():
        f1_arousal = F1Score(task='multiclass', num_classes=3, average='macro')(
            target=arousal_labels.long(),
            preds=a_preds.long()
        )
        f1_valence = F1Score(task='multiclass', num_classes=5, average='macro')(
            target=valence_labels.long(),
            preds=v_preds.long()
        )

        if name == "Composite":
            f1ScoreArousal = f1_arousal
            f1ScoreValence = f1_valence
            print(f"Dev F1 (arousal): {f1_arousal:.4f}")
            print(f"Dev F1 (valence): {f1_valence:.4f}")
        else:
            print(f"Dev F1 {name} (arousal): {f1_arousal:.4f}")
            print(f"Dev F1 {name} (valence): {f1_valence:.4f}")

    #Accuracy
    AccuracyArousal = Accuracy(task='multiclass', num_classes=3, average='macro')(arousal_predictions.long(), arousal_labels.long())
    AccuracyValence = Accuracy(task='multiclass', num_classes=5, average='macro')(valence_predictions.long(), valence_labels.long())
    print(f"Dev Accuracy (arousal): {AccuracyArousal:.4f}")
    print(f"Dev Accuracy (valence): {AccuracyValence:.4f}")

    #Precision
    PrecisionArousal = Precision(task='multiclass', num_classes=3, average='macro')(arousal_predictions.long(), arousal_labels.long())
    PrecisionValence = Precision(task='multiclass', num_classes=5, average='macro')(valence_predictions.long(), valence_labels.long())
    print(f"Dev Precision (arousal): {PrecisionArousal:.4f}")
    print(f"Dev Precision (valence): {PrecisionValence:.4f}")

    #Recall
    RecallArousal  = Recall(task='multiclass', num_classes=3, average='macro')(arousal_predictions.long(), arousal_labels.long())
    RecallValence  = Recall(task='multiclass', num_classes=5, average='macro')(valence_predictions.long(), valence_labels.long())
    print(f"Dev Recall (arousal): {RecallArousal:.4f}")
    print(f"Dev Recall (valence): {RecallValence:.4f}")

    #Combined Predictions
    Combined_Predictions = (arousal_predictions.long() * 5) + valence_predictions.long()
    Combined_Labels = (arousal_labels.long() * 5) + valence_labels.long()
    CombinedF1  = F1Score(task='multiclass', num_classes=15, average='macro')(Combined_Predictions, Combined_Labels)
    print(f"Combined F1: {CombinedF1:.4f}")

    #Pearson R
    arousal_float_labels = arousal_labels.float().view(-1)
    valence_float_labels = valence_labels.float().view(-1)

    pearson_sets = {
        "Composite": (arousal_predictions_continuous, valence_predictions_continuous),
        "A": (arousal_predictions_continuous_A, valence_predictions_continuous_A),
        "B": (arousal_predictions_continuous_B, valence_predictions_continuous_B),
        "D": (arousal_predictions_continuous_D, valence_predictions_continuous_D),
        "G": (arousal_predictions_continuous_G, valence_predictions_continuous_G),
        "H": (arousal_predictions_continuous_H, valence_predictions_continuous_H),
    }

    pearson_arousal = None
    pearson_valence = None

    for name, (a_preds, v_preds) in pearson_sets.items():
        a_preds_f = a_preds.float().view(-1)
        v_preds_f = v_preds.float().view(-1)

        p_arousal = torch.corrcoef(
            torch.stack([a_preds_f, arousal_float_labels])
        )[0,1]

        p_valence = torch.corrcoef(
            torch.stack([v_preds_f, valence_float_labels])
        )[0,1]

        if name == "Composite":
            pearson_arousal = p_arousal
            pearson_valence = p_valence
            print(f"Pearson R (arousal): {p_arousal:.4f}")
            print(f"Pearson R (valence): {p_valence:.4f}")
        else:
            print(f"Pearson R (arousal) {name}: {p_arousal:.4f}")
            print(f"Pearson R (valence) {name}: {p_valence:.4f}")

    #CONFUSION MATRICIES
    arousal_predictions_numpy = arousal_predictions.cpu().numpy()
    arousal_labels_numpy = arousal_labels.cpu().numpy()
    valence_predictions_numpy = valence_predictions.cpu().numpy()
    valence_labels_numpy = valence_labels.cpu().numpy()

    arousal_confusion = confusion_matrix(arousal_labels_numpy,arousal_predictions_numpy)
    valence_confusion = confusion_matrix(valence_labels_numpy,valence_predictions_numpy)

    #SEABORN CONFUSION MATRIX PLOTS
    arousal_axes = [-1, 0, 1]
    valence_axes = [-2, -1, 0, 1, 2]

    #COMPOSITE MODEL MATRICIES
    plot_confusion(arousal_confusion, "Composite - Arousal Confusion Matrix", arousal_axes)
    plot_confusion(valence_confusion, "Composite - Valence Confusion Matrix", valence_axes)

    #INDIVIDUAL MODEL MATRICIES
    individual_models = {
        "A": (arousal_predictions_A, valence_predictions_A),
        "B": (arousal_predictions_B, valence_predictions_B),
        "D": (arousal_predictions_D, valence_predictions_D),
        "G": (arousal_predictions_G, valence_predictions_G),
        "H": (arousal_predictions_H, valence_predictions_H),
    }

    model_confs = {}
    for name, (a_preds, v_preds) in individual_models.items():
        a_preds_np = a_preds.cpu().numpy()
        v_preds_np = v_preds.cpu().numpy()
        a_conf = confusion_matrix(arousal_labels_numpy, a_preds_np)
        v_conf = confusion_matrix(valence_labels_numpy, v_preds_np)
        model_confs[name] = (a_conf, v_conf)

    for m, (a_conf, v_conf) in model_confs.items():
        plot_confusion(a_conf, f"MODEL {m} - Arousal Confusion Matrix", arousal_axes)
        plot_confusion(v_conf, f"MODEL {m} - Valence Confusion Matrix", valence_axes)

    #EVALUATION - RANKING METRICS
    # User IDs for all entries
    dev_user_ids_list = []
    for dev_batch in dataset.getDevBatchList():
         dev_user_ids_list.append(dev_batch.getUserIndices())

    # Create the tensor matching the size of preds
    user_ids = torch.cat(dev_user_ids_list, dim=0).to(torch.long).cpu()

    # Now user_ids.shape should be [277], matching arousal_predictions.shape [277]
    unique_users = user_ids.unique()

    #Define function to get component Between-User Correlation, Within-User Correlation
    def compute_between_within(preds, labels, user_ids, unique_users):
        #R, MAE between different user IDs
        mean_preds_between = torch.tensor([preds[user_ids == u].mean() for u in unique_users])
        mean_labels_between = torch.tensor([labels[user_ids == u].mean() for u in unique_users])

        if torch.std(mean_preds_between) == 0 or torch.std(mean_labels_between) == 0:
            r_between = torch.tensor(0.0)
        else:
            r_between = torch.corrcoef(torch.stack([mean_preds_between, mean_labels_between]))[0,1]

        mae_between = (mean_preds_between - mean_labels_between).abs().mean()

        #R, MAE within individual user IDs
        r_within = torch.mean(torch.tensor([
            torch.tensor(0.0) if (preds[user_ids == u].numel() < 2 or torch.std(preds[user_ids == u]) == 0 or torch.std(labels[user_ids == u]) == 0)
            else torch.corrcoef(torch.stack([preds[user_ids == u], labels[user_ids == u]]))[0,1]
            for u in unique_users
        ]))

        mae_within = torch.mean(torch.tensor([
            (preds[user_ids == u] - labels[user_ids == u]).abs().mean()
            for u in unique_users
        ]))

        return r_between, r_within, mae_between, mae_within

    #Define function to get final Composite Correlation, used for Ranking
    def composite_metric(r_within, r_between):
        #Clamp between -1,1 to prevent ArcTan error
        r_within = torch.clamp(r_within, -0.999, 0.999)
        r_between = torch.clamp(r_between, -0.999, 0.999)
        return torch.tanh((torch.atanh(r_within) + torch.atanh(r_between))/2)

    #Use Between-User A, Within-User A to get final Composite R, MAE
    r_between_a, r_within_a, mae_between_a, mae_within_a = compute_between_within(
        arousal_predictions.float(), arousal_labels.float(), user_ids, unique_users
    )
    composite_r_arousal = composite_metric(r_within_a, r_between_a)
    composite_mae_arousal = composite_metric(mae_within_a, mae_between_a)

    #Use Between-User V, Within-User V to get final Composite R, MAE
    r_between_v, r_within_v, mae_between_v, mae_within_v = compute_between_within(
        valence_predictions.float(), valence_labels.float(), user_ids, unique_users
    )
    composite_r_valence = composite_metric(r_within_v, r_between_v)
    composite_mae_valence = composite_metric(mae_within_v, mae_between_v)

    #Print final Ranking metrics of R, MAE for A,V
    print(f"Composite Pearson R — Arousal: {composite_r_arousal:.4f}, Valence: {composite_r_valence:.4f}")
    print(f"Composite MAE — Arousal: {composite_mae_arousal:.4f}, Valence: {composite_mae_valence:.4f}")


    #CSV FOR SUBMISSION - Print Individual Subtasks to CSV
    # Dictionary mapping model labels to their respective continuous predictions
    model_csv_preds = {
        "A": (valence_predictions_continuous_A, arousal_predictions_continuous_A),
        "B": (valence_predictions_continuous_B, arousal_predictions_continuous_B),
        "D": (valence_predictions_continuous_D, arousal_predictions_continuous_D),
        "G": (valence_predictions_continuous_G, arousal_predictions_continuous_G),
        "H": (valence_predictions_continuous_H, arousal_predictions_continuous_H),
        "Composite": (valence_predictions_continuous, arousal_predictions_continuous)
    }

    # Loop through each and create the respective CSV
    for model_name, (val_preds, ar_preds) in model_csv_preds.items():
        if model_name == "Composite":
            csv_path = "pred_subtask1.csv"
        else:
            csv_path = f"pred_subtask_1_model{model_name}.csv"
            
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["user_id", "text_id", "pred_valence", "pred_arousal"])
            for entry, val_pred, ar_pred in zip(dataset.entryList, val_preds.tolist(), ar_preds.tolist()):
                writer.writerow([entry.user_id, entry.text_id, round(float(val_pred), 4), round(float(ar_pred), 4)])

    return (valence_mae, arousal_mae, f1ScoreArousal, f1ScoreValence, AccuracyArousal, AccuracyValence, PrecisionArousal, PrecisionValence, RecallArousal, RecallValence, CombinedF1, pearson_arousal, pearson_valence)

def dataset_analysis(dataset: DatasetSubtask1):
    dataset.setTrainBatchList(32)
    #Get all arousal, valence labels
    all_arousal_labels = []
    all_valence_labels = []
    for batch in dataset.getTrainBatchList():
        all_arousal_labels.append(batch.arousalLabelList)
        all_valence_labels.append(batch.valenceLabelList)
    all_arousal_labels = torch.cat(all_arousal_labels).long()
    all_valence_labels = torch.cat(all_valence_labels).long()

    #Get counts of each value for arousal, valence. Print.
    arousal_count = Counter(all_arousal_labels.tolist())
    valence_count = Counter(all_valence_labels.tolist())
    print("Dataset Arousal Counts - By Value")
    for value, count in sorted(arousal_count.items()):
        print(f"Arousal {value}: {count} instances")
    print("Dataset Valence Counts - By Value")
    for value, count in sorted(valence_count.items()):
        print(f"Valence {value}: {count} instances")

    #Seaborn plot to show distribution of arousal/valence
    arousal_axes = [-1, 0, 1]
    valence_axes = [-2, -1, 0, 1, 2]

    heatmap = torch.zeros((3,5), dtype=int)
    arousal_map = {-1:0,0:1,1:2}
    valence_map = {-2:0,-1:1,0:2,1:3,2:4}

    for a, v in zip(all_arousal_labels.tolist(), all_valence_labels.tolist()):
        heatmap[arousal_map[a], valence_map[v]] += 1

    plt.figure(figsize=(6, 5))
    sns.heatmap(heatmap.numpy(), annot=True, fmt='d', cmap="Oranges", xticklabels=valence_axes, yticklabels=arousal_axes)
    plt.xlabel("Valence")
    plt.ylabel("Arousal")
    plt.title('Dataset Distribution of Arousal Vs Valence Labels')
    # plt.show()
