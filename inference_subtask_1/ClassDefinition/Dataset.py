import sys, os
from datetime import datetime
from collections import Counter, defaultdict 
from abc import ABC, abstractmethod
import numpy as np
import re 
import csv 
import torch 
import random 
from sklearn.model_selection import train_test_split
SEMROOT = os.environ['SEMROOT']
sys.path.append(SEMROOT)
from ClassDefinition.Roberta import Roberta
from ClassDefinition.Utils import Logger, ArgumentParser, convertStringToFloat
g_Logger = Logger(__name__)
print = g_Logger.print


# abstract class  
class Dataset(ABC):
    # private methods 
    def __init__(
        self, 
        dataPath, 
        eval_mode, devSetPath, trainSetPath 
    ):
        self.dataPath = dataPath
        self.devSetPath=devSetPath
        self.trainSetPath=trainSetPath
        

        self.trainBatchList = None
        self.devBatchList = None


    #def __set_user_indices__(self): # finnicky between different data sets 
    #    user_id_list = [e.user_id for e in self.entryList]
    #    user_id_distinct_ordered_list = sorted(list(set(user_id_list)))
    #    self.number_of_users = len(user_id_distinct_ordered_list)
    #    id_to_index = {uid:i for i,uid in enumerate(user_id_distinct_ordered_list)}
    #    for entry in self.entryList:
    #        entry.user_id_index = id_to_index[entry.user_id]

    def __set_user_indices__(self):
        seen_user_ids = sorted(list(set(
            e.user_id for e in self.entryList if e.is_seen_user
        )))

        id_to_index = {uid: i for i, uid in enumerate(seen_user_ids)}

        self.number_of_users = len(seen_user_ids)

        for entry in self.entryList:
            if entry.is_seen_user and entry.user_id in id_to_index:
                entry.user_id_index = id_to_index[entry.user_id]
            else:
                entry.user_id_index = 0
    
    def __writeOutSet__(self, entrySet, path):
        rows = []
        for entry in entrySet:
            rows.append({
                "user_id":entry.user_id, 
                "text_id":entry.text_id,
                "text":entry.text, 
                "timestamp":entry.timestamp, 
                "is_words":self.__convert_float_to_bool__(entry.is_words),
                "valence":entry.valence,
                "arousal":entry.arousal,
                "disposition_change_valence": entry.disposition_change_valence,
                "disposition_change_arousal": entry.disposition_change_arousal
            })
        fieldnames = ["user_id", "text_id", "text", "timestamp", "is_words", "valence", "arousal", "disposition_change_valence", "disposition_change_arousal"]

        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, quoting=csv.QUOTE_MINIMAL)
            writer.writeheader()
            writer.writerows(rows)
            f.close()
    
    def __convert_float_to_bool__(self, is_words):
        if(is_words == 1.0):
            return "True"
        elif(is_words == 0.0):
            return "False"
        raise Exception(f"{is_words} not in [0.0,1.0]")
    
    # abstract methods 
    @abstractmethod
    def setTrainBatchList(self,batchSize):
        pass
    @abstractmethod
    def setDevBatchList(self,batchSize):
        pass 


    # public methods         
    def shuffle(self):
        random.shuffle(self.trainSet)
    def getDevBatchList(self):
        return self.devBatchList
    def getTrainBatchList(self):
        return self.trainBatchList
    def printSetDistribution(self):
        valence_class_counts = Counter(item.valence_class for item in self.entryList)
        arousal_class_counts = Counter(item.arousal_class for item in self.entryList)
        print(f"EntryList has {len(self.entryList)} entries, {self.number_of_users} distinct users with following label distribution:\n\tvalence:{valence_class_counts}\n\tarousal:{arousal_class_counts}")
    def writeOutDevSet(self):
        self.__writeOutSet__(self.devSet, self.devSetPath)
        print(f"Completed write out of dev set to {self.devSetPath}")
    def writeOutTrainSet(self):
        self.__writeOutSet__(self.trainSet, self.trainSetPath)
        print(f"Completed write out of train set to {self.trainSetPath}")

class DatasetSubtask1(Dataset):
    def __init__(
        self,
        dataPath,
        robertaA, robertaB, robertaD, robertaG, robertaH,
        eval_mode, devSetPath, trainSetPath
    ):
        super().__init__(dataPath,eval_mode,devSetPath,trainSetPath)
        if(eval_mode == False):
            self.entryList = self.__get_entry_list__(self.dataPath)
            self.trainSet, self.devSet = train_test_split(self.entryList, test_size=0.1, random_state=42)
        else:
            self.devSet = self.__get_entry_list__(self.devSetPath) 
            self.trainSet = self.__get_entry_list__(self.trainSetPath) 
            self.entryList = self.devSet + self.trainSet
        
        self.__set_user_indices__()
        
        self.robertaA = robertaA
        self.robertaB = robertaB
        self.robertaD = robertaD
        self.robertaG = robertaG
        self.robertaH = robertaH
    def __get_entry_list__(self, dataPath):
        entryList = []
        with open(dataPath, newline='', encoding='utf-8') as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                entryList.append(Entry(row))
        # entryList = entryList[:20]
        return entryList
    def setTrainBatchList(self,batchSize):
        self.trainBatchList = []
        for i in range(0, len(self.trainSet), batchSize):
            self.trainBatchList.append(BatchSubtask1(self.trainSet[i:i+batchSize], self.robertaA, self.robertaB, self.robertaD, self.robertaG, self.robertaH))
    def setDevBatchList(self,batchSize):
        self.devBatchList = [] 
        for i in range(0, len(self.devSet), batchSize):
            self.devBatchList.append(BatchSubtask1(self.devSet[i:i+batchSize], self.robertaA, self.robertaB, self.robertaD, self.robertaG, self.robertaH))

class Batch(ABC):
    def __init__(self, entryList):
        self.entryList = entryList
        self.__init_arousal_label_list__()
        self.__init_valence_label_list__()
    
    def __init_arousal_label_list__(self):
        self.arousalLabelList = []
        for entry in self.entryList:
            self.arousalLabelList.append(entry.arousal_class)
        self.arousalLabelList = torch.tensor(self.arousalLabelList, dtype=torch.float32)
    
    def __init_valence_label_list__(self):
        self.valenceLabelList = []
        for entry in self.entryList:
            self.valenceLabelList.append(entry.valence_class)
        self.valenceLabelList = torch.tensor(self.valenceLabelList, dtype=torch.float32)
    def getIsWords(self):
        return torch.tensor([e.is_words for e in self.entryList], dtype = torch.float32).unsqueeze(1)
    def getUserIndices(self):
        return torch.tensor([e.user_id_index for e in self.entryList], dtype=torch.long)
    

class BatchSubtask1(Batch):
    def __init__(self, entryList, robertaA, robertaB, robertaD, robertaG, robertaH):
        super().__init__(entryList)
        self.robertaA = robertaA
        self.robertaB = robertaB
        self.robertaD = robertaD
        self.robertaG = robertaG
        self.robertaH = robertaH
    def getClsEmbeddingsA(self):  
        return self.robertaA.getClsEmbedding([e.text for e in self.entryList]) # b, 768 
    def getClsEmbeddingsB(self):  
        return self.robertaB.getClsEmbedding([e.text for e in self.entryList]) # b, 768 
    def getClsEmbeddingsD(self):  
        return self.robertaD.getClsEmbedding([e.text for e in self.entryList]) # b, 768 
    def getClsEmbeddingsG(self):  
        return self.robertaG.getClsEmbedding([e.text for e in self.entryList]) # b, 768 
    def getClsEmbeddingsH(self):
        return self.robertaH.getClsEmbedding([e.text for e in self.entryList]) # b, 768

class BatchSubtask2a:
    def __init__(self, sample_list, roberta, max_seq_len):
        self.sample_list = sample_list # List of (context_entries, target_entry)
        self.roberta = roberta
        self.max_seq_len = max_seq_len

    def getInputs(self, device):
        batch_text, batch_scores, batch_is_words = [], [], []
        padding_masks = []

        for context in self.sample_list:
            seq_len = len(context)

            # Get RoBERTa CLS for the context
            text_emb = self.roberta.getClsEmbedding([e.text for e in context]) # (seq_len, 768)

            # Get historical scores and is_words
            scores = torch.tensor([[e.valence, e.arousal] for e in context], dtype=torch.float32)
            is_words = torch.tensor([[e.is_words] for e in context], dtype=torch.float32)

            # Padding to max_seq_len
            pad_size = self.max_seq_len - seq_len

            # Pad features with zeros
            text_emb = torch.cat([text_emb, torch.zeros(pad_size, 768).to(text_emb.device)])
            scores = torch.cat([scores, torch.zeros(pad_size, 2)])
            is_words = torch.cat([is_words, torch.zeros(pad_size, 1)])

            #Create Attention Mask (True where there is padding)
            mask = torch.cat([torch.zeros(seq_len, dtype=torch.bool),
                              torch.ones(pad_size, dtype=torch.bool)])

            batch_text.append(text_emb)
            batch_scores.append(scores)
            batch_is_words.append(is_words)
            padding_masks.append(mask)

        return (
            torch.stack(batch_text).to(device),
            torch.stack(batch_scores).to(device),
            torch.stack(batch_is_words).to(device),
            torch.stack(padding_masks).to(device) 
        )

    def getLabels(self, device):
        # The fields from the CSV: state_change_valence/arousal
        v_labels = torch.tensor([s[len(s) - 1].state_change_valence for s in self.sample_list])
        a_labels = torch.tensor([s[len(s) - 1].state_change_arousal for s in self.sample_list])
        
        # v_labels = torch.zeroes(len(self.sample_list))
        # a_labels = torch.zeroes(len(self.sample_list))
        return torch.stack([v_labels, a_labels], dim=1).to(device)

class BatchSubtask2b:
    def __init__(self, sample_list, roberta, max_seq_len):
        self.sample_list = sample_list # List of (context_entries, target_entry)
        self.roberta = roberta
        self.max_seq_len = max_seq_len

    def getInputs(self, device):
        batch_text, batch_scores, batch_is_words = [], [], []
        padding_masks = []

        for context in self.sample_list:
            seq_len = len(context)

            #Get RoBERTa CLS for the context
            text_emb = self.roberta.getClsEmbedding([e.text for e in context]) # (seq_len, 768)

            # Get historical scores and is_words
            scores = torch.tensor([[e.valence, e.arousal] for e in context], dtype=torch.float32)
            is_words = torch.tensor([[e.is_words] for e in context], dtype=torch.float32)

            # Padding to max_seq_len
            pad_size = self.max_seq_len - seq_len

            # Pad features with zeros
            text_emb = torch.cat([text_emb, torch.zeros(pad_size, 768).to(text_emb.device)])
            scores = torch.cat([scores, torch.zeros(pad_size, 2)])
            is_words = torch.cat([is_words, torch.zeros(pad_size, 1)])

            # Create Attention Mask (True where there is padding)
            mask = torch.cat([torch.zeros(seq_len, dtype=torch.bool),
                              torch.ones(pad_size, dtype=torch.bool)])

            batch_text.append(text_emb)
            batch_scores.append(scores)
            batch_is_words.append(is_words)
            padding_masks.append(mask)

        return (
            torch.stack(batch_text).to(device),
            torch.stack(batch_scores).to(device),
            torch.stack(batch_is_words).to(device),
            torch.stack(padding_masks).to(device) # (B, Max_Seq_Len)
        )
    def getLabels(self, device):
        v_labels, a_labels = [], []
        for context in self.sample_list:
            last_entry = context[-1]
            v = last_entry.disposition_change_valence # getattr(last_entry, 'disposition_change_valence', 
                # getattr(last_entry, 'state_change_valence', 0.0))
            a = last_entry.disposition_change_arousal # getattr(last_entry, 'disposition_change_arousal', 
                # getattr(last_entry, 'state_change_arousal', 0.0))
            v_labels.append(v)
            a_labels.append(a)
        return torch.stack([torch.tensor(v_labels), torch.tensor(a_labels)], dim=1).to(device)

class Entry: # is inherited for subtask 2, but is used as standalone for subtask 1 
    def __init__(self, row):
        self.user_id = int(row.get('user_id')) # not as forward compatable 
        
        seen_val = row.get('is_seen_user')
        if seen_val is None:
            self.is_seen_user = True
        else:
            # Handle string variations like 'true', 'True', 'TRUE'
            self.is_seen_user = str(seen_val).strip().upper() == 'TRUE'

        self.text_id = int(row.get('text_id'))
        self.text = row.get('text')
        self.timestamp = row.get('timestamp')
        self.timestamp_timed = datetime.fromisoformat(row.get('timestamp').replace('Z', '+00:00'))
        self.is_words = convertStringToFloat(row.get('is_words'))
        self.valence = row.get('valence') # -2,...,2
        self.arousal = row.get('arousal') # 0,...,2
        self.valence = float(self.valence) if self.valence is not None else 0
        self.arousal = float(self.arousal) if self.arousal is not None else 0
        self.user_id_index = None # gets assigned in the Dataset class 
        
        self.__set_valence_class__()
        self.__set_arousal_class__()
        # end forward compatable issue block 

        self.user_id = int(row.get('user_id'))
        self.group = row.get('group') # Default to group 1 if missing
        
        # Backwards compatible is_seen_user check
        seen_val = row.get('is_seen_user')
        self.is_seen_user = True if seen_val is None else str(seen_val).strip().upper() == 'TRUE'

        self.text_id = int(row.get('text_id'))
        self.text = row.get('text')
        self.timestamp = row.get('timestamp')
        ts_str = row.get('timestamp')
        # self.timestamp_timed = datetime.fromisoformat(row.get('timestamp').replace('Z', '+00:00'))
        # try:
        #    if 'T' in ts_str or ts_str.endswith('Z'):
        #        # Keep ISO support 
        #        self.timestamp_timed = datetime.fromisoformat(ts_str.replace('Z', '+00:00'))
        #    else:
        #        # inconsistent format between training data, of course. '6/9/2021 12:41' format
        #        # Adjust the format string if CSV is Day/Month instead of Month/Day
        #        self.timestamp_timed = datetime.strptime(ts_str, '%m/%d/%Y %H:%M')
        #except Exception as e:
        #    # if there is a weird string
        #    print(f"Error parsing timestamp '{ts_str}': {e}")
        #    self.timestamp_timed = datetime.now()

        self.is_words = convertStringToFloat(row.get('is_words'))
        
        # Raw scores
        v = row.get('valence')
        a = row.get('arousal')
        self.valence = float(v) if v is not None else 0.0
        self.arousal = float(a) if a is not None else 0.0
        self.user_id_index = None
        
        self.__set_valence_class__()
        self.__set_arousal_class__()


    def __set_valence_class__(self):
        valence_class = self.valence # -2,...,2
        valence_class = max(-2.0, min(2.0, valence_class))
        self.valence_class = valence_class# -2,...,2
    def __set_arousal_class__(self):
        arousal_class = self.arousal # 0,...,2
        arousal_class = max(0.0, min(2.0, arousal_class))
        self.arousal_class = arousal_class# 0,...,2
    def __repr__(self):
        return (
            f"Entry(user_id={self.user_id}, text_id={self.text_id}, text={self.text}, timestamp={self.timestamp}, is_words={self.is_words}, valence={self.valence}, arousal={self.arousal}, valence_class={self.valence_class}, arousal_class={self.arousal_class}, state_change_valence={self.state_change_valence}, state_change_arousal={self.state_change_arousal})")

class Entry2a(Entry):
    def __init__(self, row):
        super().__init__(row)
        self.state_change_valence = row.get('state_change_valence')
        self.state_change_arousal = row.get('state_change_arousal')
        self.state_change_valence=float(self.state_change_valence) if self.state_change_valence != "" else float(0)
        self.state_change_arousal=float(self.state_change_arousal) if self.state_change_arousal != "" else float(0)

class Entry2b(Entry):
    def __init__(self, row):
        super().__init__(row)
        self.disposition_change_valence = float(row.get('disposition_change_valence'))
        self.disposition_change_arousal = float(row.get('disposition_change_arousal'))
