from transformers import RobertaModel, RobertaTokenizer 
import torch
import logging 
logging.getLogger("transformers").setLevel(logging.ERROR) # Roberta gives warning when not using pooler weights. We are not pooling, so currently disable warning.  


"""
Should only be created once per run of main 
private data members: 
    __tokenizer
    __model
public data members: 
    tokens 
    cls_embedding
    text 
"""
class Roberta:
    output_dimension_size = 768 # static data member  
    def __init__(self, device="cpu"):
        self.__tokenizer = None 
        self.__model = None
        self.device = device 
        self.__init_model()
    def __init_model(self):
        model_name = "roberta-base"  
        self.__tokenizer = RobertaTokenizer.from_pretrained(model_name)
        self.__model = RobertaModel.from_pretrained(model_name).to(self.device) 
    def getTokenizer(self):
        return self.__tokenizer
    def getModel(self):
        return self.__model
    def getParameters(self):
        return self.__model.parameters()

    def getClsEmbedding(self, text):
        tokens=self.__tokenizer(text, return_tensors="pt", padding=True, truncation=True) # gotta check what the pt means; found in docs 
        tokens = {k: v.to(self.device) for k, v in tokens.items()} 
        outputs = self.__model(**tokens)
        cls_embedding = outputs.last_hidden_state[:, 0, :] # last hidden state 
        return cls_embedding

        
