import torch
import torch.nn as nn

class AffectScoreDecoder(nn.Module):
    def __init__(self, 
        text_dim=768, # length of input CLS embedding feature 
        score_dim = 2, # length of input scores feature 
        score_proj_dim = 64, # projection of scores to new vector of size ...
        is_words_dim = 1, # length of is_words feature
        is_words_proj_dim = 32, # projection of is_words to new vector of size ...
        nhead=8, # number of transformer heads (multihead attention) 
        num_layers=4 # number of transformer blocks 
    ):
        super().__init__()

        # the features are concatenated 
        self.transformer_dim = text_dim + score_proj_dim + is_words_proj_dim 

        # Projection of historical scores to higher dimensionality to compete with the CLS embeddings 
        self.score_projection = nn.Sequential(
            nn.Linear(score_dim, score_proj_dim),
            nn.LayerNorm(score_proj_dim),
            nn.GELU()
        )
        
        # Projection of is_words to higher dimensionality to compete with the CLS embeddings 
        self.is_words_projection = nn.Sequential(
            nn.Linear(is_words_dim, is_words_proj_dim),
            nn.LayerNorm(is_words_proj_dim),
            nn.GELU()
        )
        
        # Positional encoding to give the Transformer a sense of sequence order; assume up to 200 sequence length 
        self.pos_encoding = nn.Parameter(torch.randn(1, 200, self.transformer_dim) * 0.02)
        
        # gate: used to flavor the text embeddings with the score  
        self.gate_layer = nn.Sequential(
            nn.Linear(score_dim, text_dim),
            nn.LayerNorm(text_dim),
            nn.Sigmoid()
        )

        decoder_layer = nn.TransformerEncoderLayer(
            d_model=self.transformer_dim, 
            nhead=nhead, 
            dim_feedforward=self.transformer_dim * 4, # the dimensionality of the ffn in the decoder 
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(decoder_layer, num_layers=num_layers)
        
        # Now mapping to 2 scores
        self.regressor = nn.Sequential(
            # Step 1: Feature Compression
            nn.Linear(self.transformer_dim, self.transformer_dim // 2),
            nn.GELU(), # Smooth non-linearity to keep the "signs" of the data
            nn.Dropout(0.2), # avoid overfitting

            # Step 2: Final Mapping
            nn.Linear(self.transformer_dim // 2, 2)
        )
    def forward(self, text_embeddings, prev_scores, is_words, padding_mask = None):
        batch_size, seq_len, _ = text_embeddings.size()
       
        padding_mask = padding_mask.to(torch.bool)

        # Project and Expand score Encoding
        x_score = self.score_projection(prev_scores)

        # project and expand is_words feature 
        x_is_words = self.is_words_projection(is_words)

        # Expand pos_encoding 
        x_pos = self.pos_encoding[:, :seq_len, :].expand(batch_size, -1, -1)
        
        # gated text (this 'contextualizes' the text embedding with the score)
        x_text = text_embeddings * self.gate_layer(prev_scores) 

        # Concat the features together 
        catted_input = torch.cat([x_score, x_is_words, x_text], dim=-1)
        
        x = catted_input + x_pos # ADD the positional encoding 
        
        # Masking 
        mask = nn.Transformer.generate_square_subsequent_mask(seq_len).to(text_embeddings.device)
        mask = mask.to(torch.bool)
        
        # Transformer
        x = self.transformer(x, mask=mask, src_key_padding_mask=padding_mask, is_causal=True)
        
        # We want to predict the change AFTER the most recent post
        last_indices = (~padding_mask).sum(dim=1) - 1 # assume zero padding and zero index  
        last_step = x[torch.arange(x.size(0)), last_indices] 
        outputs = self.regressor(last_step) # Shape: (Batch, 2)

        return {
            "valence": outputs[:, 0],
            "arousal": outputs[:, 1]
        }

class DispositionalAffectDecoder(nn.Module):
    def __init__(self, 
        text_dim=768, 
        score_dim=2, 
        score_proj_dim=64, 
        is_words_dim=1, 
        is_words_proj_dim=32, 
        nhead=8, 
        num_layers=4
    ):
        super().__init__()

        # Concatenated feature dimension
        self.transformer_dim = text_dim + score_proj_dim + is_words_proj_dim

        # Feature Projections
        self.score_projection = nn.Sequential(
            nn.Linear(score_dim, score_proj_dim),
            nn.LayerNorm(score_proj_dim),
            nn.GELU()
        )

        self.is_words_projection = nn.Sequential(
            nn.Linear(is_words_dim, is_words_proj_dim),
            nn.LayerNorm(is_words_proj_dim),
            nn.GELU()
        )

        # Increased sequence length safety for full group context
        self.pos_encoding = nn.Parameter(torch.randn(1, 512, self.transformer_dim) * 0.02)

        # Gating mechanism
        # self.gate_layer = nn.Sequential(
        #     nn.Linear(score_dim, text_dim),
        #     nn.LayerNorm(text_dim),
        #     nn.Sigmoid()
        # )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.transformer_dim,
            nhead=nhead,
            dim_feedforward=self.transformer_dim * 4,
            batch_first=True,
            dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Final Regressor for Dispositional Change
        self.regressor = nn.Sequential(
            nn.Linear(self.transformer_dim, self.transformer_dim // 2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(self.transformer_dim // 2, 2)
        )

    def forward(self, text_embeddings, prev_scores, is_words, padding_mask=None):
        batch_size, seq_len, _ = text_embeddings.size()

        #Feature Preparation
        x_score = self.score_projection(prev_scores)
        x_is_words = self.is_words_projection(is_words)
        
        # Contextualize text with scores with gating
        x_text = text_embeddings #  * self.gate_layer(prev_scores)

        # Integration and Positional Encoding
        x = torch.cat([x_score, x_is_words, x_text], dim=-1)
        x = x + self.pos_encoding[:, :seq_len, :]

        # Transformer Processing
        # For Subtask 2b (Summary), we use the padding_mask but omit 
        # the causal mask to allow full context across the group.
        # Ensure padding_mask is boolean
        if padding_mask is not None:
            padding_mask = padding_mask.to(torch.bool)
            
        x = self.transformer(x, src_key_padding_mask=padding_mask)

        # Extracting the "Dispositional Summary"
        # We find the last non-padded index to get the integrated user state
        if padding_mask is not None:
            last_indices = (~padding_mask).sum(dim=1) - 1
            # check for empty sequences
            last_indices = last_indices.clamp(min=0)
            summary_vector = x[torch.arange(batch_size), last_indices]
        else:
            summary_vector = x[:, -1, :]

        # Lastiu step!
        outputs = self.regressor(summary_vector)

        return {
            "valence": outputs[:, 0],
            "arousal": outputs[:, 1]
        }
