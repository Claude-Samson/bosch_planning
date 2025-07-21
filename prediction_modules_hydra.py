import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from common_utils import *


class PositionalEncoding(nn.Module):
    def __init__(self, d_model=256, dropout=0.1, max_len=100):
        super(PositionalEncoding, self).__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        pe = pe.permute(1, 0, 2)
        self.register_buffer('pe', pe)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        x = x + self.pe
        
        return self.dropout(x)


class AgentEncoder(nn.Module):
    def __init__(self, agent_dim):
        super(AgentEncoder, self).__init__()
        self.motion = nn.LSTM(agent_dim, 256, 2, batch_first=True)

    def forward(self, inputs):
        traj, _ = self.motion(inputs)
        output = traj[:, -1]

        return output
    

class VectorMapEncoder(nn.Module):
    def __init__(self, map_dim, map_len):
        super(VectorMapEncoder, self).__init__()
        self.point_net = nn.Sequential(nn.Linear(map_dim, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 256))
        self.position_encode = PositionalEncoding(max_len=map_len)

    def segment_map(self, map, map_encoding):
        B, N_e, N_p, D = map_encoding.shape 
        map_encoding = F.max_pool2d(map_encoding.permute(0, 3, 1, 2), kernel_size=(1, 10))
        map_encoding = map_encoding.permute(0, 2, 3, 1).reshape(B, -1, D)

        map_mask = torch.eq(map, 0)[:, :, :, 0].reshape(B, N_e, N_p//10, N_p//(N_p//10))
        map_mask = torch.max(map_mask, dim=-1)[0].reshape(B, -1)

        return map_encoding, map_mask

    def forward(self, input):
        output = self.position_encode(self.point_net(input))
        encoding, mask = self.segment_map(input, output)

        return encoding, mask


class CrossAttention(nn.Module):
    def __init__(self, heads=8, dim=256, dropout=0.1):
        super(CrossAttention, self).__init__()
        self.cross_attention = nn.MultiheadAttention(dim, heads, dropout, batch_first=True)
        self.norm_1 = nn.LayerNorm(dim)
        self.norm_2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim*4), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim*4, dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):
        attention_output, _ = self.cross_attention(query, key, value, attn_mask=mask)
        attention_output = self.norm_1(attention_output)
        linear_output = self.ffn(attention_output)
        output = attention_output + self.dropout(linear_output)
        output = self.norm_2(output)

        return output
    
    
class DecoderLayer(nn.Module):
    def __init__(self, heads=8, dim=256, dropout=0.1):
        super(DecoderLayer, self).__init__()
        self.self_attention = nn.MultiheadAttention(dim, heads, dropout, batch_first=True)
        self.cross_attention = nn.MultiheadAttention(dim, heads, dropout, batch_first=True)
        self.norm_1 = nn.LayerNorm(dim)
        self.norm_2 = nn.LayerNorm(dim)
        self.norm_3 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim)
        )
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, query, key, value, traj_mask=None, mask=None):
        # Self-attention
        self_attn_output, _ = self.self_attention(query, query, query, attn_mask=traj_mask)
        self_attn_output = query + self.dropout1(self_attn_output)
        self_attn_output = self.norm_1(self_attn_output)

        # Cross-attention
        cross_attn_output, _ = self.cross_attention(self_attn_output, key, value, attn_mask=mask)
        cross_attn_output = self_attn_output + self.dropout2(cross_attn_output)
        cross_attn_output = self.norm_2(cross_attn_output)

        # Feed-forward network
        ffn_output = self.ffn(cross_attn_output)
        output = cross_attn_output + self.dropout3(ffn_output)
        output = self.norm_3(output)

        return output



class AgentDecoder(nn.Module):
    def __init__(self, max_time, max_branch, dim):
        super(AgentDecoder, self).__init__()
        self._max_time = max_time
        self._max_branch = max_branch
        self.traj_decoder = nn.Sequential(nn.Linear(dim, 128), nn.ELU(), nn.Linear(128, 3*10))

    def forward(self, encoding, current_state):
        encoding = torch.reshape(encoding, (encoding.shape[0], self._max_branch, self._max_time, 512))
        agent_traj = self.traj_decoder(encoding).reshape(encoding.shape[0], self._max_branch, self._max_time*10, 3)
        agent_traj += current_state[:, None, None, :3]

        return agent_traj
    
class MLPLayer(nn.Module):
    def __init__(self, channel_in, hidden, channel_out) -> None:
        super().__init__()

        self.mlp = nn.Sequential(
            nn.Linear(channel_in, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channel_out),
        )

    def forward(self, x):
        return self.mlp(x)

# class ScoreDecoder(nn.Module):
#     def __init__(self, dim):
#         super(ScoreDecoder, self).__init__()
#         self.non_collision_head = nn.Sequential(nn.Linear(dim, dim), nn.ELU(), nn.Linear(dim, 1))
#         self.drivable_head = nn.Sequential(nn.Linear(dim, dim), nn.ELU(), nn.Linear(dim, 1))
#         self.direction_head = nn.Sequential(nn.Linear(dim, dim), nn.ELU(), nn.Linear(dim, 1))
#         self.TTC_head = nn.Sequential(nn.Linear(dim, dim), nn.ELU(), nn.Linear(dim, 1))
#         self.speed_head = nn.Sequential(nn.Linear(dim, dim), nn.ELU(), nn.Linear(dim, 1))
#         self.route_head = nn.Sequential(nn.Linear(dim, dim), nn.ELU(), nn.Linear(dim, 1))
#         self.progress_head = nn.Sequential(nn.Linear(dim, dim), nn.ELU(), nn.Linear(dim, 1))
#         self.comfortable_head = nn.Sequential(nn.Linear(dim, dim), nn.ELU(), nn.Linear(dim, 1))

#     def forward(self, query):
#         non_collision_score = self.non_collision_head(query)
#         drivable_score = self.drivable_head(query)
#         direction_score = self.direction_head(query)
#         TTC_score = self.TTC_head(query)
#         speed_score = self.speed_head(query)
#         progress_score = self.progress_head(query)
#         comfortable_score = self.comfortable_head(query)
#         scores = torch.cat([
#             non_collision_score,
#             drivable_score,
#             direction_score,
#             TTC_score,
#             speed_score,
#             progress_score,
#             comfortable_score
#         ], dim=-1)
#         return scores

class ScoreDecoder(nn.Module):
    """
    Heads & 末层尺寸
    ----------------
    non_collision : 3 logits      (三分类)
    drivable      : 2 logits      (二分类)
    direction     : 3 logits      (三分类)
    TTC           : 1 logit / 回归
    speed         : 1
    progress      : 1
    comfortable   : 1
    -------------------------------------------------
    拼接后最终维度: 3 + 2 + 3 + 1 + 1 + 1 + 1 = 12
    """
    def __init__(self, dim: int):
        super().__init__()
        act = nn.ELU()           # 统一激活

        # ---------- 分类头 ----------
        self.non_collision_head = nn.Sequential(
            nn.Linear(dim, dim), act, nn.Linear(dim, 3)
        )
        self.drivable_head = nn.Sequential(
            nn.Linear(dim, dim), act, nn.Linear(dim, 2)
        )
        self.direction_head = nn.Sequential(
            nn.Linear(dim, dim), act, nn.Linear(dim, 3)
        )

        # ---------- 其它回归 / 二元头 ----------
        self.TTC_head = nn.Sequential(
            nn.Linear(dim, dim), act, nn.Linear(dim, 1)
        )
        self.speed_head = nn.Sequential(
            nn.Linear(dim, dim), act, nn.Linear(dim, 1)
        )
        self.progress_head = nn.Sequential(
            nn.Linear(dim, dim), act, nn.Linear(dim, 1)
        )
        self.comfortable_head = nn.Sequential(
            nn.Linear(dim, dim), act, nn.Linear(dim, 1)
        )

    def forward(self, query: torch.Tensor) -> torch.Tensor:
        """
        Args
        ----
        query : [..., dim]

        Returns
        -------
        scores : [..., 12]  (按 head 顺序拼接的 logits 向量)
        """
        non_collision_logits = self.non_collision_head(query)  # [..., 3]
        drivable_logits      = self.drivable_head(query)       # [..., 2]
        direction_logits     = self.direction_head(query)      # [..., 3]
        TTC_logit            = self.TTC_head(query)            # [..., 1]
        speed_logit          = self.speed_head(query)          # [..., 1]
        progress_logit       = self.progress_head(query)       # [..., 1]
        comfortable_logit    = self.comfortable_head(query)    # [..., 1]

        scores = torch.cat(
            [
                non_collision_logits,
                drivable_logits,
                direction_logits,
                TTC_logit,
                speed_logit,
                progress_logit,
                comfortable_logit,
            ],
            dim=-1,
        )
        return scores
