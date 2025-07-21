import torch
from prediction_modules_hydra import *


class Encoder(nn.Module):
    def __init__(self, dim=256, layers=3, heads=8, dropout=0.1):
        super(Encoder, self).__init__()
        self._lane_len = 50
        self._lane_feature = 7
        self._crosswalk_len = 30
        self._crosswalk_feature = 3
        self.agent_encoder = AgentEncoder(agent_dim=11)
        self.ego_encoder = AgentEncoder(agent_dim=7)
        self.lane_encoder = VectorMapEncoder(self._lane_feature, self._lane_len)
        self.crosswalk_encoder = VectorMapEncoder(self._crosswalk_feature, self._crosswalk_len)
        attention_layer = nn.TransformerEncoderLayer(d_model=dim, nhead=heads, dim_feedforward=dim*4,
                                                     activation=F.gelu, dropout=dropout, batch_first=True)
        self.fusion_encoder = nn.TransformerEncoder(attention_layer, layers, enable_nested_tensor=False)

    def forward(self, inputs):
        # agents
        ego = inputs['ego_agent_past']
        neighbors = inputs['neighbor_agents_past']
        actors = torch.cat([ego[:, None, :, :5], neighbors[..., :5]], dim=1)

        # agent encoding
        encoded_ego = self.ego_encoder(ego)
        encoded_neighbors = [self.agent_encoder(neighbors[:, i]) for i in range(neighbors.shape[1])]
        encoded_actors = torch.stack([encoded_ego] + encoded_neighbors, dim=1)
        actors_mask = torch.eq(actors[:, :, -1].sum(-1), 0)

        # vector maps
        map_lanes = inputs['map_lanes']
        map_crosswalks = inputs['map_crosswalks']

        # map encoding
        encoded_map_lanes, lanes_mask = self.lane_encoder(map_lanes)
        encoded_map_crosswalks, crosswalks_mask = self.crosswalk_encoder(map_crosswalks)

        # attention fusion encoding
        input = torch.cat([encoded_actors, encoded_map_lanes, encoded_map_crosswalks], dim=1)
        mask = torch.cat([actors_mask, lanes_mask, crosswalks_mask], dim=1)
        encoding = self.fusion_encoder(input, src_key_padding_mask=mask)

        # outputs
        encoder_outputs = {'encoding': encoding, 'mask': mask}

        return encoder_outputs


class Decoder(nn.Module):
    def __init__(self, neighbors=10, max_time=8, max_branch=30, n_heads=8, dim=256, variable_cost=False):
        super(Decoder, self).__init__()
        self._neighbors = neighbors
        self._nheads = n_heads
        self._time = max_time
        self._branch = max_branch

        self.decoder = DecoderLayer(n_heads, dim)
        self.ego_traj_encoder = AgentEncoder(agent_dim=6)

        self.ego_traj_decoder = nn.Sequential(nn.Linear(256, 256), nn.ELU(), nn.Linear(256, max_time*10*3))
        self.pi_head = MLPLayer(dim, dim, 1)
        self.scorer = ScoreDecoder(dim)



    def forward(self, encoder_outputs, ego_traj_inputs, agents_states, timesteps):
        # get inputs
        current_states = agents_states[:, :self._neighbors, -1]
        encoding, encoding_mask = encoder_outputs['encoding'], encoder_outputs['mask']
        B, M, T, S = ego_traj_inputs.shape
        ego_traj_ori_encoding = self.ego_traj_encoder(ego_traj_inputs.reshape(-1, T, S))
        ego_traj_ori_encoding = ego_traj_ori_encoding.reshape(B, M, -1)

        # get mask
        ego_traj_mask = (ego_traj_inputs.sum(-1) != 0).any(-1) #(B, M)
        ego_mask = torch.einsum('ij,ik->ijk', ego_traj_mask, ego_traj_mask)
        ego_mask = torch.where(ego_mask == 1, 0, -1e9)
        ego_mask = ego_mask.repeat(self._nheads, 1, 1)
        env_mask = torch.einsum('ij,ik->ijk', ego_traj_mask, encoding_mask.logical_not())
        env_mask = torch.where(env_mask == 1, 0, -1e9)
        env_mask = env_mask.repeat(self._nheads, 1, 1)

        #caculate attention
        query = ego_traj_ori_encoding
        out = self.decoder(query, encoding, encoding, ego_mask, env_mask) #(B, M, D)
        ego_traj = self.ego_traj_decoder(out)
        ego_traj = ego_traj.reshape(ego_traj.shape[0], ego_traj.shape[1], 80, 3)
        pi = self.pi_head(out).squeeze()
        scores = self.scorer(out)

        return ego_traj, pi, scores