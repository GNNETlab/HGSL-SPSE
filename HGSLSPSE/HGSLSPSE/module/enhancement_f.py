import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class Feature_encoder(nn.Module):
    def __init__(self, hidden_dim, feats_dim_list, feat_drop, num_classes):
        super(Feature_encoder, self).__init__()
        self.hidden_dim = hidden_dim
        self.fc_v = nn.Linear(64, 4019, bias=True)
        nn.init.xavier_normal_(self.fc_v.weight, gain=1.414)
        self.fc_v2 = nn.Linear(4019, hidden_dim, bias=True)
        nn.init.xavier_normal_(self.fc_v2.weight, gain=1.414)

        self.fc_list = nn.ModuleList([nn.Linear(feats_dim, hidden_dim, bias=True)
                                      for feats_dim in feats_dim_list])
        for fc in self.fc_list:
            nn.init.xavier_normal_(fc.weight, gain=1.414)

        if feat_drop > 0:
            self.feat_drop = nn.Dropout(feat_drop)
        else:
            self.feat_drop = lambda x: x

        self.predict_1 = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.predict_2 = nn.Linear(hidden_dim, num_classes, bias=True)
        self.feat_trans = nn.Linear(256, 64, bias=True)

    def forward(self, features_G):
        h_all = []
        for i in range(len(features_G)):
            h_all.append(F.elu(self.fc_list[i](features_G[i])))
        h = torch.cat((h_all[0], h_all[1], h_all[2], h_all[3]), 1)
        h = F.elu(self.feat_trans(h))
        h = self.feat_drop(h)
        adj_f = h
        adj_f = F.normalize(adj_f, dim=1, p=1)
        mask_v1, _ = get_feat_mask(h, mask_rate=0.7)
        h_masked = h * (1 - mask_v1).to(h.device)
        h1 = h_masked
        h1 = F.normalize(h1, dim=1, p=2)
        return h1, adj_f


def get_feat_mask(features, mask_rate):
    feat_node = features.shape[1]
    mask = torch.zeros(features.shape)
    samples = np.random.choice(feat_node, size=int(feat_node * mask_rate), replace=False)
    mask[:, samples] = 1
    return mask, samples
