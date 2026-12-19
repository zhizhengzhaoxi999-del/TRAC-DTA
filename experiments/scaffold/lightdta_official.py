# Upstream: https://github.com/Huang-zilin/LightDTA-final
# Commit: 1f2503d65fcc1c618f8f02bd427594c6fbb76963
# The following RWNet and TDNet definitions are unmodified upstream code.
# -*- coding:utf-8 -*-
import torch
import torch.nn as nn
from torch.nn import MultiheadAttention
from torch_geometric.utils import dropout_adj
from torch_geometric.nn import GCNConv, global_mean_pool as gep

class RWNet(nn.Module):
    def __init__(self, n_output=1, output_dim=128, num_features_xd=78, num_features_pro=33, num_features_ppi = 64):
        num_heads = 4
        super(RWNet, self).__init__()
        self.output_dim = output_dim
        self.n_output = n_output

        self.molGconv1 = GCNConv(num_features_xd, num_features_xd * 2)
        self.molGconv2 = GCNConv(num_features_xd * 2, num_features_xd * 4)
        self.molGconv3 = GCNConv(num_features_xd * 4, output_dim)
        self.molFC1 = nn.Linear(output_dim, 1024)
        self.molFC2 = nn.Linear(1024, output_dim)

        self.ppiGconv1 = GCNConv(num_features_ppi, 1024)
        self.ppiGconv2 = GCNConv(1024, output_dim)
        self.ppiFC1 = nn.Linear(output_dim, 1024)
        self.ppiFC2 = nn.Linear(1024, 64)


        self.relu = nn.ReLU()
        self.dropout1 = nn.Dropout(0.1)
        self.dropout2 = nn.Dropout(0.2)
        self.dropout3 = nn.Dropout(0.2)

        # combined layers
        self.fc1 = nn.Linear(2 * output_dim, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.out = nn.Linear(512, self.n_output)
        self.mha1 = MultiheadAttention(output_dim, num_heads)
        self.lin = nn.Linear(64, 128)
        self.relu2 = nn.ReLU()

    def forward(self, mol_data, pro_data, ppi_edge, new_ppi_features):
        x, edge_index, batch = mol_data.x, mol_data.edge_index, mol_data.batch
        seq_num = pro_data.seq_num

        x = self.relu(self.molGconv1(x, edge_index))
        x = self.relu(self.molGconv2(x, edge_index))
        x = self.relu(self.molGconv3(x, edge_index))
        x = gep(x, batch)
        x = self.dropout2(self.relu(self.molFC1(x)))
        x = self.dropout2(self.molFC2(x))

        ppi_edge, _ = dropout_adj(edge_index=ppi_edge, p=0.2, force_undirected=True, num_nodes=max(seq_num) + 1, training=self.training)
        ppi_x = self.dropout1(self.relu(self.ppiGconv1(new_ppi_features, ppi_edge)))
        ppi_x = self.dropout1(self.relu(self.ppiGconv2(ppi_x, ppi_edge)))
        ppi_x = self.dropout1(self.relu(self.ppiFC1(ppi_x)))
        ppi_x = self.dropout1(self.ppiFC2(ppi_x))
        ppi_x = ppi_x[seq_num]
        ppi_x = self.dropout3(self.relu2(self.lin(ppi_x)))

        # combination
        xc1 = torch.cat((x, ppi_x), 1)
        xc = self.dropout1(self.relu(self.fc1(xc1)))
        xc = self.dropout1(self.relu(self.fc2(xc)))
        embedding = xc
        out = self.out(xc)

        # embedding
        return out, xc


class TDNet(nn.Module): #Top-Down strategy
    def __init__(self, n_output=1, output_dim=128, num_features_xd=78, num_features_pro=33,num_features_ppi = 1442):
        super(TDNet, self).__init__()
        self.output_dim = output_dim
        self.n_output = n_output

        # GCN encoder used for extracting drug features.
        self.molGconv1 = GCNConv(num_features_xd, num_features_xd * 2)
        self.molGconv2 = GCNConv(num_features_xd * 2, num_features_xd * 4)
        self.molGconv3 = GCNConv(num_features_xd * 4, output_dim)
        self.molFC1 = nn.Linear(output_dim, 1024)
        self.molFC2 = nn.Linear(1024, output_dim)

        # GCN encoder used for extracting protein features.
        self.proGconv1 = GCNConv(num_features_pro,64)
        self.proGconv2 = GCNConv(output_dim,output_dim)
        self.proGconv3 = GCNConv(output_dim,output_dim)
        self.proFC1 = nn.Linear(output_dim,1024)
        self.proFC2 = nn.Linear(1024,output_dim)

        # GCN encoder used for extracting PPI features.
        self.ppiGconv1 = GCNConv(num_features_ppi, 1024)
        self.ppiGconv2 = GCNConv(1024, output_dim)
        self.ppiFC1 = nn.Linear(output_dim, 1024)
        self.ppiFC2 = nn.Linear(1024, 64)


        self.relu = nn.ReLU()
        self.dropout1 = nn.Dropout(0.1)
        self.dropout2 = nn.Dropout(0.2)

        # classifier
        self.fc1 = nn.Linear(2 * output_dim, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.out = nn.Linear(512, self.n_output)

    def forward(self, mol_data, pro_data, ppi_edge, ppi_features, pro_graph):
        x, edge_index, batch = mol_data.x, mol_data.edge_index, mol_data.batch
        seq_num = pro_data.seq_num
        p_x, p_edge_index, p_edge_len, p_batch = pro_graph

        # Extracting drug features
        x = self.relu(self.molGconv1(x, edge_index))
        x = self.relu(self.molGconv2(x, edge_index))
        x = self.relu(self.molGconv3(x, edge_index))
        x = gep(x, batch) # global mean pooling
        x = self.dropout2(self.relu(self.molFC1(x)))
        x = self.dropout2(self.molFC2(x))

        # DropEdge
        ppi_edge, _ = dropout_adj(edge_index=ppi_edge, p=0.2, force_undirected=True, num_nodes=max(seq_num) + 1,training=self.training)
        # Extracting protein functional features from PPI graph.
        ppi_x = self.dropout1(self.relu(self.ppiGconv1(ppi_features, ppi_edge)))
        ppi_x = self.dropout1(self.relu(self.ppiGconv2(ppi_x, ppi_edge)))
        ppi_x = self.dropout1(self.relu(self.ppiFC1(ppi_x)))
        ppi_x = self.dropout1(self.ppiFC2(ppi_x))
        ppi_x = ppi_x[p_batch] #Extracting the representations of the proteins corresponding to the current batch from the PPI node embeddings based on their indices, and then duplicating and expanding them according to the number of nodes for each protein.
        # ppi_x = ppi_x[seq_num]

        # Extracting protein structural features from protein graphs.
        p_x = self.relu(self.proGconv1(p_x, p_edge_index))
        p_x = torch.cat((torch.add(p_x, ppi_x), torch.sub(p_x, ppi_x)), -1) # feature combination
        p_x = self.relu(self.proGconv2(p_x, p_edge_index))
        p_x = self.relu(self.proGconv3(p_x, p_edge_index))
        p_x = gep(p_x, p_batch)
        p_x = self.dropout2(self.relu(self.proFC1(p_x)))
        p_x = self.dropout2(self.proFC2(p_x))
        p_x = p_x[seq_num]

        # combination
        xc1 = torch.cat((x, p_x), 1) #在这一步输出会导致重新训练
        # classifier
        xc = self.dropout1(self.relu(self.fc1(xc1)))
        xc = self.dropout1(self.relu(self.fc2(xc)))
        embedding = xc
        out = self.out(xc)

        return out, xc1
