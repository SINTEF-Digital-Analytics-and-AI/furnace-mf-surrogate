"""MF-POD LSTM network (MultiFidelityNN), from the original MF-POD code, unchanged.
Source: https://github.com/ContiPaolo/MultiFidelity_POD. Not covered by this repository's MIT licence;
copyright remains with the author.

@author: Paolo Conti
"""
import torch.nn as nn


class MultiFidelityNN(nn.Module):
    def __init__(self, params, dim_input, dim_output):
        super(MultiFidelityNN, self).__init__()
        self.lstm_layers = nn.ModuleList()
        self.dropout_layers = nn.ModuleList()
        self.dense_layers = nn.ModuleList()

        self.lstm_layers.append(nn.LSTM(dim_input, params['nodes'], batch_first=True))
        prev_dim = params['nodes']

        for _ in range(params['lay'] - 1):
            self.lstm_layers.append(nn.LSTM(params['nodes'], params['nodes'], batch_first=True))
            self.dropout_layers.append(nn.Dropout(params['dropout']))
        
        for _ in range(params['lay_dense']):
            self.dense_layers.append(nn.Linear(prev_dim, params['nodes_dense']))
            prev_dim = params['nodes_dense']
       
        self.output_layer = nn.Linear(prev_dim, dim_output)

    def forward(self, x):
        for i in range(len(self.lstm_layers)):
            x, _ = self.lstm_layers[i](x)
            if i < len(self.dropout_layers):
                x = self.dropout_layers[i](x)
        
        for dense_layer in self.dense_layers:
            x = dense_layer(x)
        
        x = self.output_layer(x)
        return x
