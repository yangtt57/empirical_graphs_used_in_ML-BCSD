import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops


class DenseLayer(nn.Module):
    def __init__(self,
                 in_dim,
                 out_dim,
                 layers=2,
                 activation='relu',
                 bias=False,
                 hidden_layers=None,
                 device=None,
                 dtype=None):
        """
        A simple implementation of the multi-layer perceptron.
        :param in_dim: the size of input tensor.
        :param out_dim: the size of output tensor.
        :param layers: the layer number of perceptron.
        :param activation: the activation function.
        :param bias: whether to use bias, whether the Linear layers should use bias.
        :param hidden_layers: a list of hidden layer sizes in order, if specified, layers is ignored
        """
        super(DenseLayer, self).__init__()
        factory_kwargs = {'device': device, 'dtype': dtype}

        # initialize activation function
        if activation == 'relu':
            activation_layer = nn.ReLU()
        elif activation == 'sigmoid':
            activation_layer = nn.Sigmoid()
        elif activation == 'tanh':
            activation_layer = nn.Tanh()
        elif activation == 'softmax':
            activation_layer = nn.Softmax(dim=-1)
        else:
            raise ValueError(f"Activation function {activation} not supported")

        # initialize hidden layers
        layer_list = []
        if hidden_layers is None:
            hidden_layers = [out_dim] * layers
        last_layer_size = in_dim
        for layer_size in hidden_layers:
            layer_list.append(nn.Linear(last_layer_size, layer_size, bias=bias, **factory_kwargs))
            layer_list.append(activation_layer)
            last_layer_size = layer_size
        layer_list.append(nn.Linear(last_layer_size, out_dim, bias=bias, **factory_kwargs))
        self.layer = nn.Sequential(*layer_list)

    def forward(self, inputs) -> torch.Tensor:
        """
        Forward propagation.
        :param inputs: A tensor of shape (N_1, N_2, ..., N_k, in_dim).
        :return:  A tensor of shape (N_1, N_2, ..., N_k, out_dim).
        """
        return self.layer(inputs)


class Structure2vecLayer(MessagePassing):
    def __init__(self, in_dim, out_dim, dense_layers=1, dense_activation='relu',
                 activation='tanh', dense_bias=False, bias=False, device=None, dtype=None):
        super(Structure2vecLayer, self).__init__(aggr='add')  # "add" aggregation
        factory_kwargs = {'device': device, 'dtype': dtype}
        self.linear = nn.Linear(in_dim, out_dim, bias=bias, **factory_kwargs)
        self.dense = DenseLayer(
            out_dim,
            out_dim,
            layers=dense_layers,
            activation=dense_activation,
            bias=dense_bias,
            **factory_kwargs
        )

        # Set activation function
        if activation == 'relu':
            self.activation = F.relu
        elif activation == 'sigmoid':
            self.activation = torch.sigmoid
        elif activation == 'tanh':
            self.activation = torch.tanh
        else:
            raise ValueError(f"Activation function {activation} not supported")

    def forward(self, x, edge_index, edge_weight=None):
        # Transforming node features
        transformed_features = self.linear(x)

        # Add self-loops to edge_index
        edge_index, edge_weight = add_self_loops(
            edge_index,
            edge_attr=edge_weight,
            fill_value=1.0,
            num_nodes=x.size(0),
        )

        # Start propagating messages
        return self.propagate(
            edge_index,
            x=transformed_features,
            edge_weight=edge_weight,
        )

    def message(self, x_j, edge_weight=None):
        # x_j has shape [num_edges, out_dim]
        if edge_weight is not None:
            return x_j * edge_weight.view(-1, 1)
        return x_j

    def update(self, aggr_out, x):
        # aggr_out has shape [num_nodes, out_dim]
        # Process through dense network and apply activation
        return self.activation(x + self.dense(aggr_out))


class Structure2Vec(nn.Module):
    def __init__(self, encoder, aggr, n_node_feat_dim=32,
                 out_dim=32,
                 iteration_round=2,
                 dense_layers=1,
                 dense_activation='relu',
                 activation='tanh',
                 dense_bias=False,
                 bias=False):
        """
        PyTorch Geometric implementation of Structure2vec used in (Gemini)[https://arxiv.org/abs/1708.06525].
        It can be described as the following formula:
            u_{i}^{0} = 0       (1)
            u_{i}^{j} = activation(linear(u_{i}^{j-1}) + dense(x_{i})) 0 < j < k      (2)
        :param in_dim: the dimension size fo node features(x_{i}) in input graph.
        :param out_dim: the dimension size fo node features(u_{i}^{k}) in output graph.
        :param iteration_round: the number of iteration rounds (k).
        :param dense_layers: The layer number of dense layers.
        :param dense_activation: The activation function used in dense layers.
        :param activation: activation function in equation (2).
        :param dense_bias: whether to use bias in dense layers.
        :param bias: Whether to use bias in linear layer of equation2.
        """
        super(Structure2Vec, self).__init__()
        self.encoder = encoder
        self.aggr = aggr
        self.iteration_round = iteration_round
        self.conv = Structure2vecLayer(
            in_dim=n_node_feat_dim,
            out_dim=out_dim,
            dense_layers=dense_layers,
            dense_activation=dense_activation,
            activation=activation,
            dense_bias=dense_bias,
            bias=bias,
        )

    def forward(self, x, edge_index, edge_feat, graph_idx, batch_size: int, edge_weight=None, node_weight=None):
        """
        Forward propagation.
        :param x: Node features of shape (num_nodes, in_dim).
        :param edge_index: Graph connectivity in COO format with shape [2, num_edges].
        :return: The updated node features of shape (num_nodes, out_dim).
        """
        if self.iteration_round == 0:
            return x

        x, e = self.encoder(x, edge_feat)
        # print(f"Input node features shape: {x.shape}, edge index shape: {edge_index.shape}, edge features shape: {e.shape}")
        # Initialize with zeros
        # h = torch.zeros_like(x)
        h = x.clone()
        # Iteratively update node embeddings
        for _ in range(self.iteration_round):
            h = self.conv(h, edge_index, edge_weight=edge_weight)

        if node_weight is not None:
            h = h * node_weight.view(-1, 1).to(dtype=h.dtype, device=h.device)
        return self.aggr(h, graph_idx, batch_size)
