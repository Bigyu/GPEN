import time
from torch.nn.utils.rnn import pad_sequence
import torch
import networkx as nx
import numpy as np

def batch2pad(batch):
    '''
    The j-th element in batch vector is i if node j is in the i-th subgraph.
    The i-th row of pad matrix contains the nodes in the i-th subgraph.
    batch [0,1,0,0,1,1,2,2]->pad [[0,2,3],[1,4,5],[6,7,-1]]
    '''
    uni, inv = batch.unique(return_inverse=True)
    idx = torch.arange(inv.shape[0], device=batch.device)
    return pad_sequence([idx[batch == i] for i in uni[uni >= 0]],
                        batch_first=True,
                        padding_value=-1).to(torch.int64)

@torch.jit.script
def pad2batch(pad):
    '''
    pad [[0,2,3],[1,4,5],[6,7,-1]]->batch [0,1,0,0,1,1,2,2]
    '''
    batch = torch.arange(pad.shape[0])
    batch = batch.reshape(-1, 1)
    batch = batch[:, torch.zeros(pad.shape[1], dtype=torch.int64)]
    batch = batch.to(pad.device).flatten()
    pos = pad.flatten()
    idx = pos >= 0
    return batch[idx], pos[idx]

@torch.jit.script
def MaxZOZ(x, pos):
    '''
    produce max-zero-one label
    x is node feature
    pos is a pad matrix like [[0,2,3],[1,4,5],[6,7,-1]], whose i-th row contains the nodes in the i-th subgraph.
    -1 is padding value.
    '''
    z = torch.zeros(x.shape[0], device=x.device, dtype=torch.int64)
    pos = pos.flatten()
    tpos = pos[pos >= 0].to(z.device)
    z[tpos] = 1
    return z

def traverse_tree_bfs(G, root):
    traversal_order = [None] * len(G.nodes())  
    order = 0  
    traversal_order[root] = order
    
    for order, node in enumerate(nx.breadth_first_search.bfs_edges(G, root)):
        traversal_order[node[1]] = order+1 

    return traversal_order

def traverse_tree_dfs(G, root):
    traversal_order = [None] * len(G.nodes()) 
    order = 0 
    traversal_order[root] = order
   
    for order, node in enumerate(nx.depth_first_search.dfs_edges(G, root)):
        traversal_order[node[1]] = order+1  

    return traversal_order

def create_x_dis(pos_list):
    max_pos = max(pos_list)  
    num_nodes = len(pos_list) 

    attr_matrix = np.zeros((num_nodes, max_pos + 1))
    print(attr_matrix.shape,"----------------------------------------")

    for i, pos in enumerate(pos_list):
        attr_matrix[i, pos] = 1

    return attr_matrix

def edge_index_to_index_matrix(edge_index, x):
    m = edge_index.size(1)
    n = x.shape[0]
    row_indices = torch.cat((edge_index[0], edge_index[1])).to(x.device)
    col_indices = torch.cat((torch.arange(m),torch.arange(m))).to(x.device)
    values = torch.ones(2 * m)

    index_matrix_sparse = torch.sparse_coo_tensor(
        torch.stack([row_indices, col_indices]), values, (n, m), device=x.device
    )
    return index_matrix_sparse

def is_node_set_connected(G, nodes):
    """
    Check if a set of nodes in graph G is connected.
    
    Parameters:
    G (networkx.Graph): An undirected graph
    nodes (set): Set of nodes to check
    
    Returns:
    bool: True if the node set is connected, False otherwise
    """
    nodes = nodes.flatten()
    connected_component = nx.node_connected_component(G, nodes[0])
    return np.in1d(nodes,connected_component)

def create_edge_metric(index_matrix,pos):
    pos = pos.flatten()
    tpos = pos[pos >= 0].to(index_matrix.device)
    row_indices = tpos.to(index_matrix.device)
    col_indices = tpos.to(index_matrix.device)
    values = torch.ones(len(tpos)).to(index_matrix.device)

    z = torch.sparse_coo_tensor(
        torch.stack([row_indices, col_indices]), values, (index_matrix.shape[0], index_matrix.shape[0])
    ).to(index_matrix.device)
    return z

def largest_connected_subgraph(graph, node_set):
    subgraph = graph.subgraph(node_set)
    connected_components = list(nx.connected_components(subgraph))
    largest_cc = max(connected_components, key=len)
    return largest_cc

def find_largest_connected_subgraphs(graph, trn_pos):
    largest_ccs = []
    for node_set in trn_pos:
        # Remove invalid nodes (like padding zeros or other invalid values)
        tnode_set = node_set[node_set >= 0]
        largest_cc = largest_connected_subgraph(graph, tnode_set)
        largest_ccs.append(list(largest_cc))
    return largest_ccs

def pad_list_to_matrix(list_of_lists, target_col_size, padding_value=-1):
    num_rows = len(list_of_lists)
    padded_matrix = np.full((num_rows, target_col_size), padding_value)
    
    for i, row in enumerate(list_of_lists):
        padded_matrix[i, :min(len(row), target_col_size)] = row[:target_col_size]
    
    return padded_matrix

def filter_subgraphs(largest_ccs, y, n):   
    indices = [i for i, subgraph in enumerate(largest_ccs) if len(subgraph) > n]
    filtered_largest_ccs = [largest_ccs[i] for i in indices]
    filtered_y = y[indices]
    
    return filtered_largest_ccs, filtered_y

def filter_and_find_largest_connected_subgraphs(graph, trn_pos, y, n):
    largest_ccs = []
    labels = []
    for i, node_set in enumerate(trn_pos):
        tnode_set = node_set[node_set >= 0]
        largest_cc_list = new_largest_connected_subgraphs(graph, tnode_set)
        for largest_cc in largest_cc_list:
            if len(largest_cc) > n:
                largest_ccs.append(list(largest_cc))
                labels.append(y[i])
    
    return largest_ccs, np.array(labels)

def new_largest_connected_subgraphs(graph, node_set):
    subgraph = graph.subgraph(node_set)
    connected_components = list(nx.connected_components(subgraph))
    max_size = max(len(cc) for cc in connected_components)
    largest_ccs = [cc for cc in connected_components if len(cc) == max_size]
    return largest_ccs