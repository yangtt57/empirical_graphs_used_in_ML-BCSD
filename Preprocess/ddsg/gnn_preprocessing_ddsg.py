import click
import json
import networkx as nx
import numpy as np
import os
import pickle
from collections import Counter
from collections import defaultdict
from scipy.sparse import coo_matrix
from tqdm import tqdm


def token_mapping (input_folder, num_opc, target=None):
    """
    Extract the list of most frequent opcodes across the training data.

    Args:
        input_folder: a folder with JSON files from IDA_acfg_disasm
        num_opc: the number of most frequent opcodes to select.

    Return
        dict: map most common opcodes to their ranking.
    """
    opc_cnt = Counter()

    for f_json in tqdm(os.listdir(input_folder)):
        if not f_json.endswith(".json"):
            continue

        json_path = os.path.join(input_folder, f_json)
        with open(json_path) as f_in:
            jj = json.load(f_in)

            idb_path = list(jj.keys())[0]
            # print("[D] Processing: {}".format(idb_path))
            j_data = jj[idb_path]
            j_data.pop('arch', None)

            # Iterate over each function
            for fva in j_data:
                fva_data = j_data[fva]
                if target != None:
                    fva_data = fva_data[target]
                # Iterate over each basic-block
                if target is not None and target.lower() == 'ddsg':
                    for node in fva_data['nverbs']:
                        mnems = fva_data['nverbs'][node]['bb_mnems']
                        opc_cnt.update(mnems)
                else:
                    for bb in fva_data['basic_blocks']:
                        mnems = fva_data['basic_blocks'][bb]['bb_mnems']
                        mnems_clean = [mnem.lstrip('_') for mnem in mnems]
                        fva_data['basic_blocks'][bb]['bb_mnems'] = mnems_clean
                        opc_cnt.update(fva_data['basic_blocks'][bb]['bb_mnems'])

    print("[D] Found: {} mnemonics.".format(len(opc_cnt.keys())))
    print("[D] Top 10 mnemonics: {}".format(opc_cnt.most_common(10)))
    return {d[0]: c for c, d in enumerate(opc_cnt.most_common(num_opc))}

def create_graph(nodes, edges):
    """
    Create a NetworkX direct graph from the list of nodes and edges.

    Args:
        node_list: list of nodes
        edge_list: list of edges

    Return
        np.matrix: Numpy adjacency matrix
        list: nodes in the graph
    """
    G = nx.MultiDiGraph()
    for node in nodes:
        G.add_node(node)
    for edge in edges:
        if len(edge) < 3:
            edge[2] = 0
        G.add_edge(edge[0], edge[1], weight=edge[2])

    nodelist = list(G.nodes())
    adj_mat = nx.to_scipy_sparse_array(
            G, nodelist=nodelist, dtype=np.int8, format='coo')
    return adj_mat, nodelist


def create_features_matrix(node_list, fva_data, opc_dict, target=None):
    """
    Create the matrix with numerical features.

    Args:
        node_list: list of basic-blocks addresses
        fva_data: dict with features associated to a function
        opc_dict: selected opcodes.

    Return
        np.matrix: Numpy matrix with selected features.
    """
    f_mat = np.zeros((len(node_list), len(opc_dict)))
    if target is not None and  target.lower() == 'ddsg':
        for node_idx, node_fva in enumerate(node_list):
            if str(node_fva) not in fva_data["nverbs"]:
                # Skipping node
                continue
            node_data = fva_data["nverbs"][str(node_fva)]
            for mnem in node_data["bb_mnems"]:
                if mnem in opc_dict:
                    mnem_idx = opc_dict[mnem]
                    f_mat[node_idx][mnem_idx] += 1
    # WARNING
    # Forcing the type to np.int8 to limit memory usage.
    #   Use the same when parsing the data!
    return f_mat.astype(np.int8)


def np_to_scipy_sparse(np_mat):
    """
    Convert the Numpy matrix in input to a Scipy sparse matrix.

    Args:
        np_mat: a Numpy matrix

    Return
        str: serialized matrix
    """
    cmat = coo_matrix(np_mat)
    # Custom string serialization
    row_str = ';'.join([str(x) for x in cmat.row])
    col_str = ';'.join([str(x) for x in cmat.col])
    data_str = ';'.join([str(x) for x in cmat.data])
    n_row = str(np_mat.shape[0])
    n_col = str(np_mat.shape[1])
    mat_str = "::".join([row_str, col_str, data_str, n_row, n_col])
    return mat_str

def coo_matrix_to_str(cmat):
    """
    Convert the Numpy matrix in input to a Scipy sparse matrix.

    Args:
        np_mat: a Numpy matrix

    Return
        str: serialized matrix
    """
    # Custom string serialization
    row_str = ';'.join([str(x) for x in cmat.row])
    col_str = ';'.join([str(x) for x in cmat.col])
    data_str = ';'.join([str(x) for x in cmat.data])
    n_row = str(cmat.shape[0])
    n_col = str(cmat.shape[1])
    mat_str = "::".join([row_str, col_str, data_str, n_row, n_col])
    return mat_str

def coo2tuple(coo_mat):
    return (coo_mat.row, coo_mat.col, coo_mat.data, *coo_mat.shape)

def create_functions_dict(input_folder, opc_dict,target=None):
    """
    Convert each function into a graph with BB-level features.

    Args:
        input_folder: a folder with JSON files from IDA_acfg_disasm
        opc_dict: dictionary that maps most common opcodes to their ranking.

    Return
        dict: map each function to a graph and features matrix
    """
    functions_dict_json = defaultdict(dict)
    functions_dict_pkl = defaultdict(dict)
    for f_json in tqdm(os.listdir(input_folder)):
        if not f_json.endswith(".json"):
            continue

        json_path = os.path.join(input_folder, f_json)
        with open(json_path) as f_in:
            jj = json.load(f_in)


        idb_path = list(jj.keys())[0]
        # print("[D] Processing: {}".format(idb_path))
        j_data = jj[idb_path]
        j_data.pop('arch', None)

        # Iterate over each function
        for fva in j_data:
            fva_data = j_data[fva]
            if target != None:
                fva_data = fva_data[target]
            g_mat, nodes = create_graph(
                fva_data['nodes'], fva_data['edges'])
            f_mat = create_features_matrix(
                nodes, fva_data, opc_dict, target)
            functions_dict_json[idb_path][fva] = {
                'graph': coo_matrix_to_str(g_mat),
                'opc': np_to_scipy_sparse(f_mat)
            }

            functions_dict_pkl[idb_path][fva] = {
                'graph': coo2tuple(g_mat),
                'opc': coo_matrix(f_mat)
            }


    return functions_dict_json, functions_dict_pkl



@click.command()
@click.option('-i', '--input-dir', required=True,
              help='IDA_acfg_disasm JSON files.')
@click.option('--training', required=False, is_flag=True,
              help='Process training data')
@click.option('-n', '--num-opcodes',
              default=200,
              help='Number of most frequent opcodes.')
@click.option('-d', '--opcodes-json',
              default="opcodes_dict.json",
              help='JSON with selected opcodes.')
@click.option('-o', '--output-dir', required=True,
              help='Output directory.')
@click.option('-l', '--label',
              default='acfg',
              help="to distinguish different type.")
@click.option('-t', '--target',
              default=None,
              help="To handle ghidra generated graphs.")
def main(input_dir, training, num_opcodes, opcodes_json, output_dir, label, target):
    # Create output directory if it doesn't exist
    if not os.path.isdir(output_dir):
        os.mkdir(output_dir)

    if training:
        opc_dict = token_mapping(input_dir, num_opcodes, target)
        opcodes_json = opcodes_json[:-5] +'_' + label + '.json'
        output_path = os.path.join(output_dir, opcodes_json)
        with open(output_path, "w") as f_out:
            json.dump(opc_dict, f_out)
    else:
        if not os.path.isfile(opcodes_json):
            print("[!] Error loading {}".format(opcodes_json))
            return
        with open(opcodes_json) as f_in:
            opc_dict = json.load(f_in)

    if not training and num_opcodes > len(opc_dict):
        print("[!] Num opcodes is greater than training ({} > {})".format(
            num_opcodes, len(opc_dict)))
        return

    o_dict, functions_dict_pkl = create_functions_dict(input_dir, opc_dict,target)
    o_json = "graph_func_dict_opc_xxx_{}.json".format( label)
    output_path = os.path.join(output_dir, o_json)
    with open(output_path, 'w') as f_out:
        json.dump(o_dict, f_out)

    o_json = "graph_func_dict_opc_xxx_{}.pkl".format(label)
    output_path = os.path.join(output_dir, o_json)
    with open(output_path, 'wb') as f_out:
        pickle.dump(functions_dict_pkl, f_out)

if __name__ == '__main__':
    main()
