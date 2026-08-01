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
import re

def normalize_token(token):
    if token == "[mem]":
        return "[mem]"
    if token.startswith("0x")  or token == "himm":
        return "NUM"
    if token.startswith("[") or token.endswith("]") or ("(" in token and ")" in  token):
        inner = token.strip('[]')
        if inner.startswith('(') and inner.endswith(')'):
            inner = inner[1:-1].strip()
        # offset(base)
        match = re.match(r'([-\+]?\s*0x[0-9a-fA-F]+|\d+)?\((\w+)\)', inner)
        if match:
            offset, base = match.groups()
            if base:
                return f"[{base}NUM]"
            else:
                return "NUM"
        parts = re.split(r'[\+\-\*]', inner)
        base = None
        for p in parts:
            p = p.strip("[] ").strip()
            if not p:
                continue
            if re.match(r'^[-+]?(0x)?[0-9a-fA-F]+$', p):
                continue
            base = p
            break
        if base:
            return f"[{base}NUM]"
        else:
            return "NUM"

    return token

def normalize_bb(bb_norm):
    norm_tokens = []
    for insn in bb_norm:
        if insn[0] == '_':
            insn = insn[1:]
        insn = insn.replace('{', '').replace('}', '').replace('_', ' ').replace(' ', ',', 1)
        tokens = insn.split(',')
        for token in tokens:
            token = token.replace(' ', '')
            idx = token.find('[')
            token = token[idx:] if idx != -1 else token
            if token != '':
                norm_tokens.append(normalize_token(token))
    return norm_tokens


def get_token_mapping(input_dir, num_token, target):

    token_cnt = Counter()
    for f_json in tqdm(os.listdir(input_dir)):
        if not f_json.endswith(".json"):
            continue
        json_path = os.path.join(input_dir, f_json)
        with open(json_path) as f_in:
            jj = json.load(f_in)
            idb_path = list(jj.keys())[0]
            j_data = jj[idb_path]
            j_data.pop('arch', None)

            # Iterate over each function
            for fva in j_data:
                fva_data = j_data[fva]
                if target != None:
                    fva_data = fva_data[target]
                # Iterate over each basic-block
                for bb in fva_data['basic_blocks']:
                    norm_tokens = normalize_bb(fva_data['basic_blocks'][bb]['bb_norm'])
                    token_cnt.update(norm_tokens)
    print("[D] Found: {} tokens.".format(len(token_cnt.keys())))
    print("[D] Top 10 tokens: {}".format(token_cnt.most_common(10)))
    return {d[0]: c for c, d in enumerate(token_cnt.most_common(num_token))}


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
    G = nx.DiGraph()
    for node in nodes:
        G.add_node(node)
    for edge in edges:
        G.add_edge(edge[0], edge[1])

    nodelist = list(G.nodes())
    adj_mat = nx.to_numpy_array(G, nodelist=nodelist, dtype=np.int8)
    return adj_mat, nodelist


def create_features_matrix(node_list, fva_data, opc_dict, dim = 128):
    """
    Create the matrix with numerical features.

    Args:
        node_list: list of basic-blocks addresses
        fva_data: dict with features associated to a function
        opc_dict: selected opcodes.

    Return
        np.matrix: Numpy matrix with selected features.
    """
    f_mat = np.zeros((len(node_list), dim))

    # Iterate over each BBs
    for node_idx, node_fva in enumerate(node_list):
        if str(node_fva) not in fva_data["basic_blocks"]:
            # Skipping node
            continue
        node_data = fva_data["basic_blocks"][str(node_fva)]
        norm_tokens = normalize_bb(node_data['bb_norm'])
        i = 0
        for token in norm_tokens:
            if i >= 128:
                break
            f_mat[node_idx][i] = opc_dict[token] + 1 if token in opc_dict else 0
            i += 1
    # WARNING
    # Forcing the type to np.int8 to limit memory usage.
    #   Use the same when parsing the data!
    return f_mat.astype(np.int16)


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


def create_functions_dict(input_folder, opc_dict,target=None):
    """
    Convert each function into a graph with BB-level features.

    Args:
        input_folder: a folder with JSON files from IDA_acfg_disasm
        opc_dict: dictionary that maps most common opcodes to their ranking.

    Return
        dict: map each function to a graph and features matrix
    """
    try:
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
                # print(len(j_data.keys()))
                for fva in j_data:
                    fva_data = j_data[fva]
                    if target != None:
                        fva_data = fva_data[target]
                    g_mat, nodes = create_graph(
                        fva_data['nodes'], fva_data['edges'])
                    f_mat = create_features_matrix(
                        nodes, fva_data, opc_dict)
                    functions_dict_json[idb_path][fva] = {
                        'graph': np_to_scipy_sparse(g_mat),
                        'opc': np_to_scipy_sparse(f_mat)
                    }
                    cmat = coo_matrix(g_mat,dtype=np.int32)
                    functions_dict_pkl[idb_path][fva] = {
                        'graph': (cmat.row, cmat.col, cmat.data,cmat.shape[0], cmat.shape[1]),
                        'opc': coo_matrix(f_mat)
                    }


        return functions_dict_json, functions_dict_pkl

    except Exception as e:
        print("[!] Exception in create_functions_dict\n{}".format(e))
        return dict()

@click.command()
@click.option('-i', '--input-dir', required=True,
              help='IDA_acfg_disasm JSON files.')
@click.option('--training', required=False, is_flag=True,
              help='Process training data')
@click.option('-n', '--num-tokens',
              default=500,
              help='Number of most frequent opcodes.')
@click.option('-d', '--opcodes-json',
              default="token_mapping_dict.json",
              help='JSON with selected opcodes.')
@click.option('-o', '--output-dir', required=True,
              help='Output directory.')
@click.option('-l', '--label',
              default='acfg',
              help="to distinguish different type.")
@click.option('-t', '--target',
              default=None,
              help="To handle ghidra generated graphs.")
def main(input_dir, training, num_tokens, opcodes_json, output_dir, label, target):
    # Create output directory if it doesn't exist
    if not os.path.isdir(output_dir):
        os.mkdir(output_dir)

    if training:
        opc_dict = get_token_mapping(input_dir, num_tokens, target)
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

    if not training and num_tokens > len(opc_dict):
        print("[!] Num opcodes is greater than training ({} > {})".format(
            num_tokens, len(opc_dict)))
        return

    o_dict, functions_dict_pkl = create_functions_dict(input_dir, opc_dict,target)
    o_json = "graph_func_dict_hbmp_{}.json".format( label)
    output_path = os.path.join(output_dir, o_json)
    with open(output_path, 'w') as f_out:
        json.dump(o_dict, f_out)

    o_json = "graph_func_dict_hbmp_{}.pkl".format(label)
    output_path = os.path.join(output_dir, o_json)
    with open(output_path, 'wb') as f_out:
        pickle.dump(functions_dict_pkl, f_out)

if __name__ == '__main__':
    main()