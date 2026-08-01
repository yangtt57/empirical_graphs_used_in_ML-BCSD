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
from sentence_transformers import SentenceTransformer
import torch

device = 'cuda' if torch.cuda.is_available() else 'cpu'
DEFAULT_EMBEDDING_MODEL = "jinaai/jina-embeddings-v3"
# This is the revision recorded by the author-side Hugging Face cache. It still
# requires confirmation against the frozen BDG inputs before release.
DEFAULT_EMBEDDING_REVISION = "f1944de8402dcd5f2b03f822a4bc22a7f2de2eb9"
_embedding_model = None


def get_embedding_model():
    """Load pinned remote model code lazily, only when embeddings are needed."""
    global _embedding_model
    if _embedding_model is None:
        model_name = os.environ.get(
            "MLBCSD_BDG_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
        revision = os.environ.get(
            "MLBCSD_BDG_EMBEDDING_REVISION", DEFAULT_EMBEDDING_REVISION)
        _embedding_model = SentenceTransformer(
            model_name,
            revision=revision,
            trust_remote_code=True,
            device=device,
        )
    return _embedding_model

MAX_CONTENT_LEN = 512

def truncate_text(text, max_len=MAX_CONTENT_LEN):
    """Truncate a string in the middle, keeping the start and end."""
    if len(text) <= max_len:
        return text
    keep = max_len // 2
    return text[:keep] + " ... " + text[-keep:]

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
                for bb in fva_data['basic_blocks']:
                    if fva_data['basic_blocks'][bb]['type'] != "basic_block":
                        continue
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
        G.add_node(node[1])
    for edge in edges:
        G.add_edge(edge[0], edge[1], weight = edge[2])

    if len(list(G.nodes())) == 0:
        return None, None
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
    embedding_jobs = []
    # Iterate over each BBs
    for node_idx, node_fva in enumerate(node_list):
        if str(node_fva) not in fva_data["basic_blocks"]:
            # Skipping node
            continue

        node_data = fva_data["basic_blocks"][str(node_fva)]
        if node_data["type"] != "basic_block":
            content = node_data['content']
            truncated_content = truncate_text(content)
            embedding_jobs.append((node_idx, truncated_content))
            continue

        for mnem in node_data["bb_mnems"]:
            mnem = mnem.lstrip('_')
            if mnem in opc_dict:
                mnem_idx = opc_dict[mnem]
                f_mat[node_idx][mnem_idx] += 1
    if embedding_jobs:
        model = get_embedding_model()
        contents = [x[1] for x in embedding_jobs]
        torch.cuda.empty_cache()
        with torch.no_grad():
            embeddings = model.encode(
                contents, truncate_dim=200, batch_size=32, device=device)

            for i, (node_idx, _) in enumerate(embedding_jobs):
                f_mat[node_idx] = embeddings[i]
    # WARNING
    # Forcing the type to np.int8 to limit memory usage.
    #   Use the same when parsing the data!
    return f_mat.astype(np.float32)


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
    i = 0
    for f_json in tqdm(os.listdir(input_folder)):
        # if i < 11:
        #     i+=1
        #     continue
        if not f_json.endswith(".json"):
            continue
        print(f_json)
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
            if g_mat is None or nodes is None:
                continue
            f_mat = create_features_matrix(
                nodes, fva_data, opc_dict, target)
            # functions_dict_json[idb_path][fva] = {
            #     'graph': np_to_scipy_sparse(g_mat),
            #     'opc': np_to_scipy_sparse(f_mat)
            # }
            functions_dict_pkl[idb_path][fva] = {
                'graph': coo2tuple(g_mat),
                'opc': f_mat
            }
    return functions_dict_pkl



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

    functions_dict_pkl = create_functions_dict(input_dir, opc_dict,target)
    # o_json = "graph_func_dict_opc_xxx_{}.json".format( label)
    # output_path = os.path.join(output_dir, o_json)
    # with open(output_path, 'w') as f_out:
    #     json.dump(o_dict, f_out)

    o_json = "graph_func_dict_opc_xxx_{}.pkl".format(label)
    output_path = os.path.join(output_dir, o_json)
    with open(output_path, 'wb') as f_out:
        pickle.dump(functions_dict_pkl, f_out)

if __name__ == '__main__':
    main()
