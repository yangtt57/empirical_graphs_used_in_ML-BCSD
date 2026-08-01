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

def parse_nxopr(pcode_asm):
    s = pcode_asm.find('(')
    e = pcode_asm.find(')')
    return tuple(pcode_asm[s+1:e].split(', ')), pcode_asm[e+1:].strip()

def parse_pcode(pcode_asm):
    '''
    Examples:
    (register, 0x20, 4) COPY (const, 0x0, 4)
    (unique, 0x8380, 4) INT_ADD (register, 0x4c, 4) , (const, 0xfffffff0, 4)
     ---  STORE (STORE, 0x1a1, 0) , (unique, 0x8280, 4) , (register, 0x20, 4)
     ---  BRANCH (ram, 0x22128, 4)
    '''
    NOP_OPERAND = ' --- '
    dst_opr = None
    if pcode_asm.startswith(NOP_OPERAND):
        pcode_asm = pcode_asm[len(NOP_OPERAND)+1:]
    else:
        dst_opr, pcode_asm = parse_nxopr(pcode_asm)
    opc_e = pcode_asm.find(' ')
    if opc_e != -1:
        opc, pcode_asm = pcode_asm[:opc_e], pcode_asm[opc_e:].strip()
    else:
        opc, pcode_asm = pcode_asm, ""
    oprs = [] if dst_opr is None else [dst_opr,]
    while len(pcode_asm) != 0:
        src_opr, pcode_asm = parse_nxopr(pcode_asm)
        oprs.append(src_opr)
    return (opc, oprs)


def normalize_pcode_opr(opr, arch):
    if opr[0] in ['register']:
        return f'{arch}_reg', arch + '_' + '_'.join(opr)
    elif opr[0] in ['STORE', 'const']:
        return 'val', '_'.join(opr[:-1]) # omit dummy size field
    elif opr[0] in ['unique', 'NewUnique', 'ram', 'stack', 'VARIABLE']:
        return 'val', opr[0]
    else:
        raise Exception(f"Unkown operand type {opr[0]}. FULL: {opr}. ")


def normalize_pcode(pcode, arch):
    normalized_pcode = [('opc', pcode[0])]
    for opr in pcode[1]:
        normalized_pcode.append(normalize_pcode_opr(opr, arch))
    return normalized_pcode


def normalize_sng_opc(opc, arch):
    # Raw Formats:
    # ConstLong: L(%x, %d)
    # ConstDouble: D(%f, %d)
    # MemorySpace: SPACE(%x)
    # Store: "%s(%x, %d)", {'REG','MEM','STA','OTH'}, id, size
    # Project/Subpiece: PROJ(%d)
    # 1. Retain small integers.
    # 2. Register regs with arch id.
    if opc.startswith('L('):
        v = int(opc[2:opc.find(',')], 16)
        return 'val', f'L_{v}'
    elif opc.startswith('D('):
        v = float(opc[2:opc.find(',')])
        return 'val', f'D_{v}'
    elif opc.startswith('REG('):
        v = int(opc[4:opc.find(',')], 16)
        s = int(opc[opc.find(',')+1:opc.find(')')], 16)
        return f'{arch}_reg', f'{arch}_REG_{v}_{s}'
    elif opc[:3] in ['MEM', 'STA', 'OTH']:
        return 'val', opc[:3]
    elif opc.startswith('PROJ('):
        return 'opc', 'PROJ'
    else:
        return 'opc', opc

def process_nverb(gtype, nverb: list, arch):
    assert isinstance(nverb, list)
    if len(nverb) == 0:
        return []
    if gtype == 'SOG':
        ty, opc = normalize_sng_opc(nverb[0], arch)
        return [(ty, opc),]
    elif gtype == 'ISCG':
        parsed = parse_pcode(nverb[0])
        return normalize_pcode(parsed, arch)
    elif gtype == 'ACFG':
        results = []
        for inst in nverb:
            parsed = parse_pcode(inst)
            oprs = normalize_pcode(parsed, arch)
            results.extend(oprs)
        return results
    elif gtype == 'TSCG':
        if '(' == nverb[0][0]:
            ty, opc = normalize_pcode_opr(parse_nxopr(nverb[0])[0], arch)
        else:
            ty, opc = 'opc', nverb[0]
        return [(ty, opc),]
    else:
        assert "Unkown Graph Type"

def token_mapping_pcode(input_folder, num_opc, target=None, block=False):
    # Initialize counters and mapping dict
    opc_counters = {
        'opc': Counter(),
        'val': Counter(),
        'mips_reg': Counter(),
        'arm_reg': Counter(),
        'x_reg': Counter()
    }

    opc_occurs = {
        'opc': Counter(),
        'val': Counter(),
        'mips_reg': Counter(),
        'arm_reg': Counter(),
        'x_reg': Counter()
    }

    num_func = 0
    idmap = {'padding': 0}  # Initialize ID map with padding token

    # Walk input folder
    for f_json in tqdm(os.listdir(input_folder)):
        if not f_json.endswith('.json'):
            continue

        json_path = os.path.join(input_folder, f_json)
        with open(json_path, "r") as f_in:
            jj = json.load(f_in)

        # Determine architecture
        arch_name = f_json.split('-')[0].lower()
        if 'x86' in arch_name or 'x64' in arch_name:
            arch_key = 'x'
        elif 'mips' in arch_name:
            arch_key = 'mips'
        elif 'arm' in arch_name:
            arch_key = 'arm'
        else:
            continue  # Skip unsupported architectures

        idb_path = list(jj.keys())[0]
        j_data = jj[idb_path]
        j_data.pop('arch', None)  # Remove arch field

        # Process each function
        for fva in j_data:
            func_data = j_data[fva]
            if target:
                func_data = func_data.get(target, {})

            # Record token types appearing in the function
            func_tokens = {ty: set() for ty in opc_counters.keys()}

            if block:
                for bb in func_data.get('basic_blocks', {}):
                    bb_data = func_data['basic_blocks'][bb]
                    nverb = bb_data.get('bb_disasm', [])

                    # Process tokens in basic blocks
                    for ty, token in process_nverb('ACFG', nverb, arch_key):
                        if ty and token:
                            # Update global counters
                            opc_counters[ty][token] += 1
                            # Record tokens appearing in the function
                            func_tokens[ty].add(token)

            # Update token frequencies
            for ty, tokens in func_tokens.items():
                for token in tokens:
                    opc_occurs[ty][token] += 1

            num_func += 1

    print("\n[i] Statistics collection finished.")
    print(f"Total functions: {num_func}")

    # Thresholds - use the provided num_opc argument
    ths = {
        'opc': 50,             # opcodes: map the most frequent num_opc tokens
        'val': 50,                # values: appear in at least 1% of functions
        'mips_reg': 50,           # MIPS registers: appear in at least 1% of functions
        'arm_reg': 50,            # ARM registers: appear in at least 1% of functions
        'x_reg': 50               # x86/x64 registers: appear in at least 1% of functions
    }

    # Build a mapping for each token type
    for ty, counter in opc_counters.items():
        # Get all tokens of this type, sorted by frequency
        sorted_items = counter.most_common()

        print(f"\n[D] Processing type '{ty}':")
        print(f"  Total tokens found: {len(sorted_items)}")

        # Apply type-specific filtering
        if isinstance(ths[ty], int):  # count threshold (opcodes)
            # Keep the top-N most frequent tokens
            items_to_map = sorted_items[:ths[ty]]
            print(f"  Mapping top {ths[ty]} most frequent tokens")
        else:  # frequency threshold (values/registers)
            # Keep tokens that appear in enough functions
            min_occur = ths[ty] * num_func
            items_to_map = [
                (token, count) for token, count in sorted_items
                if opc_occurs[ty].get(token, 0) >= min_occur
            ]
            print(f"  Mapping tokens with frequency ≥ {ths[ty]*100}% ({len(items_to_map)} tokens)")

        # Assign IDs
        for token, count in items_to_map:
            if token not in idmap:
                idmap[token] = len(idmap)

        print(f"  Newly mapped: {len(items_to_map)} tokens")
        print(f"  Current total IDs: {len(idmap)}")

    print(f"\n[i] Word ID assignment finished. Total IDs: {len(idmap)}")
    print(f"  Special tokens: padding(0), UNK({idmap['UNK']})")

    return idmap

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
        # print(type(edge), edge)
        if len(edge) < 3:
            # edge[2] = 0
            edge = [edge[0], edge[1], 0]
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
    else:
        # Iterate over each BBs
        for node_idx, node_fva in enumerate(node_list):
            if str(node_fva) not in fva_data["basic_blocks"]:
                # Skipping node
                continue
            node_data = fva_data["basic_blocks"][str(node_fva)]
            for mnem in node_data["bb_mnems"]:
                mnem = mnem.lstrip('_')
                if mnem in opc_dict:
                    mnem_idx = opc_dict[mnem]
                    f_mat[node_idx][mnem_idx] += 1
    # WARNING
    # Forcing the type to np.int8 to limit memory usage.
    #   Use the same when parsing the data!
    return f_mat.astype(np.int8)

def create_features_matrix_pcode(node_list, fva_data, opc_dict, arch):
    f_mat = np.zeros((len(node_list), len(opc_dict)))
    for node_idx, node_fva in enumerate(node_list):
        if str(node_fva) not in fva_data["basic_blocks"]:
            # Skipping node
            continue
        node_data = fva_data["basic_blocks"][str(node_fva)]
        nverb = node_data.get('bb_disasm', [])
        for ty, token in process_nverb('ACFG', nverb, arch):
            if token in opc_dict:
                token_id = opc_dict[token]
                f_mat[node_idx][token_id] += 1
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
    functions_dict_json = defaultdict(dict)
    functions_dict_pkl = defaultdict(dict)
    print(len(os.listdir(input_folder)))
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
                    nodes, fva_data, opc_dict, target)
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
        opc_dict = token_mapping(input_dir, num_opcodes, target) if (target is None) or (target.lower() != 'pcode') else token_mapping_pcode(input_dir, num_opcodes, target, block=True)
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
