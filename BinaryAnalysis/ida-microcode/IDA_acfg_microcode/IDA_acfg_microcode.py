import os
import idaapi
import idautils
import idc
import ida_pro
import ida_auto
import os, sys
import networkx as nx
import ida_ua
import json
import time
import ntpath
import ida_funcs
import ida_hexrays
import re

def get_microcode_opname(opcode):
    """
    Get the microcode opcode name
    """
    mcode_names = {
        ida_hexrays.m_nop: "nop",
        ida_hexrays.m_stx: "stx",
        ida_hexrays.m_ldx: "ldx",
        ida_hexrays.m_ldc: "ldc",
        ida_hexrays.m_mov: "mov",
        ida_hexrays.m_neg: "neg",
        ida_hexrays.m_lnot: "lnot",
        ida_hexrays.m_bnot: "bnot",
        ida_hexrays.m_xds: "xds",
        ida_hexrays.m_xdu: "xdu",
        ida_hexrays.m_low: "low",
        ida_hexrays.m_high: "high",
        ida_hexrays.m_add: "add",
        ida_hexrays.m_sub: "sub",
        ida_hexrays.m_mul: "mul",
        ida_hexrays.m_udiv: "udiv",
        ida_hexrays.m_sdiv: "sdiv",
        ida_hexrays.m_umod: "umod",
        ida_hexrays.m_smod: "smod",
        ida_hexrays.m_or: "or",
        ida_hexrays.m_and: "and",
        ida_hexrays.m_xor: "xor",
        ida_hexrays.m_shl: "shl",
        ida_hexrays.m_shr: "shr",
        ida_hexrays.m_sar: "sar",
        ida_hexrays.m_cfadd: "cfadd",
        ida_hexrays.m_ofadd: "ofadd",
        ida_hexrays.m_cfshl: "cfshl",
        ida_hexrays.m_cfshr: "cfshr",
        ida_hexrays.m_sets: "sets",
        ida_hexrays.m_seto: "seto",
        ida_hexrays.m_setp: "setp",
        ida_hexrays.m_setnz: "setnz",
        ida_hexrays.m_setz: "setz",
        ida_hexrays.m_setae: "setae",
        ida_hexrays.m_setb: "setb",
        ida_hexrays.m_seta: "seta",
        ida_hexrays.m_setbe: "setbe",
        ida_hexrays.m_setg: "setg",
        ida_hexrays.m_setge: "setge",
        ida_hexrays.m_setl: "setl",
        ida_hexrays.m_setle: "setle",
        ida_hexrays.m_jcnd: "jcnd",
        ida_hexrays.m_jnz: "jnz",
        ida_hexrays.m_jz: "jz",
        ida_hexrays.m_jae: "jae",
        ida_hexrays.m_jb: "jb",
        ida_hexrays.m_ja: "ja",
        ida_hexrays.m_jbe: "jbe",
        ida_hexrays.m_jg: "jg",
        ida_hexrays.m_jge: "jge",
        ida_hexrays.m_jl: "jl",
        ida_hexrays.m_jle: "jle",
        ida_hexrays.m_jtbl: "jtbl",
        ida_hexrays.m_ijmp: "ijmp",
        ida_hexrays.m_goto: "goto",
        ida_hexrays.m_call: "call",
        ida_hexrays.m_icall: "icall",
        ida_hexrays.m_ret: "ret",
        ida_hexrays.m_push: "push",
        ida_hexrays.m_pop: "pop",
        ida_hexrays.m_und: "und",
        ida_hexrays.m_ext: "ext",
        ida_hexrays.m_f2i: "f2i",
        ida_hexrays.m_f2u: "f2u",
        ida_hexrays.m_i2f: "i2f",
        ida_hexrays.m_u2f: "u2f",
        ida_hexrays.m_f2f: "f2f",
        ida_hexrays.m_fneg: "fneg",
        ida_hexrays.m_fadd: "fadd",
        ida_hexrays.m_fsub: "fsub",
        ida_hexrays.m_fmul: "fmul",
        ida_hexrays.m_fdiv: "fdiv",
    }

    return mcode_names.get(opcode, f"unknown_{opcode}")
def dump_minsn(insn):
    opname = get_microcode_opname(insn.opcode)
    return f"{opname}"
def strip_markup(text):
    # Remove common control characters
    line = re.sub(r'[\x00-\x08\x0B-\x0C\x0E-\x1F]', '', text)
    line = line.replace('\t', ' ')
    line = line.replace('\\*', '')
    # Optionally collapse multiple spaces
    line = re.sub(r' +', ' ', line)
    return line.strip()

def run_acfg_microcode(idb_path, fva_list, output_dir) -> None:
    """Extract the features from each function. Save results to JSON."""
    print("[D] Processing: %s" % idb_path)

    # Create output directory if it does not exist
    if not os.path.isdir(output_dir):
        os.mkdir(output_dir)
    output_dict = dict()
    output_dict[idb_path] = dict()

    for fva in fva_list:
        print(f"[D] {fva}")
        start_time = time.time()
        nodes_set, edges_set = set(), set()
        bbs_dict = dict()
        # func = ida_funcs.get_func(fva)
        func = idaapi.get_func(fva)
        if not func:
            print("Invalid function address")
            continue
        mbr = ida_hexrays.mba_ranges_t(func)
        hf = ida_hexrays.hexrays_failure_t()

        mba = ida_hexrays.gen_microcode(mbr, hf, reqmat=ida_hexrays.MMAT_LOCOPT)
        if not mba:
            print(f"Failed to generate microcode: {hf.desc()} on {fva}")
            continue
        bb_map = dict()
        for i in range(mba.qty):
            mblock = mba.get_mblock(i)
            if not mblock:
                continue
            bb_len = 0
            insn = mblock.head
            bb_mnems = list()
            bb_microcodes = list()
            while insn:
                bb_mnems.append(dump_minsn(insn))
                bb_microcodes.append(strip_markup(insn._print()))
                insn = insn.next
                bb_len += 1

            if bb_len != 0:
                nodes_set.add(mblock.serial)
                bb_map[mblock.serial] = bb_len
                bbs_dict[mblock.serial] = {
                    'bb_len': bb_len,
                    'bb_mnems': bb_mnems,
                    'bb_micros': bb_microcodes
                }
        for i in range(mba.qty):
            mblock = mba.get_mblock(i)
            if not mblock:
                continue
            succs = list(mblock.succset)
            for succ in succs:
                if (succ in  bb_map.keys()) and bb_map[succ] != 0:
                    edges_set.add((mblock.serial, succ))
        elapsed_time = time.time() - start_time
        func_dict = {
            'nodes': list(nodes_set),
            'edges': list(edges_set),
            'elapsed_time': elapsed_time,
            'basic_blocks': bbs_dict
        }

        output_dict[idb_path][hex(fva)] = func_dict

    out_name = ntpath.basename(idb_path.replace(".i64", "_acfg_microcode.json"))
    with open(os.path.join(output_dir, out_name), "w") as f_out:
        json.dump(output_dict, f_out)

if __name__ =='__main__':
    if not idaapi.get_plugin_options("acfg_microcode"):
        print("[!] -Oacfg_microcode option is missing")
        idc.qexit(1)
    plugin_options = idaapi.get_plugin_options("acfg_microcode").split(":")
    if len(plugin_options) != 3:
        print("[!] -Oacfg_microcode:INPUT_JSON:IDB_PATH:OUTPUT_DIR is required")
        idc.qexit(1)
    input_json = plugin_options[0]
    idb_path = plugin_options[1]
    output_dir = plugin_options[2]
    with open(input_json) as f_in:
        selected_functions = json.load(f_in)
    if idb_path not in selected_functions:
        print("[!] Error! IDB path (%s) not in %s" % (idb_path, input_json))
        idc.qexit(1)
    fva_list = selected_functions[idb_path]
    print("[D] Found %d addresses" % len(fva_list))
    import time
    start = time.time()
    run_acfg_microcode(idb_path, fva_list, output_dir)
    end = time.time()
    print(end - start)
    print("[D] finish")
    idc.qexit(0)
