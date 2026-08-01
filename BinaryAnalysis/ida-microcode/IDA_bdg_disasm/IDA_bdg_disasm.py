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
import base64
import idaapi
import idc
import json
import ntpath
import os
import time
import ida_ida
from capstone import *
from collections import namedtuple
import re
import ida_bytes
import ida_xref

BasicBlock = namedtuple('BasicBlock', ['va', 'size', 'succs'])

import hashlib

def short_hash(s: str) -> str:
    h = hashlib.md5(s.encode()).hexdigest()
    # Convert to integer
    h_int = int(h, 16)
    return f"{h_int % 10000:04d}"



def get_bb_strings(bb, string_list):
    """
    Get unique strings in the basic block.

    Args:
        bb: a 'BasicBlock' instance
        string_list: list of strings, each with .ea attribute

    Return:
        list of unique strings found in this basic block
    """
    d_from = []
    strings = []
    seen = set()  # Deduplicate

    for h in idautils.Heads(bb.va, bb.va + bb.size):
        for xf in idautils.DataRefsFrom(h):
            d_from.append(xf)

    for k in string_list:
        if k.ea in d_from:
            s = str(k)
            if s not in seen:
                strings.append(s)
                seen.add(s)

    return strings

def get_bb_external_calls(bb):
    funcs = []
    seen = set()
    ea = bb.va
    while ea < bb.va + bb.size:
        if idaapi.is_call_insn(ea):
            call_target = idc.get_operand_value(ea, 0)
            target_name = idc.get_func_name(call_target) or f"unk_{call_target:x}"

            op_type = idc.get_operand_type(ea, 0)
            # direct call
            if op_type in [idc.o_near, idc.o_far] and target_name not in seen:
                funcs.append(target_name)
                seen.add(target_name)
        ea = idc.next_head(ea, bb.va + bb.size)
    return funcs

def get_bb_address_refs(bb):
    func_refs = []
    ea = bb.va
    ptr_size = 4
    if idaapi.inf_is_64bit():
        ptr_size = 8
    while ea < bb.va + bb.size:
        # Skip call instructions themselves (calls are direct, not address references)
        if idaapi.is_call_insn(ea):
            ea = idc.next_head(ea, bb.va + bb.size)
            continue

        for ref_ea in idautils.DataRefsFrom(ea):
            # Check whether the reference points to a function entry
            if ida_bytes.is_func(ida_bytes.get_flags(ref_ea)):
                func_name = idc.get_func_name(ref_ea)
                func_refs.append((ea, func_name))
                continue

            # Check whether the reference points to data containing a function pointer
            seg = idaapi.getseg(ref_ea)
            if seg and (seg.perm & idaapi.SEGPERM_READ):
                try:
                    # Read the pointer value
                    ptr_value = ida_bytes.get_qword(ref_ea) if ptr_size == 8 else ida_bytes.get_dword(ref_ea)

                    # Check whether the pointer points to a function
                    if ida_bytes.is_func(ida_bytes.get_flags(ptr_value)):
                        func_name = idc.get_func_name(ptr_value)
                        func_refs.append((ea, func_name))
                except:
                    pass

        # Check function addresses in instruction operands
        for op_idx in range(3):  # Check the first 3 operands
            op_type = idc.get_operand_type(ea, op_idx)

            # Direct function address reference
            if op_type in [idc.o_near, idc.o_far]:
                func_ea = idc.get_operand_value(ea, op_idx)
                if ida_bytes.is_func(ida_bytes.get_flags(func_ea)):
                    func_name = idc.get_func_name(func_ea)
                    func_refs.append((ea, func_name))

            # Function address in a memory reference
            elif op_type in [idc.o_mem, idc.o_displ]:
                mem_ea = idc.get_operand_value(ea, op_idx)
                if mem_ea != idc.BADADDR:
                    # Try to read the pointer value from memory
                    try:
                        ptr_value = ida_bytes.get_qword(mem_ea) if ptr_size == 8 else ida_bytes.get_dword(mem_ea)
                        if ida_bytes.is_func(ida_bytes.get_flags(ptr_value)):
                            func_name = idc.get_func_name(ptr_value)
                            func_refs.append((ea, func_name))
                    except:
                        pass

        # Check cross-references
        for xref in idautils.XrefsFrom(ea):
            # Code-to-code reference (non-call)
            if xref.type == ida_xref.dr_O and xref.iscode:
                if ida_bytes.is_func(ida_bytes.get_flags(xref.to)):
                    func_name = idc.get_func_name(xref.to)
                    func_refs.append((ea, func_name))

        ea = idc.next_head(ea, bb.va + bb.size)

    return list(set(func_refs))  # Deduplicate



def convert_procname_to_str(procname, bitness):
    """Convert the arch and bitness to a std. format."""
    # Convert to lowercase for case-insensitive comparison
    procname_lower = procname.lower()

    # Support both MIPS big endian and little endian
    if procname_lower in ['mipsb', 'mipsl', 'mips']:
        return "mips-{}".format(bitness)
    if procname_lower == "arm":
        return "arm-{}".format(bitness)
    if "pc" in procname_lower:
        return "x86-{}".format(bitness)
    if procname_lower == "riscv":
        return "riscv-{}".format(bitness)
    raise RuntimeError(
        "[!] Arch not supported ({}, {})".format(
            procname, bitness))


def get_bitness():
    """Return 32/64 according to the binary bitness."""
    # info = idaapi.get_inf_structure()
    # if info.is_64bit():
    #     return 64
    # elif info.is_32bit():
    #     return 32
    if ida_ida.inf_is_64bit():
        return 64
    elif ida_ida.inf_is_32bit_exactly():
        return 32


def initialize_capstone(procname, bitness):
    """
    Initialize the Capstone disassembler.
    """
    md = None
    prefix = "UNK_"

    # Convert to lowercase for case-insensitive comparison
    procname_lower = procname.lower()

    # Support both MIPS big endian and little endian
    if procname_lower in ['mipsb', 'mipsl', 'mips']:
        prefix = "M_"
        # Determine endianness
        endian_mode = CS_MODE_BIG_ENDIAN if procname_lower == 'mipsb' else CS_MODE_LITTLE_ENDIAN

        if bitness == 32:
            md = Cs(CS_ARCH_MIPS, CS_MODE_MIPS32 | endian_mode)
        if bitness == 64:
            md = Cs(CS_ARCH_MIPS, CS_MODE_MIPS64 | endian_mode)

    if procname_lower == "arm":
        prefix = "A_"
        if bitness == 32:
            # Support both ARM and Thumb modes
            md = Cs(CS_ARCH_ARM, CS_MODE_ARM)
            md.detail = True
            # We'll dynamically switch to Thumb when needed
        if bitness == 64:
            md = Cs(CS_ARCH_ARM64, CS_MODE_ARM)

    if "pc" in procname_lower:
        prefix = "X_"
        if bitness == 32:
            md = Cs(CS_ARCH_X86, CS_MODE_32)
        if bitness == 64:
            md = Cs(CS_ARCH_X86, CS_MODE_64)

    if procname_lower == "riscv":
        prefix = "R_"
        # Note: Capstone's RISC-V support may be limited
        if bitness == 32:
            md = Cs(CS_ARCH_RISCV, CS_MODE_RISCV32)
        if bitness == 64:
            md = Cs(CS_ARCH_RISCV, CS_MODE_RISCV64)

    if md is None:
        raise RuntimeError(
            "Capstone initialization failure ({}, {})".format(
                procname, bitness))

    # Set detail to True to get the operand detailed info
    md.detail = True
    return md, prefix


def capstone_disassembly(md, ea, size, prefix):
    """Return the BB (normalized) disassembly, with mnemonics and BB heads."""
    try:
        bb_heads, bb_mnems, bb_disasm, bb_norm = list(), list(), list(), list()

        # Iterate over each instruction in the BB
        byte_code = idc.get_bytes(ea, size)
        if byte_code is None:
            print("[!] Warning: Cannot read bytes at 0x{:x}".format(ea))
            return list(), list(), list(), list()

        # Check if this is Thumb mode (for ARM 32-bit)
        # Thumb instructions have odd addresses or specific IDA flags
        is_thumb = False
        if md.arch == CS_ARCH_ARM and (ea & 1 or idc.get_sreg(ea, "T") == 1):
            is_thumb = True
            # Align address for Thumb (remove LSB)
            ea = ea & ~1
            md.mode = CS_MODE_THUMB
        elif md.arch == CS_ARCH_ARM:
            md.mode = CS_MODE_ARM

        insn_count = 0
        for i_inst in md.disasm(byte_code, ea):
            insn_count += 1
            # Get the address
            bb_heads.append(i_inst.address)
            # Get the mnemonic
            bb_mnems.append(i_inst.mnemonic)
            # Get the disasm
            bb_disasm.append("{} {}".format(
                i_inst.mnemonic,
                i_inst.op_str))

            # Compute the normalized code. Ignore the prefix.
            # cinst = prefix + i_inst.mnemonic
            cinst = i_inst.mnemonic

            # Iterate over the operands
            for op in i_inst.operands:

                # Type register
                if (op.type == 1):
                    cinst = cinst + " " + i_inst.reg_name(op.reg)

                # Type immediate
                elif (op.type == 2):
                    imm = int(op.imm)
                    if (-int(5000) <= imm <= int(5000)):
                        cinst += " " + str(hex(op.imm))
                    else:
                        cinst += " " + str('HIMM')

                # Type memory
                elif (op.type == 3):
                    # If the base register is zero, convert to "MEM"
                    if (op.mem.base == 0):
                        cinst += " " + str("[MEM]")
                    else:
                        # Scale not available, e.g. for ARM
                        if not hasattr(op.mem, 'scale'):
                            cinst += " " + "[{}+{}]".format(
                                str(i_inst.reg_name(op.mem.base)),
                                str(op.mem.disp))
                        else:
                            cinst += " " + "[{}*{}+{}]".format(
                                str(i_inst.reg_name(op.mem.base)),
                                str(op.mem.scale),
                                str(op.mem.disp))

                if (len(i_inst.operands) > 1):
                    cinst += ","

            # Make output looks better
            cinst = cinst.replace("*1+", "+")
            cinst = cinst.replace("+-", "-")

            if "," in cinst:
                cinst = cinst[:-1]
            cinst = cinst.replace(" ", "_").lower()
            bb_norm.append(str(cinst))

        # Warning if no instructions were disassembled
        if insn_count == 0:
            print("[!] Warning: Capstone failed to disassemble any instructions at 0x{:x} (size: {}) [Thumb: {}]".format(ea, size, is_thumb))
            # Optionally check if this is really code
            if not idc.is_code(idc.get_full_flags(ea)):
                print("[!]   -> Address 0x{:x} is not marked as code in IDA".format(ea))

        return bb_heads, bb_mnems, bb_disasm, bb_norm

    except Exception as e:
        print("[!] Capstone exception at 0x{:x}: {}".format(ea, e))
        return list(), list(), list(), list()

def get_basic_blocks(fva):
    """Return the list of BasicBlock for a given function."""
    bb_list = list()
    func = idaapi.get_func(fva)
    if func is None:
        return bb_list
    for bb in idaapi.FlowChart(func):
        # WARNING: this function DOES NOT include the BBs with size 0
        # This is different from what IDA_acfg_features does.
        # if bb.end_ea - bb.start_ea > 0:
        if bb.end_ea - bb.start_ea > 0:
            bb_list.append(
                BasicBlock(
                    va=bb.start_ea,
                    size=bb.end_ea - bb.start_ea,
                    succs=[x.start_ea for x in bb.succs()]))
    return bb_list


def get_bb_disasm(bb, md, prefix):
    """Return the (nomalized) disassembly for a BasicBlock."""
    b64_bytes = base64.b64encode(idc.get_bytes(bb.va, bb.size))
    bb_heads, bb_mnems, bb_disasm, bb_norm = \
        capstone_disassembly(md, bb.va, bb.size, prefix)
    return b64_bytes, bb_heads, bb_mnems, bb_disasm, bb_norm

def add_node(bbs_dict, nodes_set, des, node: str):
    for b_key in bbs_dict.keys():
        if bbs_dict[b_key]['type'] == 'basic_block':
            continue
        if node == bbs_dict[b_key]['content']:
            return b_key
    nid = int(short_hash(node))
    existing_ids = {int(id) for _, id in nodes_set}
    while nid in existing_ids:
        nid = (nid + 1) % 10000
    nodes_set.add((des, nid % 10000))
    return nid % 10000


def run_bdg_disasm(idb_path, fva_list, output_dir):
    """Disassemble each function. Extract the CFG. Save output to JSON."""
    print("[D] Processing: %s" % idb_path)

    # Create output directory if it does not exist
    # if not os.path.isdir(output_dir):
    #     os.mkdir(output_dir)

    output_dict = dict()
    output_dict[idb_path] = dict()

    # procname = idaapi.get_inf_structure().procName.lower()
    procname = ida_ida.inf_get_procname()
    bitness = get_bitness()
    output_dict[idb_path]['arch'] = convert_procname_to_str(procname, bitness)
    md, prefix = initialize_capstone(procname, bitness)

    # Get the list of Strings for the IDB
    string_list = list(idautils.Strings())

    # Iterate over each function
    for fva in fva_list:
        start_time = time.time()
        nodes_set, edges_set = set(), set()
        bbs_dict = dict()
        i = 0
        for bb in get_basic_blocks(fva):
            # CFG
            nodes_set.add(('bb',bb.va))
            for dest_ea in bb.succs:
                edges_set.add((bb.va, dest_ea, 1))
            b64_bytes, bb_heads, bb_mnems, bb_disasm, bb_norm = \
                get_bb_disasm(bb, md, prefix)
            bbs_dict[bb.va] = {
                'type': 'basic_block',
                'bb_len': bb.size,      # Basic block size
                'bb_heads': bb_heads,   # Instruction address list
                'bb_mnems': bb_mnems,   # Instruction mnemonic list
                'bb_disasm': bb_disasm, # Disassembly text list
                'bb_norm': bb_norm      # Normalized disassembly text
                }
            funcs = get_bb_external_calls(bb)
            for func in funcs:
                nid = add_node(bbs_dict,nodes_set, 'external_func', func)
                edges_set.add((bb.va, nid, 2))
                bbs_dict[nid] = {
                    'type': 'external_func',
                    'content': func
                }

            func_refs = get_bb_external_calls(bb)
            for func in func_refs:
                nid = add_node(bbs_dict,nodes_set, 'address_ref', func)
                edges_set.add((bb.va, nid, 3))
                bbs_dict[nid] = {
                    'type': 'address_ref',
                    'content': func
                }

            strings = get_bb_strings(bb, string_list)
            for string in strings:
                nid = add_node(bbs_dict,nodes_set, 'str', string)
                edges_set.add((bb.va, nid, 4))
                bbs_dict[nid] = {
                    'type': 'string',
                    'content': string
                }


        elapsed_time = time.time() - start_time
        func_dict = {
            'nodes': list(nodes_set),
            'edges': list(edges_set),
            'elapsed_time': elapsed_time,
            'basic_blocks': bbs_dict
        }
        output_dict[idb_path][hex(fva)] = func_dict


    out_name = ntpath.basename(idb_path.replace(".i64", "_bdg_disasm.json"))
    with open(os.path.join(output_dir, out_name), "w") as f_out:
        json.dump(output_dict, f_out)



if __name__ =='__main__':
    if not idaapi.get_plugin_options("bdg_disasm"):
        print("[!] -Obdg_disasm option is missing")
        idc.qexit(1)
    plugin_options = idaapi.get_plugin_options("bdg_disasm").split(":")
    if len(plugin_options) != 3:
        print("[!] -Obdg_disasm:INPUT_JSON:IDB_PATH:OUTPUT_DIR is required")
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
    run_bdg_disasm(idb_path, fva_list, output_dir)
    end = time.time()
    print(end - start)
    print("[D] finish")
    idc.qexit(0)
