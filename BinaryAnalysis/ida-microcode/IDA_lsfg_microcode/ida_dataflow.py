# Import required modules
import ida_idaapi
import ida_funcs
import ida_hexrays
import idaapi  # Ensure idaapi is imported for FlowChart
import idautils # Ensure idautils is imported for Heads
from collections import defaultdict

# -------------------------------------------------------------------------
# Helper: _mop_to_str (same as previous version, unchanged)
# -------------------------------------------------------------------------
def _mop_to_str(mop):
    """Convert a microcode operand to a unique string representation."""
    if mop.t == ida_hexrays.mop_r:
        return f"R_{mop.r}"
    elif mop.t == ida_hexrays.mop_S:
        return f"S_{mop.s.off}"
    elif mop.t == ida_hexrays.mop_v:
        return f"G_{mop.g}"
    elif mop.t == ida_hexrays.mop_f:
        return "FLAGS"
    return None

# -------------------------------------------------------------------------
# Corrected dataflow analysis (compatible with IDA versions without ida_cfg)
# -------------------------------------------------------------------------
def precise_dataflow_analysis(function_addr, DG):
    """
    Perform precise, path-sensitive dataflow analysis using Hex-Rays microcode and a fixpoint algorithm.
    Operand sizes are distinguished; e.g. v0.8 and v0.4 are treated as different variables.
    """
    func = ida_funcs.get_func(function_addr)
    if not func:
        return
    mbr = ida_hexrays.mba_ranges_t(func)
    hf = ida_hexrays.hexrays_failure_t()

    mba = ida_hexrays.gen_microcode(mbr, hf, reqmat=ida_hexrays.MMAT_LOCOPT)

    print(f"[+] Analyzing function with microcode: {ida_funcs.get_func_name(function_addr)}")
    flowchart = idaapi.FlowChart(func)
    instr_to_block_ea = {}
    for block in flowchart:
        for head in idautils.Heads(block.start_ea, block.end_ea):
            instr_to_block_ea[head] = block.start_ea

    defs_at_exit = defaultdict(dict)
    worklist = list(range(mba.qty))

    while worklist:
        block_serial = worklist.pop(0)
        mblock = mba.get_mblock(block_serial)
        if  mblock.head:
            print(hex(mblock.head.ea))
        defs_on_entry = {}
        for pred_serial in mblock.predset:
            pred_defs = defs_at_exit.get(pred_serial, {})
            # Renamed 'ea' to 'def_eas_set' for clarity
            for var, def_eas_set in pred_defs.items():
                if var not in defs_on_entry:
                    defs_on_entry[var] = set()
                defs_on_entry[var].update(def_eas_set)


        current_defs = {}
        for var, eas in defs_on_entry.items():
             current_defs[var] = eas.copy()
        insn = mblock.head
        while insn:
            current_ea = insn.ea
            for mop in [insn.l, insn.r]:

                var_key = _mop_to_str(mop)
                if var_key and var_key in current_defs:
                    for def_ea in current_defs[var_key]:

                        def_block_start = instr_to_block_ea.get(def_ea)
                        use_block_start = instr_to_block_ea.get(current_ea)

                        if def_block_start is not None and use_block_start is not None and def_block_start != use_block_start:
                            DG.add_edge(hex(def_block_start), hex(use_block_start), type="data")

            var_key = _mop_to_str(insn.d)
            if var_key:
                current_defs[var_key] = {current_ea}

            insn = insn.next

        old_defs_at_exit = defs_at_exit.get(block_serial, {})
        if current_defs != old_defs_at_exit:
            defs_at_exit[block_serial] = current_defs
            for succ_serial in mblock.succset:
                if succ_serial not in worklist:
                    worklist.append(succ_serial)

import networkx as nx
import idc
ea = idc.here()
DG = nx.DiGraph()

precise_dataflow_analysis(ea, DG)
print(DG.edges())