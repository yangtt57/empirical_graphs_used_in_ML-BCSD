package com.bai.graph;

import com.bai.util.GlobalState;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.Program;
import ghidra.program.model.pcode.*;
import org.json.JSONException;
import org.json.JSONObject;

import java.util.*;

public class DDSG {
    Function func;
    HighFunction hfunc;
    Program program;
    HashMap<Slice, HashSet<Slice>> edgesSeq = new HashMap<>();
    HashMap<Slice, HashSet<Slice>> edgesJmp = new HashMap<>();
    HashMap<Slice, HashSet<Slice>> edgesDD = new HashMap<>();
    HashMap<Slice, HashSet<Slice>> edgesDP = new HashMap<>();
    private void addSeqEdge(Slice from, Slice to) {
        HashSet<Slice> target = edgesSeq.getOrDefault(from, new HashSet<>());
        target.add(to);
        edgesSeq.put(from, target);
    }
    private void addJmpEdge(Slice from, Slice to) {
        HashSet<Slice> target = edgesJmp.getOrDefault(from, new HashSet<>());
        target.add(to);
        edgesJmp.put(from, target);
    }
    private void addDDEdge(Slice from, Slice to) {
        HashSet<Slice> target = edgesDD.getOrDefault(from, new HashSet<>());
        target.add(to);
        edgesDD.put(from, target);
    }
    private void addDPEdge(Slice from, Slice to) {
        HashSet<Slice> target = edgesDP.getOrDefault(from, new HashSet<>());
        target.add(to);
        edgesDP.put(from, target);
    }
    public DDSG(HighFunction highFunction) {
        func = highFunction.getFunction();
        hfunc = highFunction;
        program = GlobalState.currentProgram;
    }
    public JSONObject get_ddsg_disasm() throws JSONException {
        JSONObject out = new JSONObject();
        HashMap<PcodeBlockBasic, List<Slice>> blockSlices = new HashMap<>();
        List<Slice> allSlices = new ArrayList<>();
        HashMap<Slice, Integer> index = new HashMap<>();
        ArrayList<Integer> node_dump = new ArrayList<>();
        HashMap<String, HashMap<String, Object>> nodesVerb = new HashMap<>();
        ArrayList<Integer[]> edges_dump = new ArrayList<>();
        ArrayList<PcodeBlockBasic> bbs = hfunc.getBasicBlocks();
        for (PcodeBlockBasic bb: bbs) {
            List<Slice> slices = processBB(bb);
            blockSlices.put(bb, slices);
            allSlices.addAll(slices);
        }
        // add four edges
        addSequentialAndJumpFlows(blockSlices);
        addDataDependenceFlows(allSlices, blockSlices);
        addDataParallelFlows(blockSlices);
        int i = 0;
        for (Slice slice: allSlices) {
            if (!index.containsKey(slice)) {
                index.put(slice, i);
                node_dump.add(i);
                ArrayList<String> ins = new ArrayList<>();
                ArrayList<String> ops = new ArrayList<>();
                HashMap<String, Object> slice_info = new HashMap<>();
                for (PcodeOp inst: slice.insts) {
                    ins.add(inst.toString());
                    ops.add(inst.getMnemonic());
                }
                slice_info.put("bb_mnems", ops);
//                slice_info.put("bb_disasm", ins);
                nodesVerb.put(String.format("%d", i), slice_info);
                i++;
            }
        }
        for (Slice from: edgesSeq.keySet()) {
            for (Slice to: edgesSeq.get(from)) {
                edges_dump.add(new Integer[]{index.get(from), index.get(to), 1});
            }
        }
        for (Slice from: edgesDP.keySet()) {
            for (Slice to: edgesDP.get(from)) {
                edges_dump.add(new Integer[]{index.get(from), index.get(to), 2});
            }
        }
        for (Slice from: edgesDD.keySet()) {
            for (Slice to: edgesDD.get(from)) {
                edges_dump.add(new Integer[]{index.get(from), index.get(to), 3});
            }
        }
        for (Slice from: edgesJmp.keySet()) {
            for (Slice to: edgesJmp.get(from)) {
                edges_dump.add(new Integer[]{index.get(from), index.get(to), 4});
            }
        }
        out.put("nodes", node_dump);
        out.put("nverbs", nodesVerb);
        out.put("edges", edges_dump);
//        System.out.println(out);
        return out;
    }
    private List<Slice> processBB(PcodeBlockBasic bb) {
//        System.out.println("=== " + bb);
        List<Slice> slices = new ArrayList<>();
        Set<PcodeOp> processed = new HashSet<>();
        var op_iter = bb.getIterator();
        List<PcodeOp> instructions = new ArrayList<>();
        while (op_iter.hasNext()) {
            PcodeOp op = op_iter.next();
            instructions.add(op);
        }
        // backward
        Collections.reverse(instructions);
        for (PcodeOp inst: instructions) {

            if (processed.contains(inst)) continue;
//            System.out.println(inst + "@" + inst.hashCode());
            Slice newSlice = new Slice(bb);
            newSlice.addInstruction(inst, bb);
            processed.add(inst);
            // build data dependency
            Stack<PcodeOp> stack = new Stack<>();
            stack.push(inst);
            Set<PcodeOp> visited = new HashSet<>();

            while (!stack.isEmpty()) {
                PcodeOp current = stack.pop();
                // not in a block
                if (!bb.equals(current.getParent())) {
                    continue;
                }
//                System.out.println("  " + current + "@" + current.hashCode());
                visited.add(current);
                for (int i=0;i<current.getNumInputs();i++) {
                    int opcode = current.getOpcode();
                    if ((i == 0) && ((opcode == PcodeOp.LOAD) || (opcode == PcodeOp.STORE))) {
                        continue;
                    }
                    if ((i == 1) && (opcode == PcodeOp.INDIRECT)) {
                        continue;
                    }
                    VarnodeAST input = (VarnodeAST) current.getInput(i);
                    if (input != null) {
                        PcodeOp def = input.getDef();
                        if (visited.contains(def)) continue;
                        if (def != null) {
                            newSlice.addInstruction(def, def.getParent());
                            processed.add(def);
//                            System.out.println("    " +  i + " " + input +  " --- " + def + '@' + def.hashCode());
                            stack.push(def);
                        }
                    }
                }
            }
            newSlice.removeSomeInsts();
            slices.add(newSlice);
        }
        List<Slice> toRemove = new ArrayList<>();
        for (Slice slice: slices) {
            if (slice.insts.size() == 0) {
                toRemove.add(slice);
                continue;
            }
            PcodeOp lastInst = slice.getLastOp();
            for (Slice otherSlice: slices) {
                if (otherSlice.equals(slice)) continue;
                if (otherSlice.containInst(lastInst)) {
                    toRemove.add(slice);
                    break;
                }
            }
        }
        slices.removeAll(toRemove);
        for (Slice slice: slices) {
            Collections.reverse(slice.insts);
        }
        return slices;
    }

    private PcodeOp getLastPcode(PcodeBlockBasic bb) {
        var op_iter = bb.getIterator();
        PcodeOp lastOp = null;
        while (op_iter.hasNext()) {
            lastOp = op_iter.next();
        }
        return lastOp;
    }
    private void addSequentialAndJumpFlows(HashMap<PcodeBlockBasic, List<Slice>> blockSlices) {
        for (PcodeBlockBasic bb: blockSlices.keySet()) {
            PcodeOp lastOp = getLastPcode(bb);
            for (int i = 0; i < bb.getOutSize(); i++) {
                PcodeBlockBasic destBB = (PcodeBlockBasic) bb.getOut(i);
                List<Slice> srcSlices = blockSlices.get(bb);
                List<Slice> dstSlices = blockSlices.get(destBB);

                if (srcSlices == null || dstSlices == null) continue;
                if (srcSlices.size() == 1 && dstSlices.size() == 1) {
                    if (lastOp.getOpcode() == PcodeOp.CBRANCH) {
                        addJmpEdge(srcSlices.get(0), dstSlices.get(0));
                    } else {
                        addSeqEdge(srcSlices.get(0), dstSlices.get(0));
                    }
                }
            }
        }
    }
    private void addDataDependenceFlows(List<Slice> slices, HashMap<PcodeBlockBasic, List<Slice>> blockSlices) {
        for (Slice slice: slices) {
            if (slice.otherBBAndInst.isEmpty()) continue;
            for (PcodeBlockBasic bb: slice.otherBBAndInst.keySet()) {
                PcodeOp targetOp = slice.otherBBAndInst.get(bb);
                List<Slice> otherBBSlices = blockSlices.get(bb);
                for (Slice otherSlice: otherBBSlices) {
                    if (otherSlice.containInst(targetOp)) {
                        addDDEdge(otherSlice, slice);
                    }
                }
            }
        }
    }
    private void addDataParallelFlows(HashMap<PcodeBlockBasic, List<Slice>> blockSlices) {
        for (PcodeBlockBasic bb: blockSlices.keySet()) {
            if (!bb.getIterator().hasNext()) continue;
            PcodeOp lastOp = getLastPcode(bb);
            for (int i = 0; i < bb.getOutSize(); i++) {
                PcodeBlockBasic destBB = (PcodeBlockBasic) bb.getOut(i);
                List<Slice> srcSlices = blockSlices.get(bb);
                List<Slice> dstSlices = blockSlices.get(destBB);
                if (srcSlices == null || dstSlices == null) continue;
                if (srcSlices.size() == 1 && dstSlices.size() == 1) continue;
                if (lastOp.getOpcode() == PcodeOp.CBRANCH) {
                    Slice conditonJmpSlice = null;
                    for (Slice srcSlice: srcSlices) {
                        if (srcSlice.containInst(lastOp)) {
                            conditonJmpSlice = srcSlice;
                            break;
                        }
                    }
                    for (Slice dstSlice: dstSlices) {
                        addDPEdge(conditonJmpSlice, dstSlice);
                    }
                } else {
                    for (Slice srcSlice: srcSlices) {
                        for (Slice dstSlice: dstSlices) {
                            addDPEdge(srcSlice, dstSlice);
                        }
                    }
                }
            }
        }
    }
    public static class Slice {
        public static int nextId = 1;
        public int id;
        public final PcodeBlockBasic bb;
        public List<PcodeOp> insts = new ArrayList<>();
        public final HashMap<PcodeBlockBasic, PcodeOp> otherBBAndInst = new HashMap<>();
        public Slice(PcodeBlockBasic bb) {
            this.bb = bb;
            this.id = nextId++;
        }
        public void addInstruction(PcodeOp op, PcodeBlockBasic otherBB) {
            if (bb.equals(otherBB)) {
                insts.add(op);
            } else {
                otherBBAndInst.put(otherBB, op);
            }
        }
        public boolean containInst(PcodeOp op) {
            return insts.contains(op);
        }
        public PcodeOp getLastOp() {
            return this.insts.get(0);
        }
        public void removeSomeInsts() {
            // to remove some redundancy instructions, e.g. MULTIEQUAL, INDIRECT
            List<PcodeOp> newInsts = new ArrayList<>();
            boolean toRemove = true;
            for (PcodeOp inst: insts) {
                if ((inst.getOpcode() != PcodeOp.MULTIEQUAL) && (inst.getOpcode() != PcodeOp.INDIRECT)) {
                    toRemove = false;
                }
            }
            if (toRemove) {
                this.insts = newInsts;
            }
        }
    }
}
