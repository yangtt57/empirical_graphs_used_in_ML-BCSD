package com.bai.graph;
import com.bai.util.GlobalState;
import com.sun.jna.platform.mac.SystemB;
import ghidra.app.decompiler.*;
import ghidra.app.script.GhidraScript;
import ghidra.graph.*;
import ghidra.program.model.address.Address;
import ghidra.program.model.address.AddressFactory;
import ghidra.program.model.block.BasicBlockModel;
import ghidra.program.model.lang.Language;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.Program;
import ghidra.program.model.pcode.*;
import ghidra.service.graph.AttributedEdge;
import ghidra.service.graph.AttributedVertex;
import ghidra.util.exception.CancelledException;
import ghidra.util.task.TaskMonitor;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.BufferedWriter;
import java.io.FileWriter;
import java.io.IOException;
import java.util.*;

public class PDG extends GraphBasic {
    public class PDG_INST extends Graph_OP {
        DecompInterface decomplib = null;
        HashSet<PcodeOp> ctrlNodes = new HashSet<>();
        HashSet<PcodeOp> dataNodes = new HashSet<>();
        HashSet<PcodeOp> paramNodes = new HashSet<>();
        HashSet<PcodeOp> callNodes = new HashSet<>();
        HashMap<PcodeOp, HashSet<PcodeOp>> ctrlEdges = new HashMap<>();
        HashMap<PcodeOp, HashSet<PcodeOp>> dataEdges = new HashMap<>();
        HashMap<PcodeOp, HashSet<PcodeOp>> callEdges = new HashMap<>();
        private void addCtrlEdge(PcodeOp from, PcodeOp to) {
            HashSet<PcodeOp> target = ctrlEdges.getOrDefault(from, new HashSet<>());
            target.add(to);
            ctrlEdges.put(from, target);
        }
        private void addDataEdge(PcodeOp from, PcodeOp to) {
            HashSet<PcodeOp> target = dataEdges.getOrDefault(from, new HashSet<>());
            target.add(to);
            dataEdges.put(from, target);
        }

        public PDG_INST(HighFunction highFunction) {
            super();
            func = highFunction.getFunction();
            hfunc = highFunction;
            buildGraph(hfunc);
        }
        private void buildGraph(HighFunction hfunction) {
            ControlDependencyRunner cdrunner = new ControlDependencyRunner(GlobalState.currentProgram, GlobalState.monitor, new BasicBlockModel(GlobalState.currentProgram));

            HashMap<PcodeOp, HashSet<PcodeOp>> ddgraph = new HashMap<PcodeOp, HashSet<PcodeOp>>();
            HashMap<Address, HashSet<Address>> cdgraph = new HashMap<Address, HashSet<Address>>();
            this.constructDDG(hfunction, ddgraph);
            PcodeBlockBasic entry = getPcodeBlockContaining(hfunction.getBasicBlocks(), hfunction.getFunction().getEntryPoint());

            cdrunner.generateCDG(hfunction.getBasicBlocks(), cdgraph, entry);
            collectNodesEdges(hfunction, ddgraph, cdgraph, cdrunner.entryEdges);

//            HashSet<PcodeOp> noUseNodes = new HashSet<>();
//            for (PcodeOp op: dataNodes) {
//                if (dataEdges.get(op) == null &&
//                        op.getOpcode()!=PcodeOp.STORE&&
//                        op.getOpcode()!=PcodeOp.RETURN &&
//                        op.getOpcode()!=PcodeOp.BRANCH&&
//                        op.getOpcode()!=PcodeOp.CALL &&
//                        op.getOpcode()!=PcodeOp.CBRANCH &&
//                        op.getOpcode()!=PcodeOp.CALLIND &&
//                        op.getOpcode()!=PcodeOp.CALLOTHER
//                ) {
////                    System.out.println(op);
//                    noUseNodes.add(op);
//                }
//            }
//            for (PcodeOp op: ctrlNodes) {
//                if (ctrlEdges.get(op) == null) {
////                    System.out.println(op);
//                    noUseNodes.add(op);
//                }
//            }
//            for (PcodeOp op: noUseNodes) {
//                dataNodes.remove(op);
//                ctrlNodes.remove(op);
//                // Assume ctrlEdges is Map<K, List<V>>
//                for (var entryy : new HashMap<>(ctrlEdges).entrySet()) { // Use a copy to avoid concurrent modification
//                    var from = entryy.getKey();
//                    var target = entryy.getValue();
//                    if (target != null) {
//                        var iterator = target.iterator();
//                        while (iterator.hasNext()) {
//                            PcodeOp to = iterator.next();
//                            if (to == op) {
//                                iterator.remove(); // Safely remove the element
//                                ctrlEdges.put(from, target); // Update the map
//                            }
//                        }
//                    }
//                }
//                for (var entryy : new HashMap<>(dataEdges).entrySet()) { // Use a copy to avoid concurrent modification
//                    var from = entryy.getKey();
//                    var target = entryy.getValue();
//
//                    if (target != null) {
//                        var iterator = target.iterator();
//                        while (iterator.hasNext()) {
//                            PcodeOp to = iterator.next();
//                            if (to == op) {
//                                iterator.remove(); // Safely remove the element
//                                dataEdges.put(from, target); // Update the map
//                            }
//                        }
//                    }
//                }
//            }
//            for (PcodeOp op: dataNodes) {
//                if (op.getOpcode() == PcodeOp.CALL || op.getOpcode()==PcodeOp.CALLIND || op.getOpcode()==PcodeOp.CALLOTHER) {
//                    callNodes.add(op);
//                }
//            }
//            for (PcodeOp op: paramNodes) {
//                if (op.getOpcode() == PcodeOp.CALL || op.getOpcode()==PcodeOp.CALLIND || op.getOpcode()==PcodeOp.CALLOTHER) {
//                    callNodes.add(op);
//                }
//            }
//            for (PcodeOp op: ctrlNodes) {
//                if (op.getOpcode() == PcodeOp.CALL || op.getOpcode()==PcodeOp.CALLIND || op.getOpcode()==PcodeOp.CALLOTHER) {
//                    callNodes.add(op);
//                }
//            }
//            for (PcodeOp call: callNodes) {
//                HashSet<PcodeOp> others = new HashSet<>();
//                for (PcodeOp op: callNodes) {
//                    if (op!=call) {
//                        others.add(op);
//                    }
//                }
//                callEdges.put(call, others);
//            }
        }
        public JSONObject dump() throws JSONException {
            GraphJson json = new GraphJson(hfunc);
            return json.dumpGraphWithCall(ctrlNodes,dataNodes,paramNodes,callNodes,ctrlEdges,dataEdges,callEdges);
        }
        public JSONObject dumpPDG() throws JSONException {
            GraphJson json = new GraphJson(hfunc);
            return json.dumpGraphPDG(ctrlNodes,dataNodes,paramNodes,ctrlEdges,dataEdges);
        }
        public JSONObject dumpCDG() throws JSONException {
            GraphJson json = new GraphJson(hfunc);
            return json.dumpGraphCDG(ctrlNodes,dataNodes,paramNodes,ctrlEdges,dataEdges);
        }
        public JSONObject dumpDDG() throws JSONException {
            GraphJson json = new GraphJson(hfunc);
            return json.dumpGraphDDG(ctrlNodes,dataNodes,paramNodes,ctrlEdges,dataEdges);
        }
        private PDGDisplay displayer;
        public void display() throws Exception {
//            displayer = new PDGDisplay(func, hfunc);
//            displayer.display();
            JSONObject out = dumpPDG();
            System.out.println(out);
//            JSONObject out1 = dumpCDG();
//            System.out.println(out1);
//            JSONObject out2 = dumpDDG();
//            System.out.println(out2);
        }
        class PDGDisplay extends GraphDisplay {
            public PDGDisplay(Function func, HighFunction hfunc) {
                super(func, hfunc);
            }
            public void display() throws Exception {
                buildAttrGraph();
                displayGraph();
            }
            public void buildAttrGraph() {
                for (PcodeOp from: ctrlNodes) {
                    AttributedVertex o = createOpVertex(from);
                }
                for (PcodeOp from: dataNodes) {
                    AttributedVertex o = createOpVertex(from);
                }
                for (PcodeOp from: paramNodes) {
                    AttributedVertex o = createOpVertex(from);
                }

                for (PcodeOp from: ctrlEdges.keySet()) {
                    for (PcodeOp to : ctrlEdges.get(from)) {
                        AttributedEdge edge = createEdge(from, to);
                        edge.setAttribute(COLOR_ATTRIBUTE, "Red");
                    }
                }
                for (PcodeOp from: dataEdges.keySet()) {
                    for (PcodeOp to: dataEdges.get(from)) {
                        AttributedEdge edge = createEdge(from, to);
                        edge.setAttribute(COLOR_ATTRIBUTE, "Green");
                    }
                }
//                for (PcodeOp from: callNodes) {
//                    AttributedVertex o = createOpVertex(from);
//                }
//
//                for (PcodeOp from: callNodes) {
//                    for (PcodeOp to: callEdges.get(from)) {
////                        System.out.println(from + " -> " + to);
//                        AttributedEdge edge = createEdge(from, to);
//                        edge.setAttribute(COLOR_ATTRIBUTE, "Blue");
//                    }
//                }
            }
            protected AttributedVertex createOpVertex(PcodeOp op) {
                String name = op.toString();
                String id = getOpKey(op);
                if (op.getOpcode() == PcodeOp.MULTIEQUAL && Objects.equals(op.getInput(0).getAddress().toString(), "12345679")
                        && Objects.equals(op.getOutput().getAddress().toString(), "12345679")) {
                    name = "ENTRY";
                }
                AttributedVertex vert = graph.addVertex(id, name);
                if (op.getOpcode() == PcodeOp.CBRANCH || Objects.equals(name, "ENTRY") ) {
                    vert.setAttribute(ICON_ATTRIBUTE, "Circle");
                    vert.setAttribute(COLOR_ATTRIBUTE, "Blue");
                } else if (op.getOpcode() == PcodeOp.CALL || op.getOpcode()==PcodeOp.CALLIND || op.getOpcode()==PcodeOp.CALLOTHER) {
                    vert.setAttribute(COLOR_ATTRIBUTE, "Black");
                } else {
                    vert.setAttribute(ICON_ATTRIBUTE, "Square");
                }
                return vert;
            }
        }
        public void constructDDG(HighFunction hfunction, HashMap<PcodeOp, HashSet<PcodeOp>> graph) {
            ArrayList<PcodeBlockBasic> bb = hfunction.getBasicBlocks();
            Language language = hfunction.getLanguage();
            Iterator<PcodeBlockBasic> pbb = bb.iterator();
            while (pbb.hasNext()) {
                PcodeBlockBasic b = pbb.next();
                Iterator<PcodeOp> ops = b.getIterator();

//			System.out.printf(b.toString() + "\n");
                while (ops.hasNext()) {
                    PcodeOp pcodeOp = ops.next();
//				System.out.printf("%s\n", toString(pcodeOp, language));
                    if (pcodeOp.getOpcode() == PcodeOp.INDIRECT || pcodeOp.getOpcode() == PcodeOp.MULTIEQUAL)
                        continue;

                    HashSet<PcodeOp> def = new HashSet<PcodeOp>();
                    for (int i = 0; i < pcodeOp.getNumInputs(); ++i) {
                        HashSet<PcodeOp> visited = new HashSet<PcodeOp>();
                        visited.add(pcodeOp);
                        HashSet<PcodeOp> inputDef = getRealDef(pcodeOp.getInput(i), visited);
                        if (inputDef != null) {
                            def.addAll(inputDef);
//						this.printf("defs: %s", toString(pcodeOp.getInput(i).getDef(), language));
                        }
                    }

                    graph.put(pcodeOp, def);
                }
            }
        }

        public HashSet<PcodeOp> getRealDef(Varnode vnode, HashSet<PcodeOp> visited) {
            if (vnode.getDef() == null || visited.contains(vnode.getDef()))
                return null;
            HashSet<PcodeOp> ret = new HashSet<PcodeOp>();
            visited.add(vnode.getDef());
            if (vnode.getDef().getOpcode() != PcodeOp.INDIRECT && vnode.getDef().getOpcode() != PcodeOp.MULTIEQUAL) {
                ret.add(vnode.getDef());
            } else {
                for (int i = 0; i < vnode.getDef().getNumInputs(); i++) {
                    HashSet<PcodeOp> parentdef = getRealDef(vnode.getDef().getInput(i), visited);
                    if (parentdef != null)
                        ret.addAll(parentdef);
                }
            }
            return ret;
        }

        public PcodeBlockBasic getPcodeBlockContaining(ArrayList<PcodeBlockBasic> blocks, Address entry) {
            for (PcodeBlockBasic b : blocks) {
                if (b.contains(entry))
                    return b;
                if (b.contains(entry.add(4))) //clang binaries
                    return b;
            }
            return null;
        }

        public void collectNodesEdges(HighFunction hfunction, HashMap<PcodeOp, HashSet<PcodeOp>> ddgraph,
                                      HashMap<Address, HashSet<Address>> cdgraph, HashSet<Address> entryEdges) {

            int sqn = 114514;
            AddressFactory addressFactory = GlobalState.flatAPI.getAddressFactory();
            int size = 4;
            // begin node
            Address address_begin = addressFactory.getAddress("0x12345679");
            Varnode varnode_begin = new Varnode(address_begin, size);
            PcodeOp entry = new PcodeOp(address_begin, sqn, PcodeOp.MULTIEQUAL, new Varnode[]{varnode_begin}, varnode_begin);
            ctrlNodes.add(entry);
            for (int i = 0; i < hfunction.getFunctionPrototype().getNumParams(); ++i) {
                var param = hfunction.getFunctionPrototype().getParam(i);
                if (param == null) {
                    System.out.println("Parameter " + i + " is null, skipping.");
                    continue;
                }
                // Get the representative variable
                HighVariable highVar = param.getHighVariable();
                if (highVar == null) {
                    System.out.println("Parameter " + i + " has null HighVariable, skipping.");
                    continue;
                }
                Varnode key = highVar.getRepresentative();
                if (key == null) {
                    System.out.println("Parameter " + i + " has null Representative, skipping.");
                    continue;
                }
                Iterator<PcodeOp> desc = key.getDescendants();
                while (desc.hasNext()) {
                    PcodeOp use = desc.next();
                    paramNodes.add(use);
                    addCtrlEdge(entry, use);
                }
            }
            for (Address cur : entryEdges) {
                Iterator<PcodeOpAST> itr = hfunction.getPcodeOps(cur);
                while (itr.hasNext()) {
                    PcodeOpAST pcode = itr.next();
                    if (pcode.getOpcode() == PcodeOp.CBRANCH) {
                        ctrlNodes.add(pcode);
                    } else {
                        dataNodes.add(pcode);
                    }
                    addCtrlEdge(entry, pcode);
                }
            }
            for (PcodeOp cur2 : ddgraph.keySet()) {
                for (PcodeOp def : ddgraph.get(cur2)) {
                    dataNodes.add(def);
                    if (cur2.getOpcode() == PcodeOp.CBRANCH) {
                        ctrlNodes.add(cur2);
                    } else {
                        dataNodes.add(cur2);
                    }
//                    System.out.println("def : " + def + "   " + "cur: " + cur2);
                    addDataEdge(def, cur2);
                }
            }
            for (Address cur : cdgraph.keySet()) {
                Iterator<PcodeOpAST> itr = hfunction.getPcodeOps(cur);
                PcodeOpAST last = null;
                while (itr.hasNext()) {
                    last = itr.next();
                }
                if (last != null) {
                    if (last.getOpcode() != 5) {
                        continue;
                    }
                    ctrlNodes.add(last);
                    for (Address dep : cdgraph.get(cur)) {
                        Iterator<PcodeOpAST> itr2 = hfunction.getPcodeOps(dep);
                        while (itr2.hasNext()) {
                            PcodeOpAST pcode2 = itr2.next();
                            dataNodes.add(pcode2);
                            addCtrlEdge(last, pcode2);
                        }
                    }
                }
            }
//            for (PcodeOp from : ctrlEdges.keySet()) {
//                for (PcodeOp to : ctrlEdges.get(from)) {
//                    System.out.println(from + "  =>  " + to);
//                }
//            }
//            System.out.println("---------------------------------------------------------------");
//            for (PcodeOp from : dataEdges.keySet()) {
//                for (PcodeOp to : dataEdges.get(from)) {
//                    System.out.println(from + "  =>  " + to);
//                }
//            }
        }
        class ControlDependencyRunner {
            private Program currentProgram;
            private TaskMonitor monitor;
            private BasicBlockModel bbm;
            private PcodeBlockVertex stopCB;
            HashSet<Address> entryEdges;
            Map<PcodeBlockBasic, PcodeBlockVertex> instanceMap;

            public ControlDependencyRunner(Program currentProgram, TaskMonitor monitor, BasicBlockModel bbm) {
                this.currentProgram = currentProgram;
                this.monitor = monitor;
                this.bbm = bbm;
            }

            public  <T> T getLastElement(Iterator<T> iterator) {
                T lastElement = null;
                while (iterator.hasNext()) {
                    lastElement = iterator.next();
                }
                return lastElement;
            }

            public void generateCDG(ArrayList<PcodeBlockBasic> blocks, HashMap<Address, HashSet<Address>> graph, PcodeBlockBasic entry) {
                try {
                    this.stopCB = new PcodeBlockVertex("STOP");
                    this.entryEdges = new HashSet<Address>();
                    this.instanceMap = new HashMap<>();
                    GDirectedGraph<PcodeBlockVertex, PcodeBlockBasicEdge> rcfg = this.createReverseCFG(blocks);
//                    String outfile = "test.txt";
//                    try(BufferedWriter bw = new BufferedWriter(new FileWriter(outfile, true))) {
//                        bw.write(func.getName());
//                        bw.newLine();
//                        bw.write(rcfg.getVertices().toString());
//                        bw.newLine();
//                    }catch (IOException e) {
//                        e.printStackTrace();
//                    }
                    GDirectedGraph<PcodeBlockVertex, GEdge<PcodeBlockVertex>> postDominanceTree = GraphAlgorithms
                            .findDominanceTree(rcfg, this.monitor);
                    for (PcodeBlockBasicEdge edge : rcfg.getEdges()) {
                        PcodeBlockVertex desBB = edge.getStart();
                        PcodeBlockVertex srcBB = edge.getEnd();
                        if (!GraphAlgorithms.findDominance(rcfg, desBB, this.monitor).contains(srcBB)) {
                            Iterator<PcodeOp> iter = srcBB.getCodeBlock().getIterator();
                            Address terminator = getLastElement(iter).getSeqnum().getTarget();
                            this.addControlDepFromDominatedBlockToDominator(terminator, srcBB, desBB, postDominanceTree, graph);
                        }
                    }
                    this.addControlDepFromDominatedBlockToEntry(this.instanceMap.get(entry), postDominanceTree);
                } catch (Exception e1) {
                    e1.printStackTrace();
                }
            }

            private PcodeBlockVertex containsAny(Collection<PcodeBlockVertex> srcBB, Collection<PcodeBlockVertex> desBB) {
                for (PcodeBlockVertex des : desBB) {
                    if (srcBB.contains(des)) {
                        return des;
                    }
                }
                return null;
            }

            public void addControlDepFromDominatedBlockToEntry(PcodeBlockVertex entryBB,
                                                               GDirectedGraph<PcodeBlockVertex, GEdge<PcodeBlockVertex>> postDominanceTree) {
                Collection<PcodeBlockVertex> dominatedBlock = new HashSet<PcodeBlockVertex>();
                dominatedBlock.add(entryBB);
                while (true) {
                    Collection<PcodeBlockVertex> newDominatedBlock = new HashSet<PcodeBlockVertex>();
                    for (PcodeBlockVertex pd : dominatedBlock) {
                        if (pd == null)
                            break;
                        if (postDominanceTree.getPredecessors(pd) == null)
                            newDominatedBlock.add(this.stopCB);
                        else
                            newDominatedBlock.addAll(postDominanceTree.getPredecessors(pd));
                        PcodeBlockBasic block = pd.getCodeBlock();
                        Iterator<PcodeOp> ins_iter = block.getIterator();
                        while (ins_iter.hasNext()) {
                            PcodeOp pcode = ins_iter.next();
                            this.entryEdges.add(pcode.getSeqnum().getTarget());

                        }
                    }
                    if (newDominatedBlock.contains(this.stopCB) || newDominatedBlock.isEmpty()) {
                        break;
                    }
                    dominatedBlock = newDominatedBlock;
                }
            }

            public void addControlDepFromDominatedBlockToDominator(Address node, PcodeBlockVertex srcBB, PcodeBlockVertex desBB,
                                                                   GDirectedGraph<PcodeBlockVertex, GEdge<PcodeBlockVertex>> postDominanceTree,
                                                                   HashMap<Address, HashSet<Address>> graph) {
                Collection<PcodeBlockVertex> pdOfSrc = postDominanceTree.getPredecessors(srcBB);
                Collection<PcodeBlockVertex> dominatedBlock = new HashSet<PcodeBlockVertex>();
                dominatedBlock.add(desBB);
                PcodeBlockVertex nearestCommonDominator;
                // walk up along the Post Dominance Tree, start from desBB
                while (true) {
                    Collection<PcodeBlockVertex> newDominatedBlock = new HashSet<PcodeBlockVertex>();
                    for (PcodeBlockVertex pd : dominatedBlock) {
                        newDominatedBlock.addAll(postDominanceTree.getPredecessors(pd));
                        this.addControlDepFromNodeToBB(node, pd.getCodeBlock(), graph);
                    }
                    nearestCommonDominator = this.containsAny(pdOfSrc, newDominatedBlock);
                    if (nearestCommonDominator != null) {
                        break;
                    }
                    dominatedBlock = newDominatedBlock;
                }
                if (nearestCommonDominator.equals(srcBB)) {
                    this.addControlDepFromNodeToBB(node, srcBB.getCodeBlock(), graph);
                }
            }

            public void addControlDepFromNodeToBB(Address node, PcodeBlockBasic block,
                                                  HashMap<Address, HashSet<Address>> graph) {
                Iterator<PcodeOp> ins_iter = block.getIterator();
                if (!graph.containsKey(node)) {
                    graph.put(node, new HashSet<Address>());
                }
                HashSet<Address> control = graph.get(node);
                while (ins_iter.hasNext()) {
                    PcodeOp p = ins_iter.next();
                    control.add(p.getSeqnum().getTarget());

                }
            }

            public void DFSUtil(GDirectedGraph<PcodeBlockVertex, PcodeBlockBasicEdge> graph, PcodeBlockVertex vertex, HashSet<PcodeBlockVertex> visited) {
                visited.add(vertex);                         //mark the node as explored
                if (graph.getSuccessors(vertex) == null) {
                    return;
                }
                for (PcodeBlockVertex succ : graph.getSuccessors(vertex))  //iterate through the linked list and then propagate to the next few nodes
                {
                    if (!visited.contains(succ))                    //only propagate to next nodes which haven't been explored
                    {
                        DFSUtil(graph, succ, visited);
                    }
                }
            }

            protected GDirectedGraph<PcodeBlockVertex, PcodeBlockBasicEdge> createReverseCFG(ArrayList<PcodeBlockBasic> blocks)
                    throws CancelledException {
                GDirectedGraph<PcodeBlockVertex, PcodeBlockBasicEdge> graph = GraphFactory.createDirectedGraph();

                PcodeBlockBasic block = null;
                while (!blocks.isEmpty()) {
                    block = blocks.remove(0);
                    PcodeBlockVertex fromVertex = this.instanceMap.get(block);
                    if (fromVertex == null) {
                        fromVertex = new PcodeBlockVertex(block, block.toString());
                        this.instanceMap.put(block, fromVertex);
                        graph.addVertex(fromVertex);
                    }
                    this.addEdgesForDestinations(graph, fromVertex, block, blocks);
                }
                if (block != null && !graph.containsVertex(this.stopCB))
                    graph.addEdge(new PcodeBlockBasicEdge(this.stopCB, this.instanceMap.get(block)));

                HashSet<PcodeBlockVertex> visited = new HashSet<PcodeBlockVertex>();
                DFSUtil(graph, this.stopCB, visited);
                for (PcodeBlockVertex v : graph.getVertices()) {
                    if (!visited.contains(v)) {
                        graph.addEdge(new PcodeBlockBasicEdge(this.stopCB, v));
                    }
                }
                return graph;
            }

            private void addEdgesForDestinations(GDirectedGraph<PcodeBlockVertex, PcodeBlockBasicEdge> graph,
                                                 PcodeBlockVertex fromVertex, PcodeBlockBasic sourceBlock, ArrayList<PcodeBlockBasic> blocks)
                    throws CancelledException {
                boolean noDes = true;
                for (int i = 0; i < sourceBlock.getOutSize(); i++) {
                    PcodeBlockBasic targetBlock = (PcodeBlockBasic) sourceBlock.getOut(i);
                    if (targetBlock == null) {
                        continue;
                    }
//			Address start = targetBlock.getFirstStartAddress();
//			Symbol symbol = this.currentProgram.getSymbolTable().getPrimarySymbol(start);
//			if (symbol != null && !symbol.getName().startsWith("LAB_")) {
//				continue;
//			}
                    PcodeBlockVertex targetVertex = this.instanceMap.get(targetBlock);
                    if (targetVertex == null) {
                        targetVertex = new PcodeBlockVertex(targetBlock, targetBlock.toString());
                        this.instanceMap.put(targetBlock, targetVertex);
//				blocks.add(targetBlock);
                    }
                    if (!graph.containsVertex(targetVertex))
                        graph.addVertex(targetVertex);
                    if (targetVertex != fromVertex)
                        noDes = false;
                    if (graph.containsEdge(targetVertex, fromVertex)) {
                        continue;
                    }
                    graph.addEdge(new PcodeBlockBasicEdge(targetVertex, fromVertex));
                }
                if (noDes) {
                    graph.addEdge(new PcodeBlockBasicEdge(this.stopCB, fromVertex));
                }
            }
        }
    }


    class PcodeBlockBasicEdge extends DefaultGEdge<PcodeBlockVertex> {

        public PcodeBlockBasicEdge(PcodeBlockVertex start, PcodeBlockVertex end) {
            super(start, end);
            // TODO Auto-generated constructor stub
        }

    }

    class PcodeBlockVertex {
        private final PcodeBlockBasic codeBlock;
        private final String name;

        /**
         * Constructor.
         *
         * @param codeBlock the code block for this vertex
         */
        public PcodeBlockVertex(PcodeBlockBasic codeBlock, String name) {
            this.codeBlock = codeBlock;
            this.name = name;
        }

        /**
         * A constructor that allows for the creation of dummy nodes. This is useful in
         * graphs where multiple entry or exit points need to be parented by a single
         * vertex.
         *
         * @param name the name of this vertex
         */
        public PcodeBlockVertex(String name) {
            this.codeBlock = null;
            this.name = name;
        }

        public PcodeBlockBasic getCodeBlock() {
            return codeBlock;
        }

        public String getName() {
            return name;
        }
    }


}