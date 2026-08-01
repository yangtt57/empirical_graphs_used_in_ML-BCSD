package com.bai.graph;
import com.bai.util.GlobalState;
import generic.stl.Pair;
import ghidra.graph.DefaultGEdge;
import ghidra.program.model.data.StringDataType;
import ghidra.program.model.listing.Data;
import ghidra.program.model.listing.Function;
import ghidra.program.model.pcode.*;
import ghidra.program.model.symbol.RefType;
import ghidra.program.model.symbol.ReferenceManager;
import ghidra.program.model.symbol.Symbol;
import ghidra.service.graph.AttributedEdge;
import ghidra.service.graph.AttributedGraph;
import ghidra.service.graph.AttributedVertex;
import ghidra.util.graph.*;
import org.json.JSONException;
import org.json.JSONObject;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Iterator;

public class CFG extends GraphBasic{

    // CFG in inst level
    public class CFG_INST extends Graph_INST{
        private CfgDisplay displayer;

        public CFG_INST(HighFunction highFunction){
            super();
            func = highFunction.getFunction();
            hfunc = highFunction;
            buildGraph(hfunc);
        }

        public void buildGraph(HighFunction hfunc){
            ArrayList<PcodeBlockBasic> bbs = hfunc.getBasicBlocks();
            // bb can be empty
            for (PcodeBlockBasic bb: bbs){
                Iterator<PcodeOp> instIter = bb.getIterator();
                PcodeOp prev = null;
                while (instIter.hasNext()) {
                    PcodeOp inst = instIter.next();
                    nodes.add(inst);
                    if(prev != null){
                        addEdge(prev, inst);
                    }
                    prev = inst;
                }
                for (int i = 0; i < bb.getOutSize(); i++) {
                    PcodeBlockBasic bb_succ =  (PcodeBlockBasic) bb.getOut(i);
                    Iterator<PcodeOp> iter_succ = bb_succ.getIterator();
                    // bb can be empty
                    if(prev == null){break;}
                    if(iter_succ.hasNext()){
                        addEdge(prev, iter_succ.next());
                    }
                }
//                for(var edge:edges.keySet()){
//                    GlobalState.ghidraScript.print(edge.toString()+"\n");
//                }
            }
        }



        // dump to json
        public JSONObject dump() throws JSONException {
            GraphJson json = new GraphJson(hfunc);
            return json.dumpGraph_INST(nodes, edges);
        }

        // display cfg in ghidra
        public void display() throws Exception{
            displayer = new CfgDisplay(func, hfunc);
            displayer.display();
        }
        class CfgDisplay extends GraphDisplay {
            public CfgDisplay(Function func, HighFunction hfunc){
                super(func, hfunc);
            }
            @Override
            protected AttributedVertex createOpVertex(PcodeOpAST op) { // create node of pcode operation
                String name = op.toString();
                String id = getOpKey(op);
                AttributedVertex vert = graph.addVertex(id, name);
                vert.setAttribute(ICON_ATTRIBUTE, "Square");
                return vert;
            }
            public void buildAttrGraph(){
                for (PcodeOp op: nodes){
                    AttributedVertex o = displayer.createOpVertex( (PcodeOpAST) op);
                }
                for (PcodeOp from: edges.keySet()){
                    for(PcodeOp to: edges.get(from)){
                        AttributedEdge edge = createEdge(from, to);
                        //TODO true or false by trueout
                        if(from.getParent() == to.getParent()){
                            edge.setAttribute(COLOR_ATTRIBUTE, "Black");
                        }else{
                            edge.setAttribute(COLOR_ATTRIBUTE, "Red");
                        }
                    }
                }
            }
            public void display() throws Exception {
                buildAttrGraph();
//                for(var edge: graph.edgeSet()){
//                    GlobalState.ghidraScript.print(edge.toString()+"\n");
//                }
                displayGraph();
            }
        }

    }

    // TODO dump graph
    public class CFG_BB extends Graph_BB{
        public CFG_BB(HighFunction highFunction){
            super();
            func = highFunction.getFunction();
            hfunc = highFunction;
            buildGraph(hfunc);
        }
        public void buildGraph(HighFunction hfunc){
            ArrayList<PcodeBlockBasic> bbs = hfunc.getBasicBlocks();
            // bb can be empty
            for (PcodeBlockBasic bb: bbs){
                Iterator<PcodeOp> instIter = bb.getIterator();
                nodes.add(bb);
                for (int i = 0; i < bb.getOutSize(); i++) {
                    PcodeBlockBasic bb_succ =  (PcodeBlockBasic) bb.getOut(i);
                    if(bb_succ!=null){
                        addEdge(bb, bb_succ);
                    }
                }
            }
        }
        // dump to json
        public JSONObject dump() throws JSONException {
            GraphJson json = new GraphJson(hfunc);
            return json.dumpGraph_BB(nodes, edges);
        }
        // display cfg in ghidra
        private CFGDisplay displayer;
        public void display() throws Exception{
//            displayer = new CFGDisplay(func, hfunc);
//            displayer.display();
            JSONObject out = dump();
            System.out.println(out);
        }
        class CFGDisplay extends GraphDisplay {
            public CFGDisplay(Function func, HighFunction hfunc){
                super(func, hfunc);
            }
            protected AttributedVertex createOpVertex(PcodeBlockBasic bb) { // create node of pcode operation
//                StringBuilder name = new StringBuilder(bb.toString());
                StringBuilder name = new StringBuilder("bb@"+bb.getStart().toString());
//                Iterator<PcodeOp> instIter = bb.getIterator();
//                while (instIter.hasNext()) {
//                    PcodeOp inst = instIter.next();
//                    name.append(inst.toString()+" \n ");
//                }
                String id = getBBKey(bb);
                AttributedVertex vert = graph.addVertex(id, name.toString());
                vert.setAttribute(ICON_ATTRIBUTE, "Square");
                return vert;
            }
            protected AttributedVertex createExitVertex() { // create node of pcode operation
                String name = "exit";
                String id = "exit";
                AttributedVertex vert = graph.addVertex(id, name.toString());
                vert.setAttribute(ICON_ATTRIBUTE, "Circle");
                return vert;
            }
            public void buildAttrGraph(){
                for (PcodeBlockBasic op: nodes){
                    AttributedVertex o = displayer.createOpVertex(op);
                }
                AttributedVertex exit = createExitVertex();

                for (PcodeBlockBasic op: nodes){
                    AttributedVertex o = displayer.createOpVertex(op);
                    if(op.getOutSize()==0){
                        AttributedEdge exit_edge = createEdge(graph.getVertex(getBBKey(op)),exit);
                        exit_edge.setAttribute(COLOR_ATTRIBUTE, "Blue");
                    }
                    boolean self_loop = false;
                    for (int i = 0; i < op.getOutSize(); i++) {
                        PcodeBlockBasic to = (PcodeBlockBasic) op.getOut(i);
                        if(to == op) self_loop = true;
                    }
                    if(op.getOutSize()==1 && self_loop){ // give the dead loop an exit
                        AttributedEdge exit_edge = createEdge(graph.getVertex(getBBKey(op)),exit);
                        exit_edge.setAttribute(COLOR_ATTRIBUTE, "Blue");
                    }
                }

                for (PcodeBlockBasic from: edges.keySet()){
                    for(PcodeBlockBasic to: edges.get(from)){
                        AttributedEdge edge = createEdge(from, to);
                        if(from.getOutSize()>1){
                            if(to == from.getTrueOut()){
                                edge.setAttribute(COLOR_ATTRIBUTE, "Green");
                            } else if(to == from.getFalseOut()){
                                edge.setAttribute(COLOR_ATTRIBUTE, "Red");
                            } else {
                                edge.setAttribute(COLOR_ATTRIBUTE, "Purple");
                            }
                        } else {
                            edge.setAttribute(COLOR_ATTRIBUTE, "Black");
                        }
                    }
                }
            }
            public void display() throws Exception {
                buildAttrGraph();
                displayGraph();
            }
        }
    }
    public class LSFG extends Graph_BB {
        private HashMap<PcodeBlockBasic, HashSet<PcodeBlockBasic>> dataEdges = new HashMap<>();
        private void addDataEdges(PcodeBlockBasic from, PcodeBlockBasic to) {
            var target = dataEdges.getOrDefault(from, new HashSet<>());
            target.add(to);
            dataEdges.put(from, target);
        }
        public LSFG(HighFunction highFunction) {
            super();
            func = highFunction.getFunction();
            hfunc = highFunction;
            buildGraph(highFunction);
        }
        private void buildGraph(HighFunction highFunction) {
            ArrayList<PcodeBlockBasic> bbs = hfunc.getBasicBlocks();
            // bb can be empty
            for (PcodeBlockBasic bb: bbs){
                nodes.add(bb);
                for (int i = 0; i < bb.getOutSize(); i++) {
                    PcodeBlockBasic bb_succ =  (PcodeBlockBasic) bb.getOut(i);
                    if(bb_succ!=null) {
                        addEdge(bb, bb_succ);
                    }
                }
                var iter = bb.getIterator();
                while (iter.hasNext()) {
                    PcodeOp ins = iter.next();
                    for (Varnode in: ins.getInputs()) {
                        PcodeOp def = in.getDef();
                        if (def != null) {
                            PcodeBlockBasic defBB = def.getParent();
                            addDataEdges(defBB, bb);
                        }
                    }
                }
            }
        }
        // dump to json
        public JSONObject dump() throws JSONException {
            GraphJson json = new GraphJson(hfunc);
            return json.dumpGraph_LSFG(nodes, edges, dataEdges);
        }
        // display cfg in ghidra
        private CFGDisplay displayer;
        public void display() throws Exception{
            displayer = new CFGDisplay(func, hfunc);
            displayer.display();
            JSONObject out = dump();
            System.out.println(out);
        }
        class CFGDisplay extends GraphDisplay {
            public CFGDisplay(Function func, HighFunction hfunc){
                super(func, hfunc);
            }
            protected AttributedVertex createOpVertex(PcodeBlockBasic bb) { // create node of pcode operation
//                StringBuilder name = new StringBuilder(bb.toString());
                StringBuilder name = new StringBuilder("bb@"+bb.getStart().toString());
//                Iterator<PcodeOp> instIter = bb.getIterator();
//                while (instIter.hasNext()) {
//                    PcodeOp inst = instIter.next();
//                    name.append(inst.toString()+" \n ");
//                }
                String id = getBBKey(bb);
                AttributedVertex vert = graph.addVertex(id, name.toString());
                vert.setAttribute(ICON_ATTRIBUTE, "Square");
                return vert;
            }
            protected AttributedVertex createExitVertex() { // create node of pcode operation
                String name = "exit";
                String id = "exit";
                AttributedVertex vert = graph.addVertex(id, name.toString());
                vert.setAttribute(ICON_ATTRIBUTE, "Circle");
                return vert;
            }
            public void buildAttrGraph(){
                for (PcodeBlockBasic op: nodes){
                    AttributedVertex o = displayer.createOpVertex(op);
                }
                AttributedVertex exit = createExitVertex();

                for (PcodeBlockBasic op: nodes){
                    AttributedVertex o = displayer.createOpVertex(op);
                    if(op.getOutSize()==0){
                        AttributedEdge exit_edge = createEdge(graph.getVertex(getBBKey(op)),exit);
                        exit_edge.setAttribute(COLOR_ATTRIBUTE, "Blue");
                    }
                    boolean self_loop = false;
                    for (int i = 0; i < op.getOutSize(); i++) {
                        PcodeBlockBasic to = (PcodeBlockBasic) op.getOut(i);
                        if(to == op) self_loop = true;
                    }
                    if(op.getOutSize()==1 && self_loop){ // give the dead loop an exit
                        AttributedEdge exit_edge = createEdge(graph.getVertex(getBBKey(op)),exit);
                        exit_edge.setAttribute(COLOR_ATTRIBUTE, "Blue");
                    }
                }

                for (PcodeBlockBasic from: edges.keySet()){
                    for(PcodeBlockBasic to: edges.get(from)){
                        AttributedEdge edge = createEdge(from, to);
                        if(from.getOutSize()>1){
                            if(to == from.getTrueOut()){
                                edge.setAttribute(COLOR_ATTRIBUTE, "Green");
                            } else if(to == from.getFalseOut()){
                                edge.setAttribute(COLOR_ATTRIBUTE, "Red");
                            } else {
                                edge.setAttribute(COLOR_ATTRIBUTE, "Purple");
                            }
                        } else {
                            edge.setAttribute(COLOR_ATTRIBUTE, "Black");
                        }
                    }
                }
                for (PcodeBlockBasic from: dataEdges.keySet()){
                    for(PcodeBlockBasic to: dataEdges.get(from)){
                        AttributedEdge edge = createEdge(from, to);
                        edge.setAttribute(COLOR_ATTRIBUTE, "Blue");
                    }
                }
            }
            public void display() throws Exception {
                buildAttrGraph();
                displayGraph();
            }
        }
    }

    public class BDG extends Graph_BB {
        HashSet<String> strNodes = new HashSet<>();
        HashSet<String> calledNodes = new HashSet<>();
        HashMap<PcodeBlockBasic, HashSet<String>> edge_bb_str = new HashMap<>();
        HashMap<PcodeBlockBasic, HashSet<String>> edge_bb_call = new HashMap<>();
        ReferenceManager referenceManager;
        private void addEdgeBBStr(PcodeBlockBasic from, String to) {
            HashSet<String> target = edge_bb_str.getOrDefault(from, new HashSet<>());
            target.add(to);
            edge_bb_str.put(from, target);
        }
        private void addEdgeBBCall(PcodeBlockBasic from, String to) {
            HashSet<String> target = edge_bb_str.getOrDefault(from, new HashSet<>());
            target.add(to);
            edge_bb_str.put(from, target);
        }

        public BDG(HighFunction highFunction) {
            super();
            func = highFunction.getFunction();
            hfunc = highFunction;
            referenceManager = GlobalState.currentProgram.getReferenceManager();
            buildGraph(highFunction);
        }
        private void buildGraph(HighFunction highFunction) {
            ArrayList<PcodeBlockBasic> bbs = hfunc.getBasicBlocks();
            var body = func.getBody();
            // bb can be empty
            for (PcodeBlockBasic bb: bbs){
                nodes.add(bb);
                for (int i = 0; i < bb.getOutSize(); i++) {
                    PcodeBlockBasic bb_succ =  (PcodeBlockBasic) bb.getOut(i);
                    if(bb_succ!=null) {
                        addEdge(bb, bb_succ);
                    }
                }
                var instr = GlobalState.flatAPI.getInstructionAt(bb.getStart());
                if (instr == null) {
                    continue;
                }
                while (instr.getMinAddress().compareTo(bb.getStop()) < 0) {
                    var refs = referenceManager.getReferencesFrom(instr.getAddress());
                    for (var ref: refs) {
//                        System.out.println(bb + "   " + ref);
                        if (ref.getReferenceType().equals(RefType.DATA)) {
                            Data data = GlobalState.flatAPI.getDataAt(ref.getToAddress());
                            if (data != null && (data.getDataType() instanceof StringDataType)) {
                                strNodes.add(data.getValue().toString());
                                addEdgeBBStr(bb, data.getValue().toString());
                            }
                        } else if (ref.getReferenceType().equals(RefType.EXTERNAL_REF) || ref.getReferenceType().equals(RefType.UNCONDITIONAL_CALL) ||
                                ref.getReferenceType().equals(RefType.INDIRECTION)) {
                            Symbol symbol = GlobalState.flatAPI.getSymbolAt(ref.getToAddress());
                            if (symbol != null) {
                                calledNodes.add(symbol.getName());
                                addEdgeBBCall(bb, symbol.getName());
                            }
                        }
                    }
                    instr = instr.getNext();
                }
            }
        }
        // dump to json
        public JSONObject dump() throws JSONException {
            GraphJson json = new GraphJson(hfunc);
            return json.dumpGraph_BDG(nodes, strNodes, calledNodes, edges, edge_bb_str, edge_bb_call);
        }
        // display cfg in ghidra
        private CFGDisplay displayer;
        public void display() throws Exception{
            displayer = new CFGDisplay(func, hfunc);
            displayer.display();
            JSONObject out = dump();
            System.out.println(out);
        }
        class CFGDisplay extends GraphDisplay {
            public CFGDisplay(Function func, HighFunction hfunc){
                super(func, hfunc);
            }
            protected AttributedVertex createOpVertex(PcodeBlockBasic bb) { // create node of pcode operation
//                StringBuilder name = new StringBuilder(bb.toString());
                StringBuilder name = new StringBuilder("bb@"+bb.getStart().toString());
//                Iterator<PcodeOp> instIter = bb.getIterator();
//                while (instIter.hasNext()) {
//                    PcodeOp inst = instIter.next();
//                    name.append(inst.toString()+" \n ");
//                }
                String id = getBBKey(bb);
                AttributedVertex vert = graph.addVertex(id, name.toString());
                vert.setAttribute(ICON_ATTRIBUTE, "Square");
                return vert;
            }
            protected AttributedVertex createExitVertex() { // create node of pcode operation
                String name = "exit";
                String id = "exit";
                AttributedVertex vert = graph.addVertex(id, name.toString());
                vert.setAttribute(ICON_ATTRIBUTE, "Circle");
                return vert;
            }
            protected AttributedVertex createStrVertex(String in) {
                int hash = in.hashCode();
                String name = in;

                String id = String.valueOf(hash);
                AttributedVertex vert = graph.addVertex(id, name);
                vert.setAttribute(ICON_ATTRIBUTE, "Triangle");
                return  vert;
            }
            public void buildAttrGraph(){
                for (PcodeBlockBasic op: nodes){
                    AttributedVertex o = displayer.createOpVertex(op);
                }
                for (String str: strNodes) {
                    AttributedVertex o = displayer.createStrVertex(str);
                }
                for (String str: calledNodes) {
                    AttributedVertex o = displayer.createStrVertex(str);
                }
                AttributedVertex exit = createExitVertex();

                for (PcodeBlockBasic op: nodes){
                    AttributedVertex o = displayer.createOpVertex(op);
                    if(op.getOutSize()==0){
                        AttributedEdge exit_edge = createEdge(graph.getVertex(getBBKey(op)),exit);
                        exit_edge.setAttribute(COLOR_ATTRIBUTE, "Blue");
                    }
                    boolean self_loop = false;
                    for (int i = 0; i < op.getOutSize(); i++) {
                        PcodeBlockBasic to = (PcodeBlockBasic) op.getOut(i);
                        if(to == op) self_loop = true;
                    }
                    if(op.getOutSize()==1 && self_loop){ // give the dead loop an exit
                        AttributedEdge exit_edge = createEdge(graph.getVertex(getBBKey(op)),exit);
                        exit_edge.setAttribute(COLOR_ATTRIBUTE, "Blue");
                    }
                }

                for (PcodeBlockBasic from: edges.keySet()){
                    for(PcodeBlockBasic to: edges.get(from)){
                        AttributedEdge edge = createEdge(from, to);
                        if(from.getOutSize()>1){
                            if(to == from.getTrueOut()){
                                edge.setAttribute(COLOR_ATTRIBUTE, "Green");
                            } else if(to == from.getFalseOut()){
                                edge.setAttribute(COLOR_ATTRIBUTE, "Red");
                            } else {
                                edge.setAttribute(COLOR_ATTRIBUTE, "Purple");
                            }
                        } else {
                            edge.setAttribute(COLOR_ATTRIBUTE, "Black");
                        }
                    }
                }

                for (PcodeBlockBasic from: edge_bb_str.keySet()){
                    for(String to: edge_bb_str.get(from)){
                        AttributedEdge edge = createEdge(from, to);
                        edge.setAttribute(COLOR_ATTRIBUTE, "Purple");
                    }
                }
                for (PcodeBlockBasic from: edge_bb_call.keySet()){
                    for(String to: edge_bb_call.get(from)){
                        AttributedEdge edge = createEdge(from, to);
                        edge.setAttribute(COLOR_ATTRIBUTE, "Blue");
                    }
                }
            }
            public void display() throws Exception {
                buildAttrGraph();
                displayGraph();
            }
        }
    }
}