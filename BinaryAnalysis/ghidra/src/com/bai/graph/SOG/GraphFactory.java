package com.bai.graph.SOG;


import java.io.IOException;
import java.util.*;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import com.bai.graph.SOG.helper.AnalysisHelper;
import com.bai.graph.SOG.SOGOp.ConstantLong;
import com.bai.graph.SOG.SOGOp.MemorySpace;
import com.bai.graph.SOG.SOGOp.Store;
import com.bai.graph.SOG.analysis.DAGGraph;
import com.bai.graph.SOG.analysis.DAGNode;
import com.bai.graph.SOG.utils.ColoredPrint;

import ghidra.app.cmd.disassemble.DisassembleCommand;
import ghidra.app.cmd.function.CreateFunctionCmd;
import ghidra.app.decompiler.DecompInterface;
import ghidra.app.decompiler.DecompileOptions;
import ghidra.app.decompiler.DecompileResults;
import ghidra.app.decompiler.DecompiledFunction;
import ghidra.app.util.pcodeInject.ConstantPoolJava;
import ghidra.program.model.address.Address;
import ghidra.program.model.address.AddressFactory;
import ghidra.program.model.address.AddressSet;
import ghidra.program.model.address.AddressSetView;
import ghidra.program.model.address.AddressSpace;
import ghidra.program.model.address.GenericAddressSpace;
import ghidra.program.model.data.DataType;
import ghidra.program.model.data.DataTypeManager;
import ghidra.program.model.lang.PrototypeModel;
import ghidra.program.model.lang.Register;
import ghidra.program.model.listing.DataIterator;
import ghidra.program.model.listing.Data;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.Instruction;
import ghidra.program.model.listing.Parameter;
import ghidra.program.model.listing.Program;
import ghidra.program.model.pcode.HighFunction;
import ghidra.program.model.pcode.PcodeBlockBasic;
import ghidra.program.model.pcode.PcodeOp;
import ghidra.program.model.pcode.SequenceNumber;
import ghidra.program.model.pcode.Varnode;
import ghidra.program.model.symbol.SourceType;
import ghidra.util.task.TaskMonitor;

public class GraphFactory {
    static int nDefaultArgs = 4;
    static AddressSpace storeSpace = new GenericAddressSpace(
            "STORE", 32, AddressSpace.TYPE_UNIQUE, 0x328);

    AddressSpace newUniqueSpace = new GenericAddressSpace(
            "NewUnique", 32, AddressSpace.TYPE_UNIQUE, 0x329);
    Program program;
    boolean isJava;
    ConstantPoolJava cPoolJava;
    AddressSpace constantSpace;
    AddressSpace stackBaseSpace;
    AddressSpace defaultSpace;
    long uniqueOffset = 0;
    Map<Long, String> knownStrings;

    Varnode[] possibleReturnVarnodes;
    Varnode[] possibleCallArgVarnodes;

    /// When inserting RETURN op (e.g. handling tail call), use this as the return
    /// address.
    Varnode defaultReturnAddress;
    // Varnode defaultMemoryVarnode;

    Varnode stackPointer;

    public GraphFactory(Program program, boolean isJava) {
        this.program = program;
        this.isJava = isJava;
        this.knownStrings = new HashMap<Long, String>();
        constantSpace = program.getAddressFactory().getConstantSpace();

        PrototypeModel defaultCC = program.getCompilerSpec().getDefaultCallingConvention();

        Register spReg = program.getCompilerSpec().getStackPointer();
        stackPointer = new Varnode(spReg.getAddress(), spReg.getNumBytes());
        stackBaseSpace = program.getCompilerSpec().getStackBaseSpace();
        defaultSpace = program.getAddressFactory().getDefaultAddressSpace();
        // defaultMemoryVarnode = new
        // Varnode(storeSpace.getAddress(defaultSpace.getSpaceID()), 1);

//        if (isJava) {
//            getJavaConstantPool();
//            return;
//        }

        /// Collect string constants.
        findAllStrAddrs();

        /// Determine default varnodes where call args are placed.
        List<Varnode> possibleCallArgList = new ArrayList<>();
        for (var storage : defaultCC.getPotentialInputRegisterStorage(program))
            possibleCallArgList.addAll(Arrays.asList(storage.getVarnodes()));
        long stackOffset = defaultCC.getStackParameterOffset();
        int pointerSize = program.getDefaultPointerSize();
        AddressSpace stkAddrSpace = program.getAddressFactory().getStackSpace();
        for (int i = 0; i < nDefaultArgs - possibleCallArgList.size(); i++)
            possibleCallArgList.add(new Varnode(stkAddrSpace.getAddress(stackOffset), pointerSize));
        possibleCallArgVarnodes = possibleCallArgList.toArray(new Varnode[0]);

        /// Need customized ghidra build to provide `getPotentialOutputRegisterStorage`
        /// api.
        List<Varnode> possibleReturnValueList = new ArrayList<>();
//        for (var storage : defaultCC.getPotentialInputRegisterStorage(program))
//            possibleReturnValueList.addAll(Arrays.asList(storage.getVarnodes()));
        possibleReturnVarnodes = possibleReturnValueList.toArray(new Varnode[0]);
        if (possibleReturnVarnodes.length == 0) {
            /// Determine default varnodes where return values are placed.
            DataTypeManager dtmanager = program.getDataTypeManager();
            DataType undefinedPtr = dtmanager.getPointer(dtmanager.getDataType(0));
            possibleReturnVarnodes = defaultCC.getReturnLocation(undefinedPtr, program).getVarnodes();
        }

        /// Determine default varnodes where return address is placed.
        Varnode[] returnAddresses = defaultCC.getReturnAddress();
        System.out.println(returnAddresses.length);
        for (var ra : returnAddresses) {
            System.out.println(ra);
        }
        if (returnAddresses.length >= 1) {
            assert returnAddresses.length == 1; // Assert for debug.
            defaultReturnAddress = returnAddresses[0];
        } else {
            String languageId = program.getLanguageID().getIdAsString();
            String returnAddrName = null;

            if (languageId.startsWith("MIPS")) {
                returnAddrName = "ra";
            } else if (languageId.startsWith("AARCH64")) {
                returnAddrName = "x30"; // lr
            } else if (languageId.startsWith("ARM")) {
                returnAddrName = "lr";
            } else if (languageId.startsWith("x86:LE:32")) {
                // x86 (32-bit)
                returnAddrName = "EIP";
            } else if (languageId.startsWith("x86:LE:64")) {
                // x86_64 (64-bit)
                returnAddrName = "RIP";
            }
            assert returnAddrName != null;
            Register retReg = program.getLanguage().getRegister(returnAddrName);
            defaultReturnAddress = new Varnode(retReg.getAddress(), retReg.getNumBytes());
        }
    }


    private void findAllStrAddrs() {
        DataIterator dataIter = program.getListing().getData(true);
        // for (var block: program.getMemory().getBlocks()) {
        //     ColoredPrint.Print(block.getName()+ " | " + block.getStart().toString() + " | " + block.getEnd().toString() + "\n");
        // }
        // ColoredPrint.Print("===========================\n");
        while(dataIter.hasNext()) {
            Data dataItem = dataIter.next();
            String typeAbbr = dataItem.getDataType().getDefaultAbbreviatedLabelPrefix();
            Long offset = dataItem.getAddress().getOffset();
            Boolean inDefaultSpace = dataItem.getAddress().getAddressSpace().getSpaceID() == defaultSpace.getSpaceID();
            // TODO maybe handle all pointers into the strings.
            // int size = dataItem.getLength();
            if(inDefaultSpace && typeAbbr != null && typeAbbr.equals("s")) {
                String repr = dataItem.getDefaultValueRepresentation();
                int size = repr.length();
                if (size >= 4 && repr.startsWith("u8")) {
                    repr = repr.substring(2);
                    size -= 2;
                }
                if (size > 2 && repr.charAt(0) == '"' && repr.charAt(size-1) == '"')
                    repr = repr.substring(1, size - 1);
                // ColoredPrint.Print("addr: 0x" + Long.toString(offset, 16) + " | repr: " + repr + "\n");
                this.knownStrings.put(offset, repr);
            }
        }
    }

    public void clearState() {
        uniqueOffset = 0;
    }

    public Varnode[] getPossibleReturnVarnodes() {
        return possibleReturnVarnodes;
    }

    public Varnode[] getPossibleCallArgVarnodes() {
        return possibleCallArgVarnodes;
    }

    public Function getFunctionAt(Address address) {
        return program.getFunctionManager().getFunctionAt(address);
    }

    public static AddressSpace getStoreSpace() {
        return storeSpace;
    }

    public AddressSpace getUniqueSpace() {
        return newUniqueSpace;
    }

    public Varnode newUnique(int size) {
        Varnode res = new Varnode(newUniqueSpace.getAddress(uniqueOffset), size);
        uniqueOffset += size;
        return res;
    }

    /// Store is the output of STORE op, representing a memory snapshot.
    public Varnode newStore(int spaceId) {
        Address addr = storeSpace.getAddress(spaceId);
        return new Varnode(addr, 0);
    }

    public Varnode newConstant(long value) {
        return newConstant(value, program.getDefaultPointerSize());
    }

    public Varnode newConstant(long value, int size) {
        return new Varnode(constantSpace.getAddress(value), size);
    }

    public Varnode newStackStore() {
        int spaceId = program.getAddressFactory().getStackSpace().getSpaceID();
        return newStore(spaceId);
    }

    public Address getAddressInDefaultSpace(long offset) {
        return defaultSpace.getAddress(offset);
    }

    public PcodeOp newNop(Address address) {
        Varnode inout = newUnique(program.getDefaultPointerSize());
        return new PcodeOp(address, 0, PcodeOp.COPY, new Varnode[] { inout }, inout);
    }


    public CFGFunction constructCfgFromHighFunction(HighFunction hfunc) {
        Function function = hfunc.getFunction();
        Address startEa = function.getEntryPoint();

        HashMap<SequenceNumber, CFGBlock> blockMap = new HashMap<>();
        CFGFunctionBuilder builder = new CFGFunctionBuilder(startEa, function);

        // Get basic blocks from HighFunction
        ArrayList<PcodeBlockBasic> pCodeBBs = hfunc.getBasicBlocks();

        // Step 1: Create CFGBlock and fill Pcode ops
        for (var bb : pCodeBBs) {
            SequenceNumber start = CFGBlock.getPcodeBlockStart(bb);
            CFGBlock cfgBlock = new CFGBlock(start, 10);
            builder.append(cfgBlock);
            blockMap.put(start, cfgBlock);

            // Iterate over all Pcode ops in the basic block
            var pcodeIter = bb.getIterator();
            while (pcodeIter.hasNext()) {
                adaptOp(pcodeIter.next(), cfgBlock, function, true);
            }
        }

        // Step 2: Build control-flow links
        for (var bb : pCodeBBs) {
            SequenceNumber start = CFGBlock.getPcodeBlockStart(bb);
            CFGBlock frbl = blockMap.get(start);
            frbl.initFlowFromPcodeBlock(blockMap, bb);
        }

        // Step 3: Fix CFG structure
        builder.fixMultipleHeads();
        builder.fixNoReturn();
        builder.resolveTailBranches(this);

        // Determine Pcode level
        int pcodeLevel = 2; // HighFunction is usually at normalize level

        return builder.finalizeFuncion(pcodeLevel, hfunc);
    }




    public SOG constructSOG(CFGFunction cfgFunction) {
        SOGNode.clearIdCount();
        SOGBuilder builder = new SOGBuilder(cfgFunction, this);
        return builder.build();
    }
    public SOG constructSOGFromHighFunction(HighFunction hfunc) {
        CFGFunction cfgFunction = constructCfgFromHighFunction(hfunc);
        return constructSOG(cfgFunction);
    }
    private Varnode getDefinedVarnode(SOGNode soNNode) {
        Varnode definedNode = soNNode.definedNode;
        if (definedNode != null)
            return definedNode;
        int opc = soNNode.opcode();
        if (opc == -2) {
            ConstantLong longOp = (ConstantLong) soNNode.op();
            soNNode.definedNode = new Varnode(
                    constantSpace.getAddress(longOp.constant), longOp.size);
        } else if (opc == -4) {
            MemorySpace space = (MemorySpace) soNNode.op();
            soNNode.definedNode = new Varnode(storeSpace.getAddress(space.id), 0);
        } else if (opc == -7) {
            Store store = (Store) soNNode.op();
            Address a = program.getAddressFactory().getStackSpace().getAddress(store.id);
            soNNode.definedNode = new Varnode(a, store.size);
        }
        return soNNode.definedNode;
    }

    /// TODO Fix definedNode for some cases.
    private PcodeOp generatPcodeOpFromSOGNode(SOGNode soNNode) {
        int opc = soNNode.opcode();
        if (opc <= 0 || opc >= PcodeOp.PCODE_MAX)
            return null;
        List<Varnode> inputs = new ArrayList<>();
        for (var use : soNNode.getDataUses()) {
            var out = getDefinedVarnode(use);
            inputs.add(out);
        }
        Varnode definedNode = getDefinedVarnode(soNNode);
        return new PcodeOp(null, opc, inputs.toArray(new Varnode[0]), definedNode);
    }


    public <T extends DAGNode<T>> JSONObject dumpGraph(DAGGraph<T> graph, int verb_level) throws JSONException {
        JSONObject funcOut = new JSONObject();
        ArrayList<Integer> nodes = new ArrayList<Integer>();
        ArrayList<Integer[]> edges = new ArrayList<Integer[]>();
        JSONObject nodesVerb = new JSONObject();
        Stack<T> worklist = new Stack<>();
        Set<T> nodeSet = new HashSet<>();
        worklist.addAll(graph.workroots());
        nodeSet.addAll(worklist);
        while (!worklist.isEmpty()) {
            T node = worklist.pop();
            nodes.add(node.id());
            int slot = 0;
            for (T succ : node.getSuccessors()) {
                edges.add(new Integer[] { node.id(), succ.id(), node.getEdgeType(slot++) });
                if (!nodeSet.contains(succ)) {
                    worklist.push(succ);
                    nodeSet.add(succ);
                }
            }
            String[] nodeMnems = node.getFeatureStrs(verb_level);
            nodesVerb.put(String.format("%d", node.id()), nodeMnems);
        }
        /// It's unlikely that a selected function is so small...
        // assert nodes.size() >= 5;
        funcOut.put("nodes", nodes);
        funcOut.put("edges", edges);
        funcOut.put("nverbs", nodesVerb);
        return funcOut;
    }

    public String debugCfgFunction(CFGFunction cfgFunction) {
        String result = String.format("[=] fva: 0x%x\n", cfgFunction.getAddress().getOffset());
        for (CFGBlock bl : cfgFunction.getBlocks()) {
            result += String.format("ID: %d. ADDR: 0x%x\n", bl.id(), bl.getAddress().getOffset());
            result += "Preds: ";
            for (CFGBlock pred : bl.getPredecessors())
                result += String.format("%d, ", pred.id());
            result += "\nSuccs: ";
            for (CFGBlock succ : bl.getSuccessors())
                result += String.format("%d, ", succ.id());
            result += "\n";
            for (PcodeOp op : bl.getPcodeOps()) {
                result += String.format("%s:\t%s\n", op.getSeqnum().toString(), op.toString());
            }
            result += "\n";
        }
        return result;
    }

    Varnode[] getReturnVarnodes(Function function) {
        if (function == null || function.getReturn() == null)
            return new Varnode[0];
        Parameter outParam = function.getReturn();
        return outParam.getVariableStorage().getVarnodes();
    }

    /// TODO Maybe allow varnodes that have intersection.
    Varnode newProjsToDisjointVarnodes(Varnode[] outnodes, SequenceNumber seqnum, CFGBlock bl) {
        if (outnodes.length == 0)
            return null;
        if (outnodes.length == 1)
            return outnodes[0];
        int allSize = 0, offset = 0;
        /// New UNIQUE that represents the tuple of all these varnodes
        for (var varnode : possibleReturnVarnodes) {
            allSize += varnode.getSize();
        }
        Varnode retVarnode = newUnique(allSize);
        /// Project this unique by SUBPIECE-s
        for (var varnode : possibleReturnVarnodes) {
            PcodeOp subPiece = new PcodeOp(seqnum, PcodeOp.SUBPIECE, 2, varnode);
            Varnode constantNode = newConstant(offset);
            subPiece.setInput(retVarnode, 0);
            subPiece.setInput(constantNode, 1);
            bl.append(subPiece);
            offset += varnode.getSize();
        }
        return retVarnode;
    }

    /// Data uses of stack / memory storage should be loadded first.
    Varnode adaptVarnode(Varnode varnode, SequenceNumber seqnum, CFGBlock bl) {
        Address addr = varnode.getAddress();
        if (addr.isMemoryAddress()) {
            /// New Load PcodeOp
            Varnode space = newStore(varnode.getSpace());
            Varnode ptr = newConstant(varnode.getOffset(), varnode.getSize());
            Varnode out = newUnique(varnode.getSize());
            bl.append(new PcodeOp(seqnum, PcodeOp.LOAD, new Varnode[] { space, ptr }, out));
            varnode = out;
        } else if (addr.isStackAddress()) {
            Varnode space = newStore(stackBaseSpace.getSpaceID());
            Varnode ptr, out = newUnique(varnode.getSize());
            if (varnode.getOffset() != 0) {
                Varnode offset = newConstant(varnode.getOffset(), stackPointer.getSize());
                ptr = newUnique(stackPointer.getSize());
                bl.append(new PcodeOp(seqnum, PcodeOp.INT_ADD, new Varnode[] { stackPointer, offset }, ptr));
            } else {
                ptr = stackPointer;
            }
            bl.append(new PcodeOp(seqnum, PcodeOp.LOAD, new Varnode[] { space, ptr }, out));
            varnode = out;
        }
        return varnode;
    }

    void adaptCall(PcodeOp callOp, CFGBlock bl) {
        SequenceNumber seqnum = callOp.getSeqnum();
        int opc = callOp.getOpcode();
        /// Identify call args first by decompiled parameters.
        boolean succ = false;
        List<Varnode> args = new ArrayList<>(4);
        Varnode[] outNodes = null;
        _1_linkByCalleeParams: if (opc == PcodeOp.CALL) {
            var callee = getFunctionAt(callOp.getInput(0).getAddress());
            if (callee == null)
                break _1_linkByCalleeParams;
            var parameters = callee.getParameters();
            if (parameters == null)
                break _1_linkByCalleeParams;
            succ = true;
            for (var param : parameters) {
                for (Varnode varnode : param.getVariableStorage().getVarnodes()) {
                    args.add(adaptVarnode(varnode, seqnum, bl));
                }
            }
            if (callee.getReturn() != null)
                outNodes = callee.getReturn().getVariableStorage().getVarnodes();
        }
        if (!succ) {
            /// Identify call args then by the default calling convension.
            for (var varnode : getPossibleCallArgVarnodes()) {
                args.add(adaptVarnode(varnode, seqnum, bl));
            }
        }
        if (outNodes == null)
            outNodes = possibleReturnVarnodes;
        for (int idx = args.size() - 1; idx >= 0; idx--) {
            callOp.setInput(args.get(idx), idx + 1);
        }
        bl.append(callOp);
        callOp.setOutput(newProjsToDisjointVarnodes(outNodes, seqnum, bl));
    }

    void adaptReturn(PcodeOp op, CFGBlock bl, Function function) {
        SequenceNumber seqnum = op.getSeqnum();
        int orgNumInputs = op.getNumInputs();
        if (orgNumInputs >= 2) {
            bl.append(op);
            return;
        }
        if (orgNumInputs == 0)  // Set first argument as the returning address.
            op.setInput(adaptVarnode(defaultReturnAddress, seqnum, bl), 0);
        Varnode[] outNodes;
        if (function != null && function.getReturn() != null) {
            /// Get possible return nodes by decompiled parameters.
            outNodes = function.getReturn().getVariableStorage().getVarnodes();
        } else {
            /// Get possible return nodes by the calling convension.
            outNodes = getPossibleReturnVarnodes();
        }
        for (int i = outNodes.length - 1; i >= 0; i--) {
            op.setInput(adaptVarnode(outNodes[i], seqnum, bl), i + 1);
        }
        if (outNodes.length == 0) {
            /// Void return.
            op.setInput(newConstant(0), 1);
        }
        bl.append(op);
    }

    void adaptOp(PcodeOp op, CFGBlock bl, Function function) {
        adaptOp(op, bl, function, false);
    }

    void adaptOp(PcodeOp op, CFGBlock bl, Function function, Boolean mode_opt) {
        /// new PcodeOp-s can be added here, but its seqnum should be set to null.
        int opc = op.getOpcode();
        if (opc == PcodeOp.STORE || opc == PcodeOp.LOAD) {
            /// Replace the address space of the space ID constants
            Varnode space = op.getInput(0);
            Varnode store = newStore((int) space.getOffset());
            op.setInput(store, 0);
            // if (opc == PcodeOp.STORE)
            //     op.setOutput(store);
            bl.append(op);
        } else if (!isJava && !mode_opt && SOGOp.isCall(opc)) {
            // Call arguments should have been set in the optimized mode.
            adaptCall(op, bl);
        } else if (opc == PcodeOp.RETURN) {
            adaptReturn(op, bl, function);
        } else {
            bl.append(op);
        }
    }

    private DecompInterface setUpDecompiler(String simplificationStyle) {
        DecompInterface decompInterface = new DecompInterface();

        DecompileOptions options;
        options = new DecompileOptions();

        long suggestedMaxInsts = options.getMaxInstructions(); // 100000
        options.setMaxInstructions(Integer.MAX_VALUE);
        ColoredPrint.info("Changing max_instructions from 0x%x to 0x%x. ", suggestedMaxInsts, Integer.MAX_VALUE);

        decompInterface.setOptions(options);

        decompInterface.toggleCCode(false);
        decompInterface.toggleSyntaxTree(true);
        decompInterface.setSimplificationStyle(simplificationStyle);
        if (!decompInterface.openProgram(program)) {
            System.out.printf("Decompiler error: %s\n", decompInterface.getLastMessage());
        }
        return decompInterface;
    }

    private HighFunction checkedGetHFuncContaining(AddressSetView body, DecompInterface decompInterface) {
        Address startEa = body.getMinAddress();
        Address endEa = body.getMaxAddress();
        Function func = program.getFunctionManager().getFunctionAt(startEa);

        /// Check failed (1): Try disasmbling and re-create the function.
        if (func == null || !body.subtract(func.getBody()).isEmpty()) {
            /// Create function if not valid.
            int txId = program.startTransaction("CreateFunction");
            AddressSetView toBeDecompiled = body;
            while (true) {
                DisassembleCommand cmd = new DisassembleCommand(toBeDecompiled, toBeDecompiled,
                        false);
                cmd.applyTo(program, TaskMonitor.DUMMY);
                AddressSetView decompiled = cmd.getDisassembledAddressSet();
                toBeDecompiled = toBeDecompiled.subtract(decompiled);
                if (toBeDecompiled.isEmpty() || decompiled.isEmpty())
                    break;
            }
            CreateFunctionCmd fcmd = new CreateFunctionCmd(null, startEa, body, SourceType.DEFAULT, false, true);
            fcmd.applyTo(program, TaskMonitor.DUMMY);
            func = program.getListing().getFunctionAt(startEa);
            program.endTransaction(txId, true);

            if (func == null) {
                ColoredPrint.error(
                        "Create function failed (start: %x, end: %x) ",
                        startEa.getOffset(), endEa.getOffset());
                return null;
            }
        }

        /// Decompile first, decompling may fix some previous wrong analysis.
        /// decompInterface.getOptions().getDefaultTimeout() == 30
        // Linearly with the number of instructions
        int decompilingTimeSecs = Integer.max((int) body.getNumAddresses() / 100, 30);
        DecompileResults dresult = decompInterface
                .decompileFunction(func, decompilingTimeSecs, TaskMonitor.DUMMY);
        HighFunction hfunc = dresult.getHighFunction();

        if (hfunc == null) {
            ColoredPrint.error(
                    "Decompile function failed! Function (start: %x, end: %x, body: %s)",
                    startEa.getOffset(), endEa.getOffset(), func.getBody());
            ColoredPrint.error(dresult.getErrorMessage());
            return null;
        }
        return hfunc;
    }

    public HighFunction checkedGetHFuncAt(Address startEa, DecompInterface decompInterface) {
        Function func = program.getFunctionManager().getFunctionAt(startEa);
        int trys = 0;

        /// Check failed (1): Try disasmbling and re-create the function.
        while (func == null) {
            /// Create function if not valid.
            int txId = program.startTransaction("CreateFunction");
            AddressSetView toBeDecompiled = program.getAddressFactory()
                    .getAddressSet(startEa, startEa.addWrap(1));
            DisassembleCommand cmd = new DisassembleCommand(toBeDecompiled, null,
                    true);
            cmd.applyTo(program, TaskMonitor.DUMMY);
            cmd.getDisassembledAddressSet();
            CreateFunctionCmd fcmd = new CreateFunctionCmd(null, startEa, null, SourceType.DEFAULT, false, true);
            fcmd.applyTo(program, TaskMonitor.DUMMY);
            func = program.getListing().getFunctionAt(startEa);
            program.endTransaction(txId, true);
            if (func != null)
                break;
            trys += 1;
            startEa = startEa.addWrap(1);
            if (trys > 4)
                break;
        }

        if (func == null) {
            ColoredPrint.error(
                    "Create function failed (start: %x) ", startEa.getOffset());
            return null;
        }

        /// Decompile first, decompling may fix some previous wrong analysis.
        int decompilingTimeSecs = 600;
        DecompileResults dresult = decompInterface
                .decompileFunction(func, decompilingTimeSecs, TaskMonitor.DUMMY);
        HighFunction hfunc = dresult.getHighFunction();

        if (hfunc == null) {
            ColoredPrint.error(
                    "Decompile function failed! Function (start: %x, body: %s)",
                    startEa.getOffset(), func.getBody());
            ColoredPrint.error(dresult.getErrorMessage());
            return null;
        }
        return hfunc;
    }

    public String checkedGetCCodeAt(Address startEa, DecompInterface decompInterface) {
        Function func = program.getFunctionManager().getFunctionAt(startEa);
        int trys = 0;

        /// Check failed (1): Try disasmbling and re-create the function.
        while (func == null) {
            /// Create function if not valid.
            int txId = program.startTransaction("CreateFunction");
            AddressSetView toBeDecompiled = program.getAddressFactory()
                    .getAddressSet(startEa, startEa.addWrap(1));
            DisassembleCommand cmd = new DisassembleCommand(toBeDecompiled, null,
                    true);
            cmd.applyTo(program, TaskMonitor.DUMMY);
            cmd.getDisassembledAddressSet();
            CreateFunctionCmd fcmd = new CreateFunctionCmd(null, startEa, null, SourceType.DEFAULT, false, true);
            fcmd.applyTo(program, TaskMonitor.DUMMY);
            func = program.getListing().getFunctionAt(startEa);
            program.endTransaction(txId, true);
            if (func != null)
                break;
            trys += 1;
            startEa = startEa.addWrap(1);
            if (trys > 4)
                break;
        }

        if (func == null) {
            ColoredPrint.error(
                    "Create function failed (start: %x) ", startEa.getOffset());
            return null;
        }

        /// Decompile first, decompling may fix some previous wrong analysis.
        int decompilingTimeSecs = 600;
        DecompileResults dresult = decompInterface
                .decompileFunction(func, decompilingTimeSecs, TaskMonitor.DUMMY);
        DecompiledFunction decompiled = dresult.getDecompiledFunction();

        if (decompiled == null) {
            ColoredPrint.error(
                    "Decompile function failed! Function (start: %x, body: %s)",
                    startEa.getOffset(), func.getBody());
            ColoredPrint.error(dresult.getErrorMessage());
            return null;
        }
        return decompiled.getC();
    }

}
