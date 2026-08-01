package com.bai.graph;

import com.bai.util.GlobalState;
import ghidra.program.model.address.Address;
import ghidra.program.model.address.AddressRange;
import ghidra.program.model.address.AddressSetView;
import ghidra.program.model.block.BasicBlockModel;
import ghidra.program.model.block.CodeBlock;
import ghidra.program.model.block.CodeBlockIterator;
import ghidra.program.model.lang.Language;
import ghidra.program.model.lang.OperandType;
import ghidra.program.model.lang.Processor;
import ghidra.program.model.lang.Register;
import ghidra.program.model.listing.*;
import ghidra.program.model.pcode.HighFunction;
import ghidra.program.model.pcode.PcodeBlockBasic;
import ghidra.program.model.pcode.PcodeOp;
import ghidra.program.model.scalar.Scalar;
import ghidra.program.model.symbol.Reference;
import ghidra.program.model.symbol.ReferenceIterator;
import ghidra.util.exception.CancelledException;
import ghidra.util.task.ConsoleTaskMonitor;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.util.*;
import java.util.regex.Pattern;

// CFG with basic blocks represented as raw assembly
public class ACFG {
    private static final long IMM_THRESHOLD = 5000;
    private static final long MAX_IMM = 4096;

    // some helper functions
    private String getProcName() {
        Program program = GlobalState.currentProgram;
        return program.getLanguage().getProcessor()+"-"+program.getLanguage().getLanguageDescription().getSize();
    }
    private long getBBLen(CodeBlock block) {
        long sum = 0;
        for (AddressRange range: block) {
            sum += range.getLength();
        }
        return sum;
    }
    /**
     * Generate a normalized instruction string from the given instruction object.
     * This logic mimics common binary analysis scripts for code similarity comparison.
     * @param instruction The Ghidra instruction object to process.
     * @return The normalized instruction string.
     */
    private String getNormInst(Instruction instruction) {
        if (instruction == null) {
            return "invalid_instruction";
        }

        // Use StringBuilder for efficient string concatenation
        StringBuilder cinst = new StringBuilder();

        // 1. Get the instruction mnemonic first
        cinst.append(instruction.getMnemonicString());

        // 2. Iterate over all operands
        int numOperands = instruction.getNumOperands();
        for (int i = 0; i < numOperands; i++) {
            // Add a separator before each operand
            cinst.append(" ");

            // **Key to the fix**:
            // Get the operand string representation early to assist classification.
            String opStr = instruction.getDefaultOperandRepresentation(i);
            int opType = instruction.getOperandType(i);

            // **Corrected logic**:
            // Combine structural (string contains "[") and typed (isAddress) checks to identify memory/address operands first.
            // This fixes complex operands like [sp, #-0x4]! not being recognized by isAddress().
            if (opStr.contains("[") || OperandType.isAddress(opType)) {
                Object[] opObjects = instruction.getOpObjects(i);
                boolean hasRegister = false;
                for (Object obj : opObjects) {
                    if (obj instanceof Register) {
                        hasRegister = true;
                        break;
                    }
                }

                // If the memory operand is register-based (e.g. [sp, #-0x4] or [eax+ecx*4])
                if (hasRegister) {
                    // Use Ghidra's default representation directly
                    opStr = opStr.replace(",", "+");
                    cinst.append(opStr);
                }
                // If it is a pure address (e.g. call 0x401000 or mov eax, [0x12345678]), generalize it
                else {
                    cinst.append("[mem]");
                }
            }
            // 2b. If not a memory address, check whether it is a pure register operand
            else if (OperandType.isRegister(opType)) {
                Register reg = instruction.getRegister(i);
                if (reg != null) {
                    cinst.append(reg.getName());
                }
            }
            // 2c. Otherwise, check whether it is an immediate/scalar
            else if (OperandType.isScalar(opType)) {
                Scalar scalar = instruction.getScalar(i);
                if (scalar != null) {
                    long imm = scalar.getValue();
                    // Keep the original value or use a placeholder based on magnitude
                    if (imm >= -5000 && imm <= 5000) {
                        cinst.append("0x").append(Long.toHexString(imm));
                    } else {
                        cinst.append("himm"); // High-Immediate
                    }
                }
            }
            // 2d. For all other unknown cases, fall back to the default representation
            else {
                cinst.append(opStr);
            }
            cinst.append(",");
        }

        // 3. Final formatting cleanup
        String finalStr = cinst.toString();
        if(finalStr.contains(",")) {
            finalStr = finalStr.substring(0, finalStr.length()-1);
        }
        finalStr = finalStr.replace("#", "");

        finalStr = finalStr.replace("!", "");

        // Normalize sign (e.g. [EBP + -0x8] -> [EBP - 0x8])
        finalStr = finalStr.replace(" + -", " - ");
        finalStr = finalStr.replace("+-", "-");

        finalStr = finalStr.trim().replace(" ", "_");
        finalStr = finalStr.toLowerCase();
        finalStr = finalStr.replaceAll("__+", "_");
//        System.out.println(instruction + " -> " + finalStr);
        return finalStr;
    }
    public class ACFG_DIS {
        String proc_name = getProcName();
        Function func;
        HighFunction hfunc;
        Program currentProgram;
        public ACFG_DIS(HighFunction highFunction) {
            func = highFunction.getFunction();
            hfunc = highFunction;
            currentProgram = GlobalState.currentProgram;
        }
        public JSONObject get_acfg_disasm() throws CancelledException, JSONException {
            JSONObject out = new JSONObject();
            BasicBlockModel block_model = new BasicBlockModel(currentProgram);
            AddressSetView func_addresses = func.getBody();
            CodeBlockIterator code_blocks = block_model.getCodeBlocksContaining(func_addresses, new ConsoleTaskMonitor());
            Listing listing = currentProgram.getListing();
            HashSet<Object> nodes_set = new HashSet<>();
            HashMap<Long, HashSet<Long>> edges_set = new HashMap<>();
            HashMap<Long, HashMap<String, Object>> bbs_dict = new HashMap<>();
            while(code_blocks.hasNext()) {
                CodeBlock block = code_blocks.next();
                nodes_set.add(block.getFirstStartAddress().getOffset());
                HashMap<String, Object> bb_info = new HashMap<>();
                ArrayList<Long> bb_heads = new ArrayList<>();
                ArrayList<String> bb_mnems = new ArrayList<>();
                ArrayList<String> bb_disasm = new ArrayList<>();
                ArrayList<String> bb_norm = new ArrayList<>();
                var insn = listing.getInstructions(block, true);
                while (insn.hasNext()) {
                    Instruction i = insn.next();
                    bb_heads.add(i.getAddress().getOffset());
                    bb_mnems.add(i.getMnemonicString());
                    bb_disasm.add(i.toString());
                    bb_norm.add(getNormInst(i));
                }
                bb_info.put("bb_len",  getBBLen(block));
                bb_info.put("b64_bytes", "");
                bb_info.put("bb_heads", bb_heads);
                bb_info.put("bb_mnems", bb_mnems);
                bb_info.put("bb_disasm", bb_disasm);
                bb_info.put("bb_norm", bb_norm);
                bbs_dict.put(block.getFirstStartAddress().getOffset(), bb_info);
            }
            CodeBlockIterator code_blocks1 = block_model.getCodeBlocksContaining(func_addresses, new ConsoleTaskMonitor());
            while(code_blocks1.hasNext()) {
                CodeBlock block = code_blocks1.next();
                var dests = block.getDestinations(new ConsoleTaskMonitor());
                Long src_id = block.getFirstStartAddress().getOffset();
                while (dests.hasNext()) {
                    var ref = dests.next();
                    var dest_block = ref.getDestinationBlock();
                    Long dest_id = dest_block.getFirstStartAddress().getOffset();
                    if (nodes_set.contains(dest_id)) {
                        HashSet<Long> target = edges_set.getOrDefault(src_id, new HashSet<>());
                        target.add(dest_id);
                        edges_set.put(src_id, target);
                    }
                }
            }
            JSONArray edges_list = new JSONArray();
            int num_edges = 0;
            for (Long src: edges_set.keySet()) {
                for (Long dst: edges_set.get(src)) {
                    num_edges += 1;
                    JSONArray edge = new JSONArray();
                    edge.put(src);
                    edge.put(dst);
                    edges_list.put(edge);
                }
            }
            out.put("nodes", nodes_set);
            out.put("edges", edges_list);
            out.put("basic_blocks", bbs_dict);
            return out;
        }
    }
    public class ACFG_FEA {
        String proc_name = getProcName();
        Function func;
        HighFunction hfunc;
        Program currentProgram;
        public ACFG_FEA(HighFunction highFunction) {
            func = highFunction.getFunction();
            hfunc = highFunction;
            currentProgram = GlobalState.currentProgram;
        }
        public JSONObject get_acfg_feat() throws CancelledException, JSONException {
            JSONObject out = new JSONObject();
            BasicBlockModel block_model = new BasicBlockModel(currentProgram);
            AddressSetView func_addresses = func.getBody();
            CodeBlockIterator code_blocks = block_model.getCodeBlocksContaining(func_addresses, new ConsoleTaskMonitor());
            Listing listing = currentProgram.getListing();
            HashSet<Object> nodes_set = new HashSet<>();
            HashMap<Long, HashSet<Long>> edges_set = new HashMap<>();
            HashMap<Long, HashMap<String, Object>> bbs_dict = new HashMap<>();
            String arch = getArchInfo(currentProgram);
            List<String> stringList = getStringList(currentProgram);
            while(code_blocks.hasNext()) {
                CodeBlock block = code_blocks.next();
                nodes_set.add(block.getFirstStartAddress().getOffset());
                Map<String, Object> bbFeatures = getBBFeatures(currentProgram, block, stringList, arch);
                bbs_dict.put(block.getFirstStartAddress().getOffset(), (HashMap<String, Object>) bbFeatures);
            }
            CodeBlockIterator code_blocks1 = block_model.getCodeBlocksContaining(func_addresses, new ConsoleTaskMonitor());
            while(code_blocks1.hasNext()) {
                CodeBlock block = code_blocks1.next();
                var dests = block.getDestinations(new ConsoleTaskMonitor());
                Long src_id = block.getFirstStartAddress().getOffset();
                while (dests.hasNext()) {
                    var ref = dests.next();
                    var dest_block = ref.getDestinationBlock();
                    Long dest_id = dest_block.getFirstStartAddress().getOffset();
                    if (nodes_set.contains(dest_id)) {
                        HashSet<Long> target = edges_set.getOrDefault(src_id, new HashSet<>());
                        target.add(dest_id);
                        edges_set.put(src_id, target);
                    }
                }
            }
            JSONArray edges_list = new JSONArray();
            int num_edges = 0;
            for (Long src: edges_set.keySet()) {
                for (Long dst: edges_set.get(src)) {
                    num_edges += 1;
                    JSONArray edge = new JSONArray();
                    edge.put(src);
                    edge.put(dst);
                    edges_list.put(edge);
                }
            }
            Map<String, Object> function_features = getFunctionFeatures(currentProgram, func, bbs_dict, num_edges);
            out.put("nodes", nodes_set);
            out.put("edges", edges_list);
            out.put("basic_blocks", bbs_dict);
            out.put("features", function_features);
            return out;
        }
    }
    /**
     * Get function-level features
     */
    private Map<String, Object> getFunctionFeatures(Program program,Function function,  HashMap<Long, HashMap<String, Object>>  bbsDict, int numEdges) {
        Map<String, Object> fDict = new HashMap<>();

        // Count instructions by type
        fDict.put("n_func_calls", fSum(bbsDict, "n_call_instrs"));
        fDict.put("n_logic_instrs", fSum(bbsDict, "n_logic_instrs"));
        fDict.put("n_redirections", fSum(bbsDict, "n_redirect_instrs"));
        fDict.put("n_transfer_instrs", fSum(bbsDict, "n_transfer_instrs"));
        fDict.put("n_instructions", fSum(bbsDict, "n_instructions"));

        // Function structure features
        fDict.put("size_local_variables", getSizeLocalVars(function));
        fDict.put("n_bb", bbsDict.size());
        fDict.put("n_edges", numEdges);
        fDict.put("n_incoming_calls", getFuncIncomingCalls(program, function));

        return fDict;
    }
    /**
     * Get the number of incoming calls to the function
     */
    private int getFuncIncomingCalls(Program program,Function function) {
        int count = 0;
        Address funcAddr = function.getEntryPoint();

        // Get all references pointing to this function
        ReferenceIterator refIter = program.getReferenceManager().getReferencesTo(funcAddr);

        while (refIter.hasNext()) {
            Reference ref = refIter.next();
            if (ref.getReferenceType().isCall()) {
                count++;
            }
        }

        return count;
    }
    /**
     * Get local variable size
     */
    private int getSizeLocalVars(Function function) {
        // Get the function stack frame size
        Variable[] localVars = function.getLocalVariables();
        int totalSize = 0;

        for (Variable var : localVars) {
            if (var.isStackVariable()) {
                totalSize += var.getLength();
            }
        }

        return totalSize;
    }

    /**
     * Sum a specific feature across the basic-block dictionary
     */
    private int fSum( HashMap<Long, HashMap<String, Object>>  bbsDict, String keyF) {
        int sum = 0;

        for (Long bb: bbsDict.keySet()) {
            for (String bbVa: bbsDict.get(bb).keySet()) {
                if (!bbVa.equals(keyF)) {
                    continue;
                }
                var bb_features = bbsDict.get(bb).get(bbVa);
                if (bb_features instanceof Integer) {
                    sum += (Integer) bb_features;
                } else if (bb_features instanceof Long) {
                    sum += ((Long) bb_features).intValue();
                } else if (bb_features instanceof Number) {
                    sum += ((Number) bb_features).intValue();
                }
            }
        }
        return sum;
    }
    private Map<String, Object> getBBFeatures(Program program,CodeBlock bb,
                                              List<String> stringList, String arch) {
        Map<String, Object> featuresDict = new HashMap<>();

        // Handle zero-size basic blocks
        if (getBBLen(bb) == 0) {
            featuresDict.put("bb_len", 0);
            featuresDict.put("bb_numerics", new ArrayList<>());
            featuresDict.put("bb_strings", new ArrayList<>());
            featuresDict.put("n_numeric_consts", 0);
            featuresDict.put("n_string_consts", 0);
            featuresDict.put("n_instructions", 0);
            featuresDict.put("n_arith_instrs", 0);
            featuresDict.put("n_call_instrs", 0);
            featuresDict.put("n_logic_instrs", 0);
            featuresDict.put("n_transfer_instrs", 0);
            featuresDict.put("n_redirect_instrs", 0);
            return featuresDict;
        }

        // Get basic block disassembly information
        BBDisasmInfo disasmInfo = getBBDisasm(program, bb);

        // Get strings referenced in the basic block
        List<String> bbStrings = getBBString(program,bb);

        // Count instruction types using architecture definitions
        int nArithInstrs = countInstructionsByType(disasmInfo.mnemonics, arch, "arithmetic");
        int nCallInstrs = countInstructionsByType(disasmInfo.mnemonics, arch, "call");
        int nLogicInstrs = countInstructionsByType(disasmInfo.mnemonics, arch, "logic");
        int nTransferInstrs = countInstructionsByType(disasmInfo.mnemonics, arch, "transfer");
        int nRedirectInstrs = countInstructionsByType(disasmInfo.mnemonics, arch, "redirect");

        // Build the feature dictionary
        featuresDict.put("bb_len", getBBLen(bb));
        featuresDict.put("bb_numerics", disasmInfo.numerics);
        featuresDict.put("bb_strings", bbStrings);
        featuresDict.put("n_numeric_consts", disasmInfo.numerics.size());
        featuresDict.put("n_string_consts", bbStrings.size());
        featuresDict.put("n_instructions", disasmInfo.mnemonics.size());
        featuresDict.put("n_arith_instrs", nArithInstrs);
        featuresDict.put("n_call_instrs", nCallInstrs);
        featuresDict.put("n_logic_instrs", nLogicInstrs);
        featuresDict.put("n_transfer_instrs", nTransferInstrs);
        featuresDict.put("n_redirect_instrs", nRedirectInstrs);

        return featuresDict;
    }
    private int countInstructionsByType(List<String> mnemonics, String arch, String instrType) {
        Map<String, Set<String>> archInstructions = ARCH_MNEM.get(arch);
        if (archInstructions == null) {
            return 0;
        }

        Set<String> instrSet = archInstructions.get(instrType);
        if (instrSet == null) {
            return 0;
        }

        int count = 0;
        for (String mnemonic : mnemonics) {
            if (instrSet.contains(mnemonic.toLowerCase())) {
                count++;
            }
        }
        return count;
    }
    private BBDisasmInfo getBBDisasm(Program program,CodeBlock bb) {
        List<Long> heads = new ArrayList<>();
        List<String> mnemonics = new ArrayList<>();
        List<String> disasm = new ArrayList<>();
        List<Long> numerics = new ArrayList<>();

        // Get all instructions within the basic block range
        InstructionIterator instructions = program.getListing()
                .getInstructions(bb.getFirstStartAddress(), true);

        Address endAddr = bb.getFirstStartAddress().add(getBBLen(bb));

        while (instructions.hasNext()) {
            Instruction instruction = instructions.next();

            // Check whether we are still inside the current basic block
            if (instruction.getAddress().compareTo(endAddr) >= 0) {
                break;
            }

            // Get instruction address
            heads.add(instruction.getAddress().getOffset());

            // Get mnemonic
            mnemonics.add(instruction.getMnemonicString());

            // Get full disassembly
            disasm.add(instruction.toString());

            // Extract immediates
            extractNumerics(instruction, numerics);
        }

        return new BBDisasmInfo(heads, mnemonics, disasm, numerics);
    }
    private void extractNumerics(Instruction instruction, List<Long> numerics) {
        int numOperands = instruction.getNumOperands();

        for (int i = 0; i < numOperands; i++) {
            int operandType = instruction.getOperandType(i);

            // Handle immediate operands
            if ((operandType & OperandType.SCALAR) != 0) {
                Scalar scalar = instruction.getScalar(i);
                if (scalar != null) {
                    long immValue = scalar.getUnsignedValue();
                    if (immValue <= MAX_IMM) {
                        numerics.add(immValue);
                    }
                }
            }
        }
    }
    private List<String> getBBString(Program currentProgram,CodeBlock bb) {
        List<String> bbStrings = new ArrayList<>();
        Address start_ea = bb.getFirstStartAddress();
        Address end_ea = bb.getFirstStartAddress().add(getBBLen(bb));
        Reference[] refIter = currentProgram.getReferenceManager()
                .getReferencesFrom(start_ea);
        for (Reference ref : refIter) {
            Address toAddr = ref.getToAddress();

            // Check whether the reference points to a string
            Data data = currentProgram.getListing().getDataAt(toAddr);
            if (data != null && data.hasStringValue()) {
                String stringValue = data.getDefaultValueRepresentation();
                if (stringValue != null && !stringValue.isEmpty()) {
                    bbStrings.add(stringValue);
                }
            }
        }
        return bbStrings;
    }
    private List<String> getStringList(Program currentprogram) {
        List<String> stringList = new ArrayList<>();

        // Get all strings in the program
        DataIterator dataIter = currentprogram.getListing().getDefinedData(true);

        while (dataIter.hasNext()) {
            Data data = dataIter.next();
            if (data.hasStringValue()) {
                String stringValue = data.getDefaultValueRepresentation();
                if (stringValue != null && !stringValue.isEmpty()) {
                    stringList.add(stringValue);
                }
            }
        }
        return stringList;
    }


    private String getArchInfo(Program program) {
        Language language = program.getLanguage();
        Processor processor = language.getProcessor();
        String processorName = processor.toString().toLowerCase();

        if (processorName.contains("x86")) {
            return "x86";
        } else if (processorName.contains("arm")) {
            return "ARM";
        } else if (processorName.contains("mips")) {
            return "MIPS";
        } else {
            return "UNKNOWN";
        }
    }
    private static class BBDisasmInfo {
        List<Long> heads;
        List<String> mnemonics;
        List<String> disasm;
        List<Long> numerics;

        BBDisasmInfo(List<Long> heads, List<String> mnemonics,
                     List<String> disasm, List<Long> numerics) {
            this.heads = heads;
            this.mnemonics = mnemonics;
            this.disasm = disasm;
            this.numerics = numerics;
        }
    }
// Architecture instruction definitions
    private static final Map<String, Map<String, Set<String>>> ARCH_MNEM = new HashMap<>();
    static {
        initializeArchMnem();
    }
    private static void initializeArchMnem() {
        // ARM architecture instruction definitions
        Map<String, Set<String>> armInstructions = new HashMap<>();

        // ARM arithmetic instructions
        Set<String> armArithmetic = new HashSet<>();
        armArithmetic.addAll(Arrays.asList(
                "add", "addeq", "addne", "adds", "addle", "addls", "addgt", "addlo", "addhs", "addhi", "addge", "addlt",
                "adc", "adceq", "adceqs", "adcne", "adcnes", "adcnv", "adcnvs", "adcmi", "adcmis", "adcpl", "adcpls",
                "adcvs", "adcvss", "adcvc", "adcvcs", "adchi", "adchis", "adchs", "adchss", "adcls", "adclss",
                "adclt", "adclts", "adcle", "adcles", "adclo", "adclos", "adcge", "adcges", "adcgt", "adcgts",
                "adcal", "adcals", "adccc", "adcccs", "adccs", "adccss", "adcs", "adcseq", "adcsne", "adcsnv",
                "adcsmi", "adcspl", "adcsvs", "adcsvc", "adcshi", "adcshs", "adcsls", "adcslt", "adcsle", "adcslo",
                "adcsge", "adcsgt", "adcsal", "adcscc", "adcscs",
                "sub", "subeq", "subne", "submi", "subpl", "subvs", "subvc", "subhi", "subls", "subge", "sublt",
                "subgt", "suble", "subal", "sublo", "subcc", "subhs", "subcs", "subnv", "subs", "subeqs", "subnes",
                "submis", "subpls", "subvss", "subvcs", "subhis", "sublss", "subges", "sublts", "subgts", "subles",
                "subals", "sublos", "subccs", "subhss", "subcss", "subnvs", "subseq", "subsne", "subsmi", "subspl",
                "subsvs", "subsvc", "subshi", "subsls", "subsge", "subslt", "subsgt", "subsle", "subsal", "subslo",
                "subscc", "subshs", "subscs", "subsnv",
                "rsb", "rsbmi", "rsbne", "rsbhs", "rsbs", "rsbpl", "rsble", "rsbhi", "sbc", "sbcs",
                "mul", "muleq", "muleqs", "mulne", "mulnes", "mulnv", "mulnvs", "mulmi", "mulmis", "mulpl", "mulpls",
                "mulvs", "mulvss", "mulvc", "mulvcs", "mulhi", "mulhis", "mulhs", "mulhss", "mulls", "mullss",
                "mullt", "mullts", "mulle", "mulles", "mullo", "mullos", "mulge", "mulges", "mulgt", "mulgts",
                "mulal", "mulals", "mulcc", "mulccs", "mulcs", "mulcss", "muls",
                "mla", "mlaeq", "mlane", "mlami", "mlapl", "mlavs", "mlavc", "mlahi", "mlals", "mlage", "mlalt",
                "mlagt", "mlale", "mlaal", "mlalo", "mlacc", "mlahs", "mlacs", "mlanv", "mlas", "mlaeqs", "mlanes",
                "mlamis", "mlapls", "mlavss", "mlavcs", "mlahis", "mlalss", "mlages", "mlalts", "mlagts", "mlales",
                "mlaals", "mlalos", "mlaccs", "mlahss", "mlacss", "mlanvs", "mlaseq", "mlasne", "mlasmi", "mlaspl",
                "mlasvs", "mlasvc", "mlashi", "mlasls", "mlasge", "mlaslt", "mlasgt", "mlasle", "mlasal", "mlaslo",
                "mlascc", "mlashs", "mlascs", "mlasnv",
                "mls", "mlseq", "mlsne", "mlsmi", "mlspl", "mlsvs", "mlsvc", "mlshi", "mlsls", "mlsge", "mlslt",
                "mlsgt", "mlsle", "mlsal", "mlslo", "mlscc", "mlshs", "mlscs", "mlsnv",
                "sdiv", "sdiveq", "sdivne", "sdivmi", "sdivpl", "sdivvs", "sdivvc", "sdivhi", "sdivls", "sdivge",
                "sdivlt", "sdivgt", "sdivle", "sdival", "sdivlo", "sdivcc", "sdivhs", "sdivcs", "sdivnv",
                "udiv", "udiveq", "udivne", "udivmi", "udivpl", "udivvs", "udivvc", "udivhi", "udivls", "udivge",
                "udivlt", "udivgt", "udivle", "udival", "udivlo", "udivcc", "udivhs", "udivcs", "udivnv"
        ));
        armInstructions.put("arithmetic", armArithmetic);

        // ARM logic instructions
        Set<String> armLogic = new HashSet<>();
        armLogic.addAll(Arrays.asList(
                "and", "andeq", "ands", "andne", "andhi", "andhs", "andlt", "andgt", "andge",
                "orr", "orrs", "orrne", "orrhs", "orrgt", "orreq", "orrls", "orrlt", "orrlo", "orrhi", "orrge",
                "bic", "bics", "bicne", "bicge",
                "lsl", "lsllo", "lsleq", "lslne", "lslgt", "lslle",
                "lsr", "lsrhs", "lsrs", "lsrne", "lsrgt", "lsreq", "lsrsne", "lsrle",
                "asr", "asreq", "asrne", "asrnv", "asrmi", "asrpl", "asrvs", "asrvc", "asrhi", "asrhs",
                "asrls", "asrlt", "asrle", "asrlo", "asrge", "asrgt", "asral", "asrcc", "asrcs",
                "ror", "roreq", "roreqs", "rorne", "rornes", "rornv", "rornvs", "rormi", "rormis",
                "rorpl", "rorpls", "rorvs", "rorvss", "rorvc", "rorvcs", "rorhi", "rorhits", "rorhs", "rorhss",
                "rorls", "rorlss", "rorlt", "rorlts", "rorle", "rorles", "rorlo", "rorlos", "rorge", "rorges",
                "rorgt", "rorgts", "roral", "rorals", "rorcc", "rorccs", "rorcs", "rorcss", "rors",
                "rrx", "rrxeq", "rrxne", "rrxmi", "rrxpl", "rrxvs", "rrxvc", "rrxhi", "rrxls", "rrxge",
                "rrxlt", "rrxgt", "rrxle", "rrxal", "rrxlo", "rrxcc", "rrxhs", "rrxcs", "rrxnv", "rrxs",
                "neg", "vneg", "vqneg"
        ));
        armInstructions.put("logic", armLogic);

        // ARM call instructions
        Set<String> armCall = new HashSet<>();
        armCall.addAll(Arrays.asList("bl", "blx"));
        armInstructions.put("call", armCall);

        // ARM transfer instructions
        Set<String> armTransfer = new HashSet<>();
        armTransfer.addAll(Arrays.asList(
                "mov", "mvn", "movt", "mra", "mar", "ldr", "str", "pld", "pli", "pldw",
                "ldm", "ldrex", "ldrexd", "stm", "strex", "strexd"
        ));
        armInstructions.put("transfer", armTransfer);

        // ARM branch/redirect instructions
        Set<String> armRedirect = new HashSet<>();
        armRedirect.addAll(Arrays.asList(
                "b", "bx", "bal", "beq", "bne", "bmi", "bpl", "bvs", "bvc", "bhi", "bls", "bge", "blt",
                "bgt", "ble", "blo", "bcc", "bhs", "bcs", "bleq", "blne", "blmi", "blpl", "blvs", "blvc",
                "blhi", "blls", "blge", "bllt", "blgt", "blle", "blal", "bllo", "blcc", "blhs", "blcs", "blnv",
                "blxeq", "blxne", "blxmi", "blxpl", "blxvs", "blxvc", "blxhi", "blxls", "blxge", "blxlt",
                "blxgt", "blxle", "blxal", "blxlo", "blxcc", "blxhs", "blxcs", "blxnv", "bxeq", "bxne",
                "bxmi", "bxpl", "bxvs", "bxvc", "bxhi", "bxls", "bxge", "bxlt", "bxgt", "bxle", "bxal",
                "bxlo", "bxcc", "bxhs", "bxcs", "bxnv"
        ));
        armInstructions.put("redirect", armRedirect);

        ARCH_MNEM.put("ARM", armInstructions);

        // x86 architecture instruction definitions
        Map<String, Set<String>> x86Instructions = new HashMap<>();

        // x86 arithmetic instructions
        Set<String> x86Arithmetic = new HashSet<>();
        x86Arithmetic.addAll(Arrays.asList(
                "add", "adc", "sub", "sbb", "mul", "imul", "div", "idiv", "inc", "dec", "neg", "aaa", "aad",
                "aam", "aas", "daa", "das", "xadd", "adcx", "adox", "mulx", "cdq", "cwd", "cwde", "cbw",
                "fadd", "faddp", "fmul", "fmulp", "fsub", "fsubp", "fsubr", "fsubrp", "fdiv", "fdivp",
                "fabs", "fcos", "fsin", "fsincos", "fsqrt", "fscale", "frndint", "f2xm1", "fyl2x", "fyl2xp1",
                "fpatan", "fprem", "fprem1", "fptan", "fiadd", "fisub", "fisubr", "fimul", "fidiv",
                "addps", "addpd", "addsd", "addss", "subps", "subpd", "subsd", "subss", "mulps", "mulpd",
                "mulsd", "mulss", "divps", "divpd", "divsd", "divss", "maxps", "maxpd", "maxsd", "maxss",
                "minps", "minpd", "minsd", "minss", "sqrtps", "sqrtpd", "sqrtsd", "sqrtss", "rsqrtps",
                "addsubps", "addsubpd", "haddps", "haddpd", "hsubps", "hsubpd", "roundps", "roundpd", "roundsd",
                "pavgb", "pavgw", "paddb", "paddw", "paddd", "paddq", "paddsb", "paddsw", "paddusb", "paddusw",
                "psubb", "psubw", "psubd", "psubq", "psubsb", "psubsw", "psubusb", "psubusw", "pmullw",
                "pmulhw", "pmulhuw", "pmuldq", "pmuludq", "pmaddwd", "pmaddubsw", "pmaxsb", "pmaxsw", "pmaxsd",
                "pmaxub", "pmaxuw", "pmaxud", "pminsb", "pminsw", "pminsd", "pminub", "pminuw", "pminud",
                "phaddw", "phaddd", "phaddsw", "phsubw", "phsubd", "phsubsw", "phminposuw", "psadbw"
        ));
        x86Instructions.put("arithmetic", x86Arithmetic);

        // x86 logic instructions
        Set<String> x86Logic = new HashSet<>();
        x86Logic.addAll(Arrays.asList(
                "and", "or", "xor", "not", "test", "shl", "shr", "sal", "sar", "rol", "ror", "rcl", "rcr",
                "shld", "shrd", "shlx", "shrx", "sarx", "rorx", "andn", "andps", "andpd", "andnps", "andnpd",
                "orps", "orpd", "xorps", "xorpd", "pand", "pandn", "por", "pxor", "ptest", "psllw", "pslld",
                "psllq", "psrlw", "psrld", "psrlq", "psraw", "psrad", "kaddw", "kaddd", "kaddq", "kaddb",
                "kandb", "kandd", "kandw", "kandq", "kandnb", "kandnd", "kandnw", "kandnq", "knotb", "knotd",
                "knotw", "knotq", "korb", "kord", "korw", "korq", "kxorb", "kxord", "kxorw", "kxorq",
                "kshiftlb", "kshiftld", "kshiftlw", "kshiftlq", "kshiftrb", "kshiftrd", "kshiftrw", "kshiftrq",
                "kortestb", "kortestd", "kortestw", "kortestq"
        ));
        x86Instructions.put("logic", x86Logic);

        // x86 call instructions
        Set<String> x86Call = new HashSet<>();
        x86Call.addAll(Arrays.asList("call"));
        x86Instructions.put("call", x86Call);

        // x86 transfer instructions
        Set<String> x86Transfer = new HashSet<>();
        x86Transfer.addAll(Arrays.asList(
                "mov", "movb", "movw", "movl", "movq", "movzx", "movsx", "movsxd", "lea", "push", "pop",
                "pusha", "popa", "pushad", "popad", "pushf", "popf", "pushfd", "popfd", "pushfq", "popfq",
                "lods", "lodsb", "lodsw", "lodsd", "lodsq", "stos", "stosb", "stosw", "stosd", "stosq",
                "movs", "movsb", "movsw", "movsd", "movsq", "cmps", "cmpsb", "cmpsw", "cmpsd", "cmpsq",
                "movaps", "movapd", "movups", "movupd", "movss", "movsd", "movd", "movq", "movdqa", "movdqu",
                "movhlps", "movlhps", "movhps", "movhpd", "movlps", "movlpd", "movmskps", "movmskpd",
                "movntps", "movntpd", "movntdq", "movntq", "movbe", "movddup", "movshdup", "movsldup",
                "pmovmskb", "pmovzxbw", "pmovzxbd", "pmovzxbq", "pmovzxwd", "pmovzxwq", "pmovzxdq",
                "pmovsxbw", "pmovsxbd", "pmovsxbq", "pmovsxwd", "pmovsxwq", "pmovsxdq", "lddqu",
                "kmovb", "kmovw", "kmovd", "kmovq", "bndmov", "bndmk", "bndldx", "bndstx"
        ));
        x86Instructions.put("transfer", x86Transfer);

        // x86 branch/redirect instructions
        Set<String> x86Redirect = new HashSet<>();
        x86Redirect.addAll(Arrays.asList(
                "jmp", "ret", "je", "jz", "jne", "jnz", "js", "jns", "jo", "jno", "jc", "jb", "jnae", "jnc",
                "jnb", "jae", "jbe", "jna", "ja", "jnbe", "jl", "jnge", "jge", "jnl", "jle", "jng", "jg",
                "jnle", "jp", "jpe", "jnp", "jpo", "jcxz", "jecxz", "loop", "loope", "loopz", "loopne",
                "loopnz", "iret", "iretd", "iretq", "int", "into", "int1", "syscall", "sysenter", "sysexit",
                "leave", "cmova", "cmovae", "cmovb", "cmovbe", "cmovc", "cmove", "cmovg", "cmovge", "cmovl",
                "cmovle", "cmovna", "cmovnae", "cmovnb", "cmovnbe", "cmovnc", "cmovne", "cmovng", "cmovnge",
                "cmovnl", "cmovnle", "cmovno", "cmovnp", "cmovns", "cmovnz", "cmovo", "cmovp", "cmovpe",
                "cmovpo", "cmovs", "cmovz"
        ));
        x86Instructions.put("redirect", x86Redirect);

        ARCH_MNEM.put("x86", x86Instructions);

        // MIPS architecture instruction definitions
        Map<String, Set<String>> mipsInstructions = new HashMap<>();

        // MIPS arithmetic instructions
        Set<String> mipsArithmetic = new HashSet<>();
        mipsArithmetic.addAll(Arrays.asList(
                "add", "addi", "addiu", "addu", "dadd", "daddi", "daddiu", "daddu", "sub", "subu", "dsub", "dsubu",
                "mul", "mult", "multu", "div", "divu", "ddiv", "ddivu", "madd", "maddu", "msub", "msubu",
                "muh", "muhu", "mulu", "mod", "modu", "dmod", "dmodu", "dmul", "dmult", "dmulu", "dmuh", "dmuhu",
                "seb", "seh", "clz", "dclz", "max", "min", "maxa", "mina", "floor", "round", "ceil", "trunc"
        ));
        mipsInstructions.put("arithmetic", mipsArithmetic);

        // MIPS logic instructions
        Set<String> mipsLogic = new HashSet<>();
        mipsLogic.addAll(Arrays.asList(
                "and", "andi", "or", "ori", "xor", "xori", "nor", "sll", "sllv", "srl", "srlv", "sra", "srav",
                "dsll", "dsllv", "dsrl", "dsrlv", "dsra", "dsrav", "dsll32", "dsrl32", "dsra32", "rotr", "rotrv",
                "drotr", "drotrv", "drotr32", "neg", "negu"
        ));
        mipsInstructions.put("logic", mipsLogic);

        // MIPS call instructions
        Set<String> mipsCall = new HashSet<>();
        mipsCall.addAll(Arrays.asList("jal", "jalr", "jalx", "jalrc", "jalrc16"));
        mipsInstructions.put("call", mipsCall);

        // MIPS transfer instructions
        Set<String> mipsTransfer = new HashSet<>();
        mipsTransfer.addAll(Arrays.asList(
                "lb", "lbu", "lh", "lhu", "lw", "lwu", "ld", "sb", "sh", "sw", "sd", "lwl", "lwr", "swl", "swr",
                "ldl", "ldr", "sdl", "sdr", "ll", "sc", "lld", "scd", "ldc1", "ldc2", "sdc1", "sdc2", "lwc1",
                "lwc2", "swc1", "swc2", "ldxc1", "sdxc1", "luxc1", "suxc1", "mov", "movz", "movn", "movf", "movt",
                "lsa", "lwpc", "ldpc", "llwp", "scwp", "llwpe", "scwpe", "lldp", "scdp", "lbe", "lbue", "lhe",
                "lhue", "lwe", "sbe", "she", "swe", "lle", "sce", "lwle", "lwre", "swle", "swre", "ldue", "lde"
        ));
        mipsInstructions.put("transfer", mipsTransfer);

        // MIPS branch/redirect instructions
        Set<String> mipsRedirect = new HashSet<>();
        mipsRedirect.addAll(Arrays.asList(
                "j", "jr", "b", "bal", "bc", "beq", "bne", "blez", "bgtz", "bltz", "bgez", "beqz", "bnez",
                "beql", "bnel", "blezl", "bgtzl", "bltzl", "bgezl", "bltzal", "bgezal", "bltzall", "bgezall",
                "bltzalc", "bgezalc", "blezalc", "bgtzalc", "beqzalc", "bnezalc", "beqzc16", "bnezc16",
                "bc1t", "bc1f", "bc1tl", "bc1fl", "bc1eqz", "bc1nez", "bc1eqzc", "bc1nezc", "bc2t", "bc2f",
                "bc2tl", "bc2fl", "bc2eqz", "bc2nez", "bc2eqzc", "bc2nezc", "teq", "teqi", "tne", "tnei",
                "tlt", "tlti", "tltiu", "tltu", "tge", "tgei", "tgeiu", "tgeu", "syscall", "break", "eret",
                "deret", "wait", "balc", "bc16", "jrc", "jrc16"
        ));
        mipsInstructions.put("redirect", mipsRedirect);

        ARCH_MNEM.put("MIPS", mipsInstructions);
    }
    public class ACFG_PCODE {
        Function func;
        HighFunction hfunc;
        Program currentProgram;
        public ACFG_PCODE (HighFunction highFunction) {
            func = highFunction.getFunction();
            hfunc = highFunction;
            currentProgram = GlobalState.currentProgram;
        }
        public JSONObject get_pacfg_dis() throws JSONException {
            JSONObject out = new JSONObject();
            HashSet<Object> nodes_set = new HashSet<>();
            HashMap<Long, HashSet<Long>> edges_set = new HashMap<>();
            HashMap<Long, HashMap<String, Object>> bbs_dict = new HashMap<>();
            ArrayList<PcodeBlockBasic> bbs = hfunc.getBasicBlocks();
            for (PcodeBlockBasic bb: bbs) {
                nodes_set.add(bb.getStart().getOffset());
                HashMap<String, Object> bb_info = new HashMap<>();
                ArrayList<Long> bb_heads = new ArrayList<>();
                ArrayList<String> bb_menms = new ArrayList<>();
                ArrayList<String> bb_disasm = new ArrayList<>();
                Iterator<PcodeOp> insn = bb.getIterator();
                while(insn.hasNext()) {
                    PcodeOp i = insn.next();
                    bb_heads.add(i.getSeqnum().getTarget().getOffset());
                    bb_menms.add(i.getMnemonic());
                    bb_disasm.add(i.toString());
                }
//                bb_info.put("bb_heads", bb_heads);
                bb_info.put("bb_mnems", bb_menms);
//                bb_info.put("bb_disasm", bb_disasm);
                bbs_dict.put(bb.getStart().getOffset(), bb_info);
                for (int i=0;i<bb.getOutSize();i++) {
                    PcodeBlockBasic bb_succ = (PcodeBlockBasic) bb.getOut(i);
                    if (bb_succ!=null) {
                        HashSet<Long> target = edges_set.getOrDefault(bb_succ.getStart().getOffset(), new HashSet<>());
                        target.add(bb_succ.getStart().getOffset());
                        edges_set.put(bb.getStart().getOffset(), target);
                    }
                }
            }
            JSONArray edges_list = new JSONArray();
            for (Long src: edges_set.keySet()) {
                for (Long dst: edges_set.get(src)) {
                    JSONArray edge = new JSONArray();
                    edge.put(src);
                    edge.put(dst);
                    edges_list.put(edge);
                }
            }
            out.put("nodes", nodes_set);
            out.put("edges", edges_list);
            out.put("basic_blocks", bbs_dict);
            return out;
        }
    }
}
