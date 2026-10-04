# IDA Pro microcode lifting (M-CFG / M-LSFG / A-BDG disasm)

Used in the paper for IDA Hex-Rays microcode graphs. Requires IDA Pro 9.0
with Hex-Rays.

```bash
export IDA_PATH=/path/to/idapro-9.0/idat64
python3 generate_idbs.py --db1
python3 generate_idbs.py --db2
```

`--dbvuln` is the historical Cisco Talos six-binary smoke set, not Dataset-3.
If you need Dataset-3 IDBs, use `../ida-asm/generate_idbs.py --db3` and then
run the microcode CLIs on `IDBs/Dataset-3`.

Scripts:

- `IDA_acfg_microcode/` — M-CFG
- `IDA_lsfg_microcode/` — M-LSFG
- `IDA_bdg_disasm/` — BDG-oriented disassembly
