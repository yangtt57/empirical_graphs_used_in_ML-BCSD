# External Java dependencies

This code-only release does not ship JARs. The historical files used in the
author build were:

| Historical filename | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| `error_prone_annotations-2.10.0.jar` | 15,992 | `a249d4d25dfb86d41e6c82fc335df580189f0c9feeabdc53233fc1e5060724a1` |
| `java-json.jar` | 84,697 | `25e4dd996ce4a22b8e146fc8804671b27216cc0acfe8f9229373d8b0a438321e` |
| `javimmutable-collections-2.4.1.jar` | 424,313 | `6ca68d7b3250cb9f89111e34f54c759947de29f4803b73f3f02c374e289bfde0` |

Obtain replacements from Maven Central (or the forthcoming data/tool bundle),
keep their licenses, and do not commit the binaries merely because the hashes
are known. Suggested coordinates to start from:

- `com.google.errorprone:error_prone_annotations:2.10.0`
- `org.json:json` (modern replacement for the legacy `java-json.jar`; verify API compatibility before swapping)
- `org.javimmutable:javimmutable-collections:2.4.1`

There is no Gradle/Maven project file in this directory yet. Point Ghidra's
script classpath at `src/` plus the three JARs, then run `lifter.py` with
`MLBCSD_DATA_ROOT` and `GHIDRA_HOME` set.

P-code graph construction is used for P-CFG, P-DFG, P-DDSG, P-PDG, and P-SOG.
`GlobalState.java` still contains a "MIPS not supported" note for an unused
abstract-interpreter path; confirm Ghidra P-code export on MIPS binaries
before claiming a local MIPS rebuild matches Dataset-1.
