# External Java dependencies

The earlier artifact committed three binary JARs without a complete dependency
lockfile or verified redistribution notices. They are deliberately omitted from
the code-only release. Their historical identities are recorded only to support
author-side reconstruction:

| Historical filename | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| `error_prone_annotations-2.10.0.jar` | 15,992 | `a249d4d25dfb86d41e6c82fc335df580189f0c9feeabdc53233fc1e5060724a1` |
| `java-json.jar` | 84,697 | `25e4dd996ce4a22b8e146fc8804671b27216cc0acfe8f9229373d8b0a438321e` |
| `javimmutable-collections-2.4.1.jar` | 424,313 | `6ca68d7b3250cb9f89111e34f54c759947de29f4803b73f3f02c374e289bfde0` |

Before enabling a source build, replace these ad-hoc binaries with declared,
pinned dependencies obtained from authoritative sources, preserve their
licenses/notices, and document the build command. Do not redistribute the
historical JAR files merely because their hashes are known.
