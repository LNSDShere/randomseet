# Mandatory checkpoint rule

At the end of each completed work unit and before every chat switch/context-limit risk:

- Create a new uniquely named ZIP; never overwrite an earlier checkpoint.
- Include all current specs, source, tests, drivers, aggregators, results, raw JSON, logs, research notes, decisions, unresolved questions, and environment/version details.
- Include all historical source/results unchanged.
- Include a SHA-256 manifest for every included file except the manifest itself.
- Keep an extracted copy alongside the ZIP.
- Test ZIP integrity and verify every manifest checksum.
- Report exact archive path/name, size, file count, SHA-256, missing files/issues, and current next action.
- Never say complete if archive creation or verification failed.
