# Security

DeltaFTScan is a local file inspection prototype. It parses supported weight formats and reads model cards as data. It has no model downloader or inference runner. It does not import model code, deserialize pickle objects, or render chat templates. File inventory can read raw bytes to identify and hash files. Pattern matches in a template are indicators for review.

Run scans of downloaded artifacts in a low-privilege environment with restricted filesystem access, no network, and resource limits. The CLI has no built-in sandbox. Use a dedicated local input directory containing regular files and backed by storage you control. Keep the inputs read-only during the scan and write reports to a separate directory. Local model folders can contain links to files elsewhere, and parser or numerical workloads can exhaust resources. Use `--delta-json` only with a report you produced and trust. Its sample of tensor hashes checks association with the input files and provides no evidence of the cached report's integrity.

Both reports can include paths, hashes, file names, and verbatim card excerpts. Review them before sharing. For a published result, record the exact input revisions, tool version, command, and coverage. State the measurement and the evidence behind it. For example, write “Four matched matrices showed a low-rank update above the storage noise threshold. The extracted card claims did not mention that update.” Reserve behavioral conclusions for independent behavioral evidence.

Report suspected vulnerabilities in DeltaFTScan using GitHub private vulnerability reporting when available. Include the version, affected command, and impact. Use synthetic inputs and share sensitive material privately.
