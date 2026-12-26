# 逐章深写对照

由 `python tools/check_depth.py --write-report` 生成。统计去掉 fenced code block 后的中文汉字，含标题、表格和习题答案。篇幅是审稿线索，不是质量证明；教学标准见 [DEPTH_STANDARD](DEPTH_STANDARD.md)。

初版快照：`0f6a672e50715a724da3e4d57c474ec66c627758`。目标版本：1.2.0。

统计 103 篇；当前合计 1,316,526 汉字；未达到本轮最低篇幅 0 篇。

| 章节 | 初版 | 当前 | 本轮下限 | 篇幅检查 |
|---|---:|---:|---:|---|
| [books/00-foundations/01-environment-and-learning.md](../books/00-foundations/01-environment-and-learning.md) | 2097 | 9328 | 8000 | 达到 |
| [books/00-foundations/02-files-paths-and-encoding.md](../books/00-foundations/02-files-paths-and-encoding.md) | 1873 | 13400 | 12000 | 达到 |
| [books/00-foundations/03-shell-pipes-and-text.md](../books/00-foundations/03-shell-pipes-and-text.md) | 1598 | 12785 | 12000 | 达到 |
| [books/00-foundations/04-processes-permissions-environment.md](../books/00-foundations/04-processes-permissions-environment.md) | 1781 | 12863 | 12000 | 达到 |
| [books/00-foundations/05-network-ssh-http-json.md](../books/00-foundations/05-network-ssh-http-json.md) | 1889 | 12965 | 12000 | 达到 |
| [books/00-foundations/06-python-values-control-functions.md](../books/00-foundations/06-python-values-control-functions.md) | 1864 | 12988 | 12000 | 达到 |
| [books/00-foundations/07-modules-objects-iterators.md](../books/00-foundations/07-modules-objects-iterators.md) | 1948 | 12580 | 12000 | 达到 |
| [books/00-foundations/08-files-exceptions-sqlite.md](../books/00-foundations/08-files-exceptions-sqlite.md) | 1990 | 12606 | 12000 | 达到 |
| [books/00-foundations/09-testing-debugging-and-quality.md](../books/00-foundations/09-testing-debugging-and-quality.md) | 1929 | 12476 | 12000 | 达到 |
| [books/00-foundations/10-cli-logging-and-interfaces.md](../books/00-foundations/10-cli-logging-and-interfaces.md) | 1728 | 8357 | 8000 | 达到 |
| [books/00-foundations/11-concurrency-async-and-cancellation.md](../books/00-foundations/11-concurrency-async-and-cancellation.md) | 1847 | 12470 | 12000 | 达到 |
| [books/00-foundations/12-git-from-snapshots-to-contribution.md](../books/00-foundations/12-git-from-snapshots-to-contribution.md) | 2006 | 12511 | 12000 | 达到 |
| [books/00-foundations/13-docker-images-containers-volumes.md](../books/00-foundations/13-docker-images-containers-volumes.md) | 2122 | 12582 | 12000 | 达到 |
| [books/00-foundations/14-math-numpy-and-numerics.md](../books/00-foundations/14-math-numpy-and-numerics.md) | 2043 | 13275 | 12000 | 达到 |
| [books/00-foundations/15-project-log-analysis-cli.md](../books/00-foundations/15-project-log-analysis-cli.md) | 2178 | 8557 | 8000 | 达到 |
| [books/00-foundations/16-project-task-service.md](../books/00-foundations/16-project-task-service.md) | 2514 | 8611 | 8000 | 达到 |
| [books/01-agent-engineering/01-loop.md](../books/01-agent-engineering/01-loop.md) | 2299 | 11142 | 10000 | 达到 |
| [books/01-agent-engineering/02-protocols.md](../books/01-agent-engineering/02-protocols.md) | 2195 | 10449 | 10000 | 达到 |
| [books/01-agent-engineering/03-tools.md](../books/01-agent-engineering/03-tools.md) | 2173 | 14703 | 14000 | 达到 |
| [books/01-agent-engineering/04-state-events.md](../books/01-agent-engineering/04-state-events.md) | 2399 | 14442 | 14000 | 达到 |
| [books/01-agent-engineering/05-streaming.md](../books/01-agent-engineering/05-streaming.md) | 1986 | 14389 | 14000 | 达到 |
| [books/01-agent-engineering/06-reliability.md](../books/01-agent-engineering/06-reliability.md) | 2235 | 14344 | 14000 | 达到 |
| [books/01-agent-engineering/07-context.md](../books/01-agent-engineering/07-context.md) | 2170 | 14494 | 14000 | 达到 |
| [books/01-agent-engineering/08-workspaces.md](../books/01-agent-engineering/08-workspaces.md) | 2148 | 10540 | 10000 | 达到 |
| [books/01-agent-engineering/09-concurrency.md](../books/01-agent-engineering/09-concurrency.md) | 2071 | 10397 | 10000 | 达到 |
| [books/01-agent-engineering/10-durability.md](../books/01-agent-engineering/10-durability.md) | 2569 | 14494 | 14000 | 达到 |
| [books/01-agent-engineering/11-workflows.md](../books/01-agent-engineering/11-workflows.md) | 2083 | 14383 | 14000 | 达到 |
| [books/01-agent-engineering/12-multi-agent.md](../books/01-agent-engineering/12-multi-agent.md) | 2028 | 10346 | 10000 | 达到 |
| [books/01-agent-engineering/13-evaluation.md](../books/01-agent-engineering/13-evaluation.md) | 2156 | 14423 | 14000 | 达到 |
| [books/01-agent-engineering/14-coding-agent.md](../books/01-agent-engineering/14-coding-agent.md) | 2141 | 10470 | 10000 | 达到 |
| [books/01-agent-engineering/15-integrations.md](../books/01-agent-engineering/15-integrations.md) | 2224 | 15872 | 14000 | 达到 |
| [books/02-retrieval-memory-graphs/01-evidence-and-retrieval.md](../books/02-retrieval-memory-graphs/01-evidence-and-retrieval.md) | 2480 | 10526 | 10000 | 达到 |
| [books/02-retrieval-memory-graphs/02-chunking-and-identities.md](../books/02-retrieval-memory-graphs/02-chunking-and-identities.md) | 2192 | 10439 | 10000 | 达到 |
| [books/02-retrieval-memory-graphs/03-bm25-from-counts.md](../books/02-retrieval-memory-graphs/03-bm25-from-counts.md) | 1928 | 14418 | 14000 | 达到 |
| [books/02-retrieval-memory-graphs/04-vectors-and-indexes.md](../books/02-retrieval-memory-graphs/04-vectors-and-indexes.md) | 3899 | 15107 | 14000 | 达到 |
| [books/02-retrieval-memory-graphs/05-hybrid-rerank-evaluation.md](../books/02-retrieval-memory-graphs/05-hybrid-rerank-evaluation.md) | 2073 | 14570 | 14000 | 达到 |
| [books/02-retrieval-memory-graphs/06-rag-and-citations.md](../books/02-retrieval-memory-graphs/06-rag-and-citations.md) | 2202 | 14440 | 14000 | 达到 |
| [books/02-retrieval-memory-graphs/07-query-planning-and-multihop.md](../books/02-retrieval-memory-graphs/07-query-planning-and-multihop.md) | 1999 | 10338 | 10000 | 达到 |
| [books/02-retrieval-memory-graphs/08-ingestion-access-lifecycle.md](../books/02-retrieval-memory-graphs/08-ingestion-access-lifecycle.md) | 2528 | 14496 | 14000 | 达到 |
| [books/02-retrieval-memory-graphs/09-memory-lifecycle.md](../books/02-retrieval-memory-graphs/09-memory-lifecycle.md) | 2394 | 14359 | 14000 | 达到 |
| [books/02-retrieval-memory-graphs/10-knowledge-graphs.md](../books/02-retrieval-memory-graphs/10-knowledge-graphs.md) | 1780 | 14423 | 14000 | 达到 |
| [books/02-retrieval-memory-graphs/11-graph-rag-and-global-questions.md](../books/02-retrieval-memory-graphs/11-graph-rag-and-global-questions.md) | 2117 | 14396 | 14000 | 达到 |
| [books/02-retrieval-memory-graphs/12-agentic-retrieval.md](../books/02-retrieval-memory-graphs/12-agentic-retrieval.md) | 2012 | 14477 | 14000 | 达到 |
| [books/02-retrieval-memory-graphs/13-two-capstone-projects.md](../books/02-retrieval-memory-graphs/13-two-capstone-projects.md) | 2141 | 10328 | 10000 | 达到 |
| [books/02-retrieval-memory-graphs/14-open-source-reading-and-frontiers.md](../books/02-retrieval-memory-graphs/14-open-source-reading-and-frontiers.md) | 2646 | 11085 | 10000 | 达到 |
| [books/03-model-architectures/01-tokens-tensors.md](../books/03-model-architectures/01-tokens-tensors.md) | 2090 | 11159 | 10000 | 达到 |
| [books/03-model-architectures/02-gradients-training.md](../books/03-model-architectures/02-gradients-training.md) | 1822 | 14953 | 14000 | 达到 |
| [books/03-model-architectures/03-attention.md](../books/03-model-architectures/03-attention.md) | 1816 | 14772 | 14000 | 达到 |
| [books/03-model-architectures/04-original-transformer.md](../books/03-model-architectures/04-original-transformer.md) | 1898 | 14676 | 14000 | 达到 |
| [books/03-model-architectures/05-dense-decoder.md](../books/03-model-architectures/05-dense-decoder.md) | 1864 | 14645 | 14000 | 达到 |
| [books/03-model-architectures/06-kv-gqa.md](../books/03-model-architectures/06-kv-gqa.md) | 1741 | 14743 | 14000 | 达到 |
| [books/03-model-architectures/07-latent-attention.md](../books/03-model-architectures/07-latent-attention.md) | 1704 | 10868 | 10000 | 达到 |
| [books/03-model-architectures/08-moe.md](../books/03-model-architectures/08-moe.md) | 1727 | 14562 | 14000 | 达到 |
| [books/03-model-architectures/09-sparse-attention.md](../books/03-model-architectures/09-sparse-attention.md) | 1912 | 10959 | 10000 | 达到 |
| [books/03-model-architectures/10-linear-attention.md](../books/03-model-architectures/10-linear-attention.md) | 1731 | 14556 | 14000 | 达到 |
| [books/03-model-architectures/11-state-space.md](../books/03-model-architectures/11-state-space.md) | 1765 | 14686 | 14000 | 达到 |
| [books/03-model-architectures/12-hybrid-residuals.md](../books/03-model-architectures/12-hybrid-residuals.md) | 2175 | 15003 | 14000 | 达到 |
| [books/03-model-architectures/13-quantization.md](../books/03-model-architectures/13-quantization.md) | 1750 | 10551 | 10000 | 达到 |
| [books/03-model-architectures/14-training-modalities.md](../books/03-model-architectures/14-training-modalities.md) | 2029 | 11485 | 10000 | 达到 |
| [books/03-model-architectures/15-tiny-language-model.md](../books/03-model-architectures/15-tiny-language-model.md) | 1845 | 10597 | 10000 | 达到 |
| [books/03-model-architectures/16-architecture-study.md](../books/03-model-architectures/16-architecture-study.md) | 2141 | 12283 | 10000 | 达到 |
| [books/03-model-architectures/18-loop-transformer.md](../books/03-model-architectures/18-loop-transformer.md) | 未纳入初版主章统计 | 10221 | 10000 | 达到 |
| [books/03-model-architectures/19-minimax-msa2.md](../books/03-model-architectures/19-minimax-msa2.md) | 未纳入初版主章统计 | 10670 | 10000 | 达到 |
| [books/03-model-architectures/20-architecture-axes.md](../books/03-model-architectures/20-architecture-axes.md) | 未纳入初版主章统计 | 10642 | 10000 | 达到 |
| [books/04-inference-systems/01-request-lifecycle.md](../books/04-inference-systems/01-request-lifecycle.md) | 2069 | 13802 | 13000 | 达到 |
| [books/04-inference-systems/02-scheduling.md](../books/04-inference-systems/02-scheduling.md) | 2112 | 13502 | 13000 | 达到 |
| [books/04-inference-systems/03-paged-kv.md](../books/04-inference-systems/03-paged-kv.md) | 2045 | 13439 | 13000 | 达到 |
| [books/04-inference-systems/04-prefix-cache.md](../books/04-inference-systems/04-prefix-cache.md) | 1908 | 13578 | 13000 | 达到 |
| [books/04-inference-systems/05-preemption-cancellation.md](../books/04-inference-systems/05-preemption-cancellation.md) | 2025 | 13506 | 13000 | 达到 |
| [books/04-inference-systems/06-runner-backends.md](../books/04-inference-systems/06-runner-backends.md) | 1652 | 13473 | 13000 | 达到 |
| [books/04-inference-systems/07-sampling-streaming.md](../books/04-inference-systems/07-sampling-streaming.md) | 1667 | 10264 | 9000 | 达到 |
| [books/04-inference-systems/08-measurement.md](../books/04-inference-systems/08-measurement.md) | 1729 | 9467 | 9000 | 达到 |
| [books/04-inference-systems/09-source-reading.md](../books/04-inference-systems/09-source-reading.md) | 1916 | 13710 | 13000 | 达到 |
| [books/04-inference-systems/10-parallelism.md](../books/04-inference-systems/10-parallelism.md) | 1699 | 13527 | 13000 | 达到 |
| [books/04-inference-systems/11-pd-disaggregation.md](../books/04-inference-systems/11-pd-disaggregation.md) | 1668 | 13521 | 13000 | 达到 |
| [books/04-inference-systems/12-numerics-determinism.md](../books/04-inference-systems/12-numerics-determinism.md) | 1839 | 9709 | 9000 | 达到 |
| [books/04-inference-systems/13-capacity.md](../books/04-inference-systems/13-capacity.md) | 1518 | 9689 | 9000 | 达到 |
| [books/04-inference-systems/14-diagnostics.md](../books/04-inference-systems/14-diagnostics.md) | 1731 | 9566 | 9000 | 达到 |
| [books/04-inference-systems/15-hardware-labs.md](../books/04-inference-systems/15-hardware-labs.md) | 2055 | 9737 | 9000 | 达到 |
| [books/04-inference-systems/16-capstones.md](../books/04-inference-systems/16-capstones.md) | 2099 | 11349 | 9000 | 达到 |
| [books/04-inference-systems/17-source-workbook.md](../books/04-inference-systems/17-source-workbook.md) | 4365 | 14191 | 13000 | 达到 |
| [books/04-inference-systems/18-state-workbook.md](../books/04-inference-systems/18-state-workbook.md) | 4486 | 13983 | 13000 | 达到 |
| [books/04-inference-systems/19-numeric-paged-kv.md](../books/04-inference-systems/19-numeric-paged-kv.md) | 2823 | 14311 | 13000 | 达到 |
| [books/05-kernels-hardware/01-addresses-layout.md](../books/05-kernels-hardware/01-addresses-layout.md) | 1570 | 14918 | 14000 | 达到 |
| [books/05-kernels-hardware/02-cpp-memory.md](../books/05-kernels-hardware/02-cpp-memory.md) | 1743 | 14860 | 14000 | 达到 |
| [books/05-kernels-hardware/03-cuda-execution.md](../books/05-kernels-hardware/03-cuda-execution.md) | 1410 | 14435 | 14000 | 达到 |
| [books/05-kernels-hardware/04-memory-hierarchy.md](../books/05-kernels-hardware/04-memory-hierarchy.md) | 1332 | 14436 | 14000 | 达到 |
| [books/05-kernels-hardware/05-reductions-normalization.md](../books/05-kernels-hardware/05-reductions-normalization.md) | 1221 | 14461 | 14000 | 达到 |
| [books/05-kernels-hardware/06-gemm.md](../books/05-kernels-hardware/06-gemm.md) | 1318 | 14373 | 14000 | 达到 |
| [books/05-kernels-hardware/07-online-attention.md](../books/05-kernels-hardware/07-online-attention.md) | 1486 | 14393 | 14000 | 达到 |
| [books/05-kernels-hardware/08-triton-model.md](../books/05-kernels-hardware/08-triton-model.md) | 1248 | 14385 | 14000 | 达到 |
| [books/05-kernels-hardware/09-triton-kernels.md](../books/05-kernels-hardware/09-triton-kernels.md) | 1388 | 14420 | 14000 | 达到 |
| [books/05-kernels-hardware/10-custom-ops-autograd.md](../books/05-kernels-hardware/10-custom-ops-autograd.md) | 1451 | 14645 | 14000 | 达到 |
| [books/05-kernels-hardware/11-quantized-kernels.md](../books/05-kernels-hardware/11-quantized-kernels.md) | 1338 | 10362 | 10000 | 达到 |
| [books/05-kernels-hardware/12-moe-grouped-gemm.md](../books/05-kernels-hardware/12-moe-grouped-gemm.md) | 1271 | 10438 | 10000 | 达到 |
| [books/05-kernels-hardware/13-streams-events-graphs.md](../books/05-kernels-hardware/13-streams-events-graphs.md) | 1416 | 10545 | 10000 | 达到 |
| [books/05-kernels-hardware/14-performance-method.md](../books/05-kernels-hardware/14-performance-method.md) | 1385 | 16636 | 10000 | 达到 |
| [books/05-kernels-hardware/15-compilation.md](../books/05-kernels-hardware/15-compilation.md) | 1546 | 15433 | 14000 | 达到 |
| [books/05-kernels-hardware/16-hopper-blackwell.md](../books/05-kernels-hardware/16-hopper-blackwell.md) | 1403 | 10550 | 10000 | 达到 |
| [books/05-kernels-hardware/17-warp-persistent-megakernel.md](../books/05-kernels-hardware/17-warp-persistent-megakernel.md) | 1558 | 10418 | 10000 | 达到 |
| [books/05-kernels-hardware/18-communication-capstone.md](../books/05-kernels-hardware/18-communication-capstone.md) | 1443 | 10480 | 10000 | 达到 |
| [projects/P1_EVIDENCE_AGENT.md](../projects/P1_EVIDENCE_AGENT.md) | 未纳入初版主章统计 | 18408 | 12000 | 达到 |
| [projects/P2_MODEL_RUNTIME.md](../projects/P2_MODEL_RUNTIME.md) | 未纳入初版主章统计 | 14931 | 12000 | 达到 |

## 重复段落审稿线索

仅列跨文档完全相同且至少含 120 个汉字的段落。共同定义可能需要重复，须结合上下文判断。近似重复和语义空泛仍需人工检查。

未检出满足此规则的跨文档完全重复段落。
