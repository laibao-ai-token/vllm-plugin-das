# dsv4.1f 单 P 优化 · C01–C38 尝试索引（2026-11-30）

由 `workspace/issue/decisions-20261130.tsv` 生成，列出全部 38 条尝试及其在 git 中的落点。

- 分支 `agent/e2e-prefill-20261130`（vllm-hcu，从 `f0a4eb8` 起，快照 tag `agent/e2e-prefill-20261130-snapshot`）：8 条保留层 cherry-pick（标题为 `perf(...)`）、29 条 `experiment(Cxx)`（其中 19 条后接 `Revert`）、1 条 B00 基线记录。
- `C02` 只存在于 **adapter-das** 仓 `0fe8117`，不在本分支（跨仓，无法放进 vllm-hcu）。
- 主线 `release_dsv41-flash_20261129_v0330` 只有 8 条保留层（vllm-hcu）+ C02（adapter-das）。

| C 编号 | 结论 | git 落点 | P95 (ms) | Δ |
|---|---|---|---:|---|
| B00 | 基线复核 | exp 分支空提交 | 24576.807268 | -0.041251% |
| C01 | ✅ 保留 | vllm-hcu `1c32344`（本分支 cherry-pick） | 24258.283570 | -1.296034% |
| C02 | ✅ 保留 | **adapter-das** `0fe8117` | 23943.830184 | -1.296272% |
| C03 | ✅ 保留 | vllm-hcu `1aa4c47`（本分支 cherry-pick） | 23381.679446 | -2.347790% |
| C04 | reverted | exp `613a4f4b8` | 23250.977462 | -0.558993% |
| C05 | ✅ 保留 | vllm-hcu `3117a4d`（本分支 cherry-pick） | 22818.619153 | -2.408126% |
| C06 | reverted | exp `9dac1e22a` | 22898.768304 | +0.351245% |
| C07 | eligible_under_2pc | exp `1e950a9bf` | 22455.086183 | -1.593142% |
| C08 | reverted | exp `7b9dbf8d3` | 23742.156016 | +4.047295% |
| C09 | reverted | exp `f515287ab` | 22592.307451 | -0.991785% |
| C10 | reverted_stall | exp `3ca412a40` | NA | NA |
| C11 | reverted | exp `4a85cdbba` | 26440.093143 | +15.870697% |
| C12 | reverted | exp `195a915d8` | 25428.519592 | +11.437591% |
| C13 | ✅ 保留 | vllm-hcu `c67de4b`（本分支 cherry-pick） | 21431.494724 | -6.078915% |
| C14 | reverted | exp `447e1c806` | 22045.134954 | +2.863264% |
| C15 | reverted_stall | exp `a74546f8d` | NA | NA |
| C16 | reverted | exp `4aed0fde2` | 21710.082111 | +1.299897% |
| C17 | eligible_under_2pc | exp `d04723156` | 20847.494160 | -2.724964% |
| C18 | reverted | exp `ad8f06fca` | 21384.170956 | -0.220814% |
| C19 | reverted_stall | exp `8000fd03f` | NA | NA |
| C20 | reverted | exp `864df268f` | 21291.448444 | -0.653460% |
| C21 | reverted_dangerous | exp `3cb85d33f` | NA | NA |
| C22 | reverted_dangerous | exp `6a1744e0e` | NA | NA |
| C23 | reverted | exp `351a43bfe` | 21775.990257 | +1.607427% |
| C24 | reverted | exp `055a20c74` | 21397.786945 | -0.157282% |
| C25 | eligible_under_2pc | exp `a76cfb55c` | 21164.374448 | -1.246391% |
| C26 | invalid_no_mechani | exp `3747d43da` | 21414.511573 | -0.079244% |
| C27 | reverted | exp `2eed35dcd` | 21492.195182 | +0.283230% |
| C28 | ✅ 保留 | vllm-hcu `1b493dd`（本分支 cherry-pick） | 20825.483006 | -2.827669% |
| C29 | ✅ 保留 | vllm-hcu `9c7a12a`（本分支 cherry-pick） | 20487.896798 | -1.621025% |
| C30 | ✅ 保留 | vllm-hcu `4018421`（本分支 cherry-pick） | 20206.293003 | -1.374489% |
| C31 | reverted | exp `65a302a65` | 20097.704075 | -0.537402% |
| C32 | reverted | exp `db34989b5` | 20148.172109 | -0.287638% |
| C33 | reverted | exp `2f487f3c5` | 20102.448012 | -0.513924% |
| C34 | reverted | exp `5dd4d5386` | 20373.669371 | +0.828338% |
| C35 | reverted | exp `05b5fc116` | 20941.187312 | +3.636958% |
| C36 | reverted | exp `1699910d9` | 20243.436964 | +0.183824% |
| C37 | ✅ 保留 | vllm-hcu `7e126d3`（本分支 cherry-pick） | 19787.036650 | -2.074880% |
| C38 | blocked_resource_b | exp `e13eada81` | NA | NA |
