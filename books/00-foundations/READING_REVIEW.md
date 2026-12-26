# 读到哪一步卡住了

先选一行最像你遇到的问题，点进相应章节，试着在运行前写下答案。F01 至 F05 的短程序都在用实际现象解释命令和文件。第一次碰到较长的函数，可以同时打开 [F06](06-python-values-control-functions.md) 的开头和第八课，对照缩进、参数和返回值。学完 F08 后再回来看临时目录和异常处理。

| 章节 | 容易卡住的地方 | 对应练习和读法 |
|---|---|---|
| [F01](01-environment-and-learning.md) | 不知道两行代码和执行命令分别填在哪里 | 保存独立文件，分清 PowerShell 与 Bash 两条路线，把数值相加改成文字拼接。 |
| [F02](02-files-paths-and-encoding.md) | 一个汉字算几份，为什么长度不同 | 用 A 和中把位、字节、编码和换行逐个数出来，再读临时目录和缩进。 |
| [F03](03-shell-pipes-and-text.md) | 路径带空格，第二个参数去哪了 | 让 Python 列出 Bash 实际传入的各项，比较空字符串和缺少参数。 |
| [F04](04-processes-permissions-environment.md) | 看到错误输出就判断失败 | 跟踪父子进程、两路文字和退出状态，手算八进制读写权限。 |
| [F05](05-network-ssh-http-json.md) | 浏览器与远程窗口都写 127.0.0.1 | 先认机器，再把 JSON 文字还原成字典，依次制造三种不同错误。 |
| [F06](06-python-values-control-functions.md) | 每个词都认识，却读不懂缩进 | 按轮次追踪预算，再从类型说明读到分批函数的尾部和列表共享。 |
| [F07](07-modules-objects-iterators.md) | 分不清模块名和对象名，调用时不知 self 从哪来 | 查导入位置，把实例方法展开成带接收对象的调用。 |
| [F08](08-files-exceptions-sqlite.md) | 转换失败却沿用了上一行的数字 | 对照合法零与坏输入，再制造重复编号，验证一次事务到底撤掉哪些操作。 |
| [F09](09-testing-debugging-and-quality.md) | 两个测试都通过，平均值仍然算错 | 用总和为零的反例找出盲区，区分断言失败和除零异常。 |
| [F10](10-cli-logging-and-interfaces.md) | 两个横线开头的参数如何变成整数 | 重走四个字符串变成整数和分组结果的过程，测试缺值与非法值。 |
| [F11](11-concurrency-async-and-cancellation.md) | 写了函数调用，里面却还没打印 | 用两个独立程序追踪协程的开始时机和两个任务间的等待关系。 |
| [F12](12-git-from-snapshots-to-contribution.md) | 提交后为什么还有未提交的修改 | 对照工作区、暂存区和提交记录，按 1、2、3 三个版本推演。 |
| [F13](13-docker-images-containers-volumes.md) | 换容器以后，哪些内容还在 | 两份容器共用一个数据卷，再断开共享，看哪个路径读取失败。 |
| [F14](14-math-numpy-and-numerics.md) | 矩阵尺寸相同，结果却完全不同 | 先给轴命名，再转置和重排。第 10 节后补全循环、概率、导数、内存四题。 |
| [F15](15-project-log-analysis-cli.md) | 服务返回失败，日志算不算坏记录 | 逐行登记编号与错误位置，观察总数相同但错误行号改变的情况。 |
| [F16](16-project-task-service.md) | 请求重发会不会多建一项任务 | 区分请求的幂等键和任务编号，观察重复请求、键冲突和完成后的查询。 |

## 动手时打开哪一本工作簿

- [工作簿 A](WORKBOOK-01-from-empty-file-to-cli.md) 帮你分清运行自己的脚本和运行阶段答案，按窗口选择目录创建命令。
- [工作簿 B](WORKBOOK-02-from-state-to-http.md) 帮你用两台电脑的观察结果区分页面旧状态和服务当前状态。
- [工作簿 C](WORKBOOK-03-linux-diagnostic-lab.md) 帮你用工作目录和子 Shell 定位同名文件，先识别覆盖写入。
- [工作簿 D](WORKBOOK-04-reading-python-source.md) 帮你打印导入来源，填一张从命令行到 JSON 输出的调用表。
- [工作簿 E](WORKBOOK-05-math-by-hand-and-training.md) 帮你按人或按测验求平均，用常数行检查分母。

## 2026-12-26 的复查

对照 16 个主章与五本工作簿的入口、代码和练习，补上表中容易跳过的步骤。把 F12、F13、F14、F16 中位于章节中段的验收改成第一轮自查，提醒继续动手验证。

在 Linux、Python 3.12.16、NumPy 2.3.5 下，将此次新增的 27 段完整 Python 程序分别放进独立进程执行，逐一核对输出。另从仓库根目录运行 `python -m unittest discover -s tests -p 'test_foundations*.py' -q`，50 项测试通过。程序只用了 CPU，数据库练习使用内存。此轮没有实际进入 Windows、WSL 或远端服务器，没有启动 Docker。新增的子进程、Git 快照和容器状态练习各自的观察范围已写在相应章节。

[返回基础卷](README.md) · [此前的验证记录](VALIDATION.md)
