# purr-kit

<p align="center">
  <a href="README.md">English</a> ·
  <a href="README_CN.md">简体中文</a>
</p>

> 给有爪子的 agent 的一套小工具。

`purr-kit` 是一个 Rust SDK，给那些自己组装 agent 的应用用。它覆盖四件事：调用模型、描述并执行
工具、限制工具能接触什么、提供可复用的说明。

它没有循环、没有守护进程、没有存储、也没有会话。对话归应用所有，什么时候调模型、什么时候
跑工具，由应用决定。

一个 crate：核心是你总会拿到的那部分，实现由你选择开启。`default = []` 意味着核心只需要三个
依赖；一个实现就是一个你亲手写下的 feature 名字，没写下的那个不在你的依赖图里。实现放在它服务的
能力内部——`inference/driver/`、`sandbox/host/`、`skill/index/`——所以驱动绑的是供应商，沙箱宿主
绑的是平台，两者互不渗漏。

目前真正带着九个实现：`skill-directory`，从 `SKILL.md` 目录读出的一份目录册；`openai`，走
OpenAI responses 面回答一个文本回合、在图像端点上生成或修改一张图、在音频端点合成语音或
转写一段录音、在 `POST /embeddings` 上把一批文档变成向量、在 `POST /decisions` 上把一批带类型的
问题变成判定的驱动；`anthropic`，走 `POST /v1/messages` 回答一次对话（一次性或流式）、
带工具调用、也带回放所需的思考的驱动；`sandbox-local`，一个沙箱宿主：它启动一个真实进程，
给它一份白名单环境变量，按游标读它的输出，也能杀掉它——但它不限制任何东西，而这它是说出来的，
不是装出来的；`sandbox-bwrap`，第二个宿主：它把读、写挂载、一个空根文件系统和一个网络命名空间
交给 bubblewrap，并通过一个 Unix socket 上的宿主侧代理实现 `AllowList` 与 `Proxy`——读或写列表
留空就是整个宿主，只读或可写，因为 `Files` 说空列表就是这个意思；`sandbox-seatbelt`，macOS 宿主：
它把 `(deny default)` 加读写子路径组成的策略交给 `sandbox-exec`，并让同一个代理走一个环回端口——
端口写在策略里，令牌由每个边界自己抽——因为 macOS 上没有把 Unix socket 桥出来的 `socat`；以及 `mcp`，
把一个 MCP 服务器当作工具来源来用：子进程、一对流或一个 Streamable HTTP 端点；`sandbox-remote`，
边界在连接另一头的沙箱宿主，以及 `sandbox-serve`，把那边的边界放上去的端点——同一套 HTTP/1.1 协议
的两半，所以在这台机器上打开的 `Sandbox` 和跨一个 socket 打开的 `Sandbox` 由同一份代码驱动。
这九个都是 feature：实现绑的是这个 crate 之外的东西，对沙箱相关的 feature 和 MCP 来源来说那个东西里
就有一个运行时，所以启用它们就意味着跑在 tokio 上。`sandbox-bwrap` 还需要外部的 `bwrap` 二进制；`AllowList` 或 `Proxy`
还需要边界内有 `socat`。它只为 Linux 目标编译：命名空间、挂载和 `bwrap` 本身都是内核的东西。
`sandbox-seatbelt` 需要平台自己的 `sandbox-exec`，打开边界时会先探测它，并且只为 macOS 编译：
别的平台不带上一个拒绝每一次会话的宿主，而是什么都不带。`tracing` 是第十个 feature：它不启用任何实现，
只打开这个 crate 对自己工作发出的事件，而没有它时，每一条事件都展开成空。

## 模块

| 模块        | 里面是什么                                                                                                                                                                                                                                                                       |
| ----------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `error`     | 一种错误形状，带一个指向请求具体位置的坐标。                                                                                                                                                                                                                                     |
| `message`   | `Message`、`Content`、`Part`、`ToolCall`、`ToolResult`、`ToolName`、`ToolDefinition`。                                                                                                                                                                                           |
| `inference` | 模型身份、能力与上限、调用形状、流式事件，以及随答案返回的账目。                                                                                                                                                                                                                 |
| `sandbox`   | 边界及其四个维度、后端能强制执行什么，以及它跑的那些会话。在 `sandbox-serve` 与 `sandbox-remote` 后面，是端点与客户端共说的那套协议，以及端点为每条连接作答所用的 `Identity`。                                                                                                   |
| `tool`      | `Tool`、`Registry`、`Binding`、`CapSet`、`CapabilitySlot`：真正执行的那一半。`ToolIndex`、`Lexical`：目录大到放不进 prompt 时怎么找一个。`Source`、`Refresh`：这些工具从哪来。`Described`：描述由调用方自己写的工具。`Mcp`：一个作为来源的 MCP 服务器，藏在 `mcp` feature 后面。 |
| `search`    | `Query`、`Document`、`Bm25`：一个问题、一个待排序的东西，以及名字与描述上的 Okapi BM25。                                                                                                                                                                                         |
| `skill`     | `Skill`、`SkillName`、`SkillMeta`、`SkillIndex`、`Sources`：小而可发现的说明。                                                                                                                                                                                                   |
| `tracing`   | 遥测层，crate 内部使用：`event!` 与 `span!` 两个宏，以及决定什么能成为一条事件的三条规则。`tracing` 特性关闭时为空。                                                                                                                                                             |

依赖只有一个方向：

```text
error ← message ← inference ← tool
             ↖        sandbox ←┘
              ↖       skill  ←┘
                 search ←┘
```

除了你自己的代码，没有东西依赖 `tool`，所以它下面的每一层都能脱离它使用。`search` 在所有模块之下，
不依赖任何东西：它只给一个名字和一段描述排序，并不知道它们描述的是什么。

## 不包含什么

没有循环、没有存储、没有会话服务，也没有工具：工具是你自己的代码，这个 crate 提供跑工具的机制而
不提供任何工具。驱动有两个——`openai`，覆盖一个供应商的几个端点；以及 `anthropic`，覆盖那个
供应商唯一算得上「一次对话」的端点——都藏在 feature 后面，代码属于 `inference/driver/`，
挨着它们实现的那些 trait。沙箱宿主有四个——`sandbox-local`，启动一个进程、不限制任何东西；`sandbox-bwrap`，把读、写根
目录和一个网络命名空间交给 bubblewrap；`sandbox-seatbelt`，把读、写子路径交给一份 macOS
Seatbelt 策略；以及 `sandbox-remote`，自己什么也不限制，端点报什么它就报什么——各自藏在自己的
feature 后面，因为跑一个会话需要 tokio 运行时。工具来源也有一个——`mcp`：它通过
子进程、一对流或一个 Streamable HTTP 端点连到一个服务器，并用应用自己的来源所用的同一个 `Source`
接缝把它的工具列出来。

## 类型放哪

**声明式类型放 `message`，可执行代码放 `tool`。** `ToolDefinition` 和 `ToolName` 和消息放在
一起，因为两者都是模型读的输入。放在这里还避免了一个循环依赖：`inference` 需要
`ToolDefinition`，而工具可能会调模型，如果从 `tool` 里指名它，两个模块就会互相依赖。

**依赖只向下。** `inference` 不知道谁在调它，`sandbox` 不知道工具是什么，`skill` 不知道
自己从哪里挂载。

## 为什么没有循环

允许几轮、工具调用是否并行、什么时候停，这些都是应用的策略。用 `ModelRequest`、
`GenerateResponse`、`ToolResult` 拼出循环只需要几十行，而每个应用对这些问题的答案都不同。

## 延伸阅读

完整布局与这样划分的理由见
[docs/CN/architecture.md](https://github.com/purrworks/purr-kit/blob/main/docs/CN/architecture.md)，
各版本之间的变化见 [CHANGELOG.md](https://github.com/purrworks/purr-kit/blob/main/CHANGELOG.md)。

## 状态

`0.1.0-rc.1`，第一个候选版本。在 `0.1.0` 之前，模块名与形状仍可能变动；在单个 crate 里移动类型
只是重新导出。

由 [purrworks](https://github.com/purrworks) 构建。
