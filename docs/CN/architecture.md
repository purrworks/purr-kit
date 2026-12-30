# 架构

<p align="center">
  <a href="../architecture.md">English</a> ·
  <a href="architecture.md">简体中文</a>
</p>

purr-kit 是一个 SDK，给那些自己组装 agent 的应用用。它覆盖四件事：调用模型、描述并执行工具、
限制工具能接触什么、提供可复用的说明。

它没有循环、没有守护进程、没有存储、也没有会话。对话归应用所有，什么时候调模型、什么时候
跑工具，由应用决定。purr-kit 提供类型、seam，以及在调用方启用的 feature 里的实现——那些实现让
seam 真的能用。

## 接下来读什么

| 文件                                 | 回答什么问题                                                               |
| ------------------------------------ | -------------------------------------------------------------------------- |
| [docs/CN/sandbox.md](sandbox.md)     | 边界、守住边界的宿主、远端这一对，以及把一个沙箱服务出去从哪里开始。       |
| [docs/CN/tools.md](tools.md)         | 能力、注册表、工具进度、工具索引、`Described`，以及作为来源的 MCP 服务器。 |
| [docs/CN/skills.md](skills.md)       | `SKILL.md`、目录册、排序、重载与警告。                                     |
| [docs/CN/telemetry.md](telemetry.md) | 这个 crate 发出的事件，以及决定什么能成为一条事件的三条规则。              |

## 一个 crate，实现可选

这个 crate 刻意做成一个 crate，而不是 workspace。seam 和实现它的代码版本绑在一起，所以改
`Generator` 不会留下一个驱动停在同一个 trait 的旧版本上；在 1.0 之前，这比多一个 crate 换来的
独立性更值钱。

一个 crate 的代价是清单知道所有实现，而这份代价用 feature 而不是用依赖来付：

```toml
[features]
default = []
sandbox-local = ["dep:tokio"]
sandbox-bwrap = ["dep:http-body-util", "dep:hyper", "dep:hyper-util", "dep:tokio"]
sandbox-seatbelt = ["dep:http-body-util", "dep:hyper", "dep:hyper-util", "dep:tokio"]
sandbox-remote = ["dep:base64", "dep:reqwest", "dep:rustls", "dep:tokio"]
sandbox-serve = ["dep:base64", "dep:http-body-util", "dep:hyper", "dep:hyper-util", "dep:tokio"]
skill-directory = ["dep:yaml_serde"]
router-lua = ["dep:mlua"]
openai = ["dep:base64", "dep:sse-stream", "dep:futures-util", "dep:reqwest", "dep:rustls", "dep:tokio"]
# 第二个驱动指名的是同一批 crate：它们是任何走 HTTP 的驱动都需要的，不属于某一家供应商。
anthropic = ["dep:base64", "dep:sse-stream", "dep:futures-util", "dep:reqwest", "dep:rustls", "dep:tokio"]
# 第三个驱动指名的是同一批 crate，理由也一样：走 HTTP 的驱动需要它们，不是某一家供应商需要它们。
dashscope = ["dep:base64", "dep:sse-stream", "dep:futures-util", "dep:reqwest", "dep:rustls", "dep:tokio"]
# 第四个驱动出于同样的理由指名同一批 crate，加的是这家供应商的媒体面：
# H3 图像生成与编辑，以及 T2A 语音，整段或流式。
minimax = ["dep:base64", "dep:sse-stream", "dep:futures-util", "dep:reqwest", "dep:rustls", "dep:tokio"]
mcp = ["dep:base64", "dep:reqwest", "dep:rmcp", "dep:rustls", "dep:tokio", "rmcp/client", "rmcp/reqwest-tls-no-provider", "rmcp/transport-child-process", "rmcp/transport-streamable-http-client-reqwest"]
tracing = ["dep:tracing"]
```

`default = []` 是让上面那句话成立的关键：核心除了 `serde`、`serde_json`、`async-trait` 什么都
不需要，而每个实现都是调用方亲手写下的名字。`tests/core_dependencies.rs` 守住这个主张：必需依赖
恰好是那三个，且每个可选依赖都能通过 `dep:` 被打开，所以没有一个能躺在清单里没人能启用。`dep:`
还意味着没启用的实现根本不在依赖图里，所以 `cargo tree` 回答"我引入了什么"时不需要加限定语。

实现在它服务的能力**内部**，每个能力一个子目录——因为读者就是去那里找，也因为一个驱动和一个
沙箱宿主彼此无话可说：

| 目录                | 绑定什么                           | 例子                                                                                                                                                                                                                                                                                                                                                                                                         |
| ------------------- | ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `inference/driver/` | 供应商，经过网络                   | 某个模型供应商的 HTTP 客户端                                                                                                                                                                                                                                                                                                                                                                                 |
| `inference/router/` | 开启 `router-lua` 时是一段脚本策略 | `LuaPolicy`：用 Lua 写的 `RoutingPolicy`，只带纯标准库                                                                                                                                                                                                                                                                                                                                                       |
| `sandbox/host/`     | 平台，经过操作系统                 | `supervisor`：每个宿主共享的那一半（`managed`：寿命与边界的出站传输相同的管理器）；`proxy`：宿主侧出站代理的策略、解析与中继；`local`：不做任何限制的宿主；`bwrap`：由 bubblewrap 画挂载与网络命名空间的宿主（`proxy`：代理的 Unix 传输，`socat` 桥接的那个 socket）；`seatbelt`：由 macOS Seatbelt 画策略的宿主（`loopback`：代理的环回传输，只有边界自己抽的令牌才打得开）；`remote`：连接另一头的一个边界 |
| `sandbox/proto/`    | 沙箱线协议的词汇                   | 端点与客户端共同序列化的形状，不含任何传输                                                                                                                                                                                                                                                                                                                                                                   |
| `sandbox/serve/`    | 一条被接受的连接，走 HTTP/1.1      | `Endpoint`：一个 `Sandbox` 回答的路由，每条连接作为一种 `Identity` 作答                                                                                                                                                                                                                                                                                                                                      |
| `skill/index/`      | 指令存放的地方                     | 一个装着 `SKILL.md` 的目录                                                                                                                                                                                                                                                                                                                                                                                   |
| `tool/mcp/`         | 一套协议，经过管道或网络           | `Mcp`：一个服务器的工具，作为 `Source`                                                                                                                                                                                                                                                                                                                                                                       |

`supervisor` 是宿主中与限制无关的那一半：它启动进程、按游标保留输出、回收退出并管理生命周期；
一个宿主只提供自己能强制执行什么，以及它的限制怎样包在 argv 前面，此外什么都没有——`local`
这两样都回答“没有”，`bwrap` 则把读根与写根变成挂载、把网络变成命名空间，并在两个代理模式里
先启动 `socat` 再 exec 会话自己的命令。它下面，一个会话就是 tokio 运行时上的几个任务：两个把
管道读进日志，一个在会话的整个生命周期里持有子进程，而一次停住的读是被一块输出叫醒的，不是被
时钟问醒的。正因为这个运行时，每个宿主藏在自己的 feature 后面，而不是在每个构建里。

`tool/` 有这样一个目录，但里面没有一个工具。工具是应用自己的代码——工具**就是**这个——所以这个
crate 只提供执行一个工具的机制；`tool/mcp/` 绑定的是一套协议，它产出的是一个来源，而不是工具。

两条规则防止 feature 集合漂移：

- **只有绑定了 crate 之外某个东西的目录，才可以指名"藏在 feature 后面的 crate"。** 上面这些
  都是——一个供应商、路由策略的 Lua VM（`inference/router/`，其中 `lua.rs` 是 `router-lua` 后面
  唯一一个文件，只在这个 feature 被指名时才编译，因为路由核心本身不需要 VM）、一个平台、沙箱线的
  两半（`sandbox/proto/` 编码一页的字节，`sandbox/serve/` 回答 HTTP/1.1）、一个存放指令的地方、
  一套协议。核心模块伸手去够 `reqwest` 是缺陷，不是临时捷径。
  目录名说明了那里的代码**为什么**被允许这么做：它在绑定 crate 之外的东西。`serde`、`serde_json`、
  `async-trait` 不是这条规则的例外——它们是核心永远带着的三个 crate，规则管的是其余那些。这些目录
  之外指名 feature 门后 crate 的唯一文件是 `src/tracing.rs`：
  `tracing.rs` 包住 `tracing` crate，让每条 `event!` 与 `span!` 在 feature 关闭时不发事件、也不对字段求值，
  所以这层宏放在 `lib.rs` 旁边，而不是某个能力内部。
- **测试跑十五遍**：不开任何 feature 一遍，全开一遍，然后 `sandbox-local`、`sandbox-bwrap`、
  `sandbox-seatbelt`、`sandbox-remote`、`sandbox-serve`、`mcp`、`tracing`、`router-lua`、`openai`、
  `anthropic`、`dashscope`、`minimax` 和 `skill-directory` 各单独一遍。只跑全集的检查无法回答核心是否
  还能独立成立；第一遍才是回答上面那句声明的那一遍，后十三遍回答的是另一个问题——单独编译某个 feature
  时它是否成立：每个宿主、这条线的两半各自、MCP 来源、一个有两种形态的宏层、一个会编译进核心不带
  VM 的 Lua 策略、每个驱动，以及目录索引。`lint` 与 `doc` 同样跑这十五遍，因为警告和坏链接也是某个
  feature 集合的性质；macOS job 还会在 Seatbelt 宿主实际编译的平台上跑 lint 与 doc。

## 模块

```text
error        一种错误形状，带一个指向请求具体位置的坐标
message      Message · Content · Part · PartKind · ToolCall · ToolResult
             ToolArguments · ToolName · ToolDefinition
             Citation · CitationLocation · TextRange · TimedSpan · TranscriptMeta
inference    ModelRef · Capabilities · Limits · Lifecycle · Operation · RequestMeasurement
             ModelRequest · GenerateResponse · StreamEvent
             EmbedRequest · EmbedResponse
             Question · Candidate · Verdict · DecisionRequest · DecisionResponse
             ProviderOptions · Options
             Usage · Outcome · Money
             Generator · Embedder · Decider · Stream · Provider
             router/  Router · RouteTarget · RouteCandidate · RouteDecision
                      RoutingPolicy · RouteContext · RoutingClassification
                      Classifier · ClassificationContext · RoutingRequest
                      LuaPolicy · LuaLimits  用 Lua 写的策略，藏在 router-lua 后面
sandbox      Confine · Enforcement · ExecOptions · SessionExit
             SessionSpec · Resources · Files · NetPolicy · EnvPolicy
             SessionManager · Session
             Backend · Sandbox
             proto/   CapabilityReport · BoundaryRequest · BoundaryAnswer · Credential
                      SessionRequest · SessionAnswer · SessionState · OutputPage · Failure
             serve/   Endpoint · Identity 一个沙箱，通过一条连接，为一种身份作答
             host/    Local              本机的一个进程，不限制任何东西
                      Bwrap              由 bubblewrap 画挂载与网络命名空间的宿主
                      Seatbelt           由 sandbox-exec 与 Seatbelt 策略画边界的宿主
                      Remote             连接另一头的一个边界
tool         Tool · ToolMeta · Registry · Binding
             Progress · ToolProgressSink  工具运行期间上报的 Part 载荷，不进入消息
             ToolIndex · Lexical
             Capability · CapabilitySlot · CapSet · CapView · Allow · Unsatisfied
             Source · Static · Refresh · SourceStatus
             Listing · SourceFailure
             mcp/     Mcp              一个 MCP 服务器，作为工具来源
skill        Skill · SkillName · SkillMeta · SkillIndex · Sources · Warning
             index/   Directory          从 SKILL.md 目录读出的目录册，BM25 排序
                      Live · Refresh     同一份目录册，在读取过程中重建并整体替换
search       Query · Document · Bm25     一个问题、一个待排序的东西，和排序器
inference/driver/
             Auth       凭据的形状：一个 bearer token，或一个指名的 header
             config     所有供应商共用的配置形状，供应商独有字段放在 `extra`
             frames     所有供应商共用的一套帧来源与流循环
             model      所有供应商共用的模型引用与供应商检查规则
             transport  一套 URL 拼接、HTTP 客户端、截止期限、响应 header 与失败规则
             openai     Driver · Config · Endpoint
                      ResponsesOptions   一个文本回合，走 POST /responses
                      EmbeddingsOptions  一批文档，走 POST /embeddings
                      DecisionsOptions   一批带类型的问题，走 POST /decisions
             anthropic
                      Config · Endpoint
                      MessagesOptions    一次对话，走 POST /messages：散文、工具调用、思考
             dashscope
                      Config · Endpoint · Region
                      GenerationOptions    对话（文本或媒体），走 multimodal-generation
                      ImagesOptions        同步图片，复用 multimodal-generation
                      TranscriptionOptions 同步短音频转写，复用 multimodal-generation
                      SpeechOptions        Qwen-TTS 走 multimodal-generation，Qwen-Audio-TTS 走 SpeechSynthesizer
                      TextEmbeddingOptions · MultiModalEmbeddingOptions   两个向量资源
             minimax
                      Config · Endpoint · Extra
                      ImagesOptions        H3 文生图与图片编辑
                      SpeechOptions        T2A 语音合成
tool/mcp/    transport  服务器在哪，以及这个来源与它保持的那一条连接
             content    一次调用的结果，逐块映射，或者拒绝
             error      协议层的失败，翻成本 crate 的词汇
```

`tool::Progress` 与 `tool::ToolProgressSink` 承载工具运行期间上报的进度：载荷是同步交给 sink 的已有
`Part`，从不进入消息、`ToolResult` 或模型请求。

`SkillIndex` 与 `ToolIndex` 是异步 seam，好让真正远程的索引等待自己的 I/O；核心不为它们引入
runtime、线程、后台任务或生产依赖 `tokio`，每个实现自己负责超时与重试。异步 seam 不会让本地快照
变成异步：`Query`、`Document`、`Bm25`、`Directory::skills` 与 `Live::snapshot` 保持同步，
`Directory`、`Live` 与 `Lexical` 在已就绪的 future 里同步完成本地工作。`Sources` 按顺序 await
每个来源，保留先到先得、offset/limit 分页与整次查询失败的语义。

`Capabilities` 把内容形状与任务分开：`inputs` 与 `outputs` 是 `PartKind` 列表，描述调用携带与产出的
内容，`operations`（`Operation`）才是模型服务的调用种类。一个音频输入的对话模型与一个转写模型可以声明
相同的 `inputs` 与 `outputs`，只在 `Operation` 上不同；两者之间不做任何推断。空的 `outputs` 不声明任何
输出形状，`embedding_dimensions` 也不声明输出种类或 operation。

`inference::router` 是每次调用各自选一次目标并派发的选择器，不是循环，也不是存储：它先校验生成请求的
输出形状——非生成内容种类在 `output` 上报 `Invalid`，与 `Provider` 一致——再在任何分类器或策略运行之前
把已注册目标过滤成一组可用候选。目标只有在以下条件全部成立时才可用：供应商已注册；
派发时刻其 `Lifecycle` 仍有效；`Capabilities.inputs` 接受请求里的每一种输入内容类型（instructions、
消息、嵌套的工具结果内容、向量文档与判定输入）；生成请求要求的输出种类（`ModelRequest::output` 为
`None` 时即文本）已在 `Capabilities.outputs` 中声明，且目标声明了至少一个兼容的 operation；目标声明的每个
`Limits` 字段都能被请求及其 `RequestMeasurement` 满足；向量或判定调用固定的 `Operation::Embed` 或
`Operation::Decide` 已被目标声明且由供应商提供；投影到该候选供应商后仍存在的网络搜索 option 也由
`Capabilities::hosted_web_search` 满足。剩下的候选才用 `search::Bm25` 排序。向量与判定调用固定自己的 operation，策略返回 `None` 时在可用目标上沿用先精确匹配、
后 BM25 的默认选择；生成调用不会虚构 operation，所以它的策略必须返回一个指明 operation 的
`RouteDecision`。每个显式选择都会重新按同一组约束、目标声明的与供应商可提供的 operation、以及
operation 与输出种类的兼容性校验，并在最终校验前立刻再次读取派发时钟上的 `Lifecycle`，因此在分类器或
策略运行期间退役的目标仍会被拒绝。属于所选供应商但对应另一个 operation 的 option 会以 `Invalid` 拒绝，
而不是被投影静默丢弃；只有选中的 `Chat` 请求且调用方未设置 `max_output_tokens` 时才会填入目标的输出上限，
因为 image、speech 与 transcription 的请求形状没有这个字段。派发通过按所选 operation 工作的
`Provider::generate_for` / `Provider::generate_stream_for` 执行一次。`Generator` 按 operation 声明自己
支持的 operation 与接受的 option id，默认保守地只支持 `Chat`，并校验自己的具体路由与 options 和所选
operation 一致；不带 operation 的 `Provider::generate` / `Provider::generate_stream` 保持原有兼容行为。
它不重试；回退由调用方自己决定。`RouteTarget` 与 `RouteCandidate` 带着路由
决定要读的模型事实——`Capabilities`、`Limits` 与 `Lifecycle`；`RouteDecision` 指名供应商、模型与
`Operation`，`RouteContext` 则带着 `RoutingRequest`，让策略能从实际请求选出生成操作的种类。分类器与
策略都是应用实现的 seam：分类器能看到请求（`RoutingRequest`）和排好序的可用候选，策略能看到请求、可用
候选与分类结果；`router-lua` 后面，`LuaPolicy` 在一个受限的 Lua 5.4 VM 里运行脚本，只加载纯标准库，没有 `os`、`io`、`package`、`debug`、文件加载、网络、受保护调用
（`pcall`、`xpcall`）或 C 层字符串模式匹配，没有 Rust 回调或凭据，并严格校验脚本返回的 table。
Lua 上下文只暴露安全的请求摘要——请求种类、要求的输出、去重后的输入 `PartKind`、option id、
`max_output_tokens` 与测量值——不暴露消息内容或 option 值。Lua 决策必须带有按 wire 名拼写的
`operation`；`nil` 只在固定 `embed` 或 `decide` operation 时回退到默认选择，生成决策缺少 operation 则失败关闭。
能放进 Lua 整数的测量值保持数字形式，更大的 `u64` 值使用精确十进制字符串。
指令预算只统计 Lua 字节码：C 库调用在原生代码里运行，由内存上限和输入大小约束，而不是由 hook
中断，所以脚本属于可信配置，限额应保持保守。

路由调用返回之后，响应仍须与约束选中的目标一致：`GenerateResponse`、`EmbedResponse` 与
`DecisionResponse` 必须写明精确选中的 `ModelRef`（因此供应商的别名必须按供应商实际返回的规范引用注册），
生成响应必须是 assistant 消息，且其中每个返回的 `PartKind` 都已在 `Capabilities.outputs` 中声明；
返回的 usage 不得超过目标声明的 `Limits.max_input_tokens` 与 `Limits.max_output_tokens`。输出侧记账在
accounting 为 `Additional` 时把报告的 reasoning token 加到 `output_tokens` 上（`Unknown` 时也保守计入），
溢出为 `Unusable`。响应侧的违规是响应坐标上的 `Unusable`。路由流把 `next` 与 `close` 原样委托给供应商流，并在 `result` 中、拿到拼装答案
之后执行同样的检查。直接调用 `Provider` 不会获得 Router 的可用性过滤、模型目录或响应检查；它保持自己的请求与
响应边界。

Provider 的 options 以 `ProviderOptions` 的值随请求同行，按 `ProviderOptions::ID` 键入，所以一份请求
可以同时带着多个候选供应商的 options（例如 `openai/responses` 与 `anthropic/messages` 并存）。
Router 只用可用候选校验每个 option 名字；如果没有任何可用候选接受某个名字，就在派发前以
`options.<id>` 上的 `Invalid` 拒绝，拼写错误不会被悄悄丢弃，不可用的目标也不能让未知 option 显得被接受。
选中目标后，Router 把请求的 options 投影为该供应商在对应调用种类下接受的子集，其余候选的条目留在调用方的
原始请求里，供应用自己的回退复用。
生成调用中，option 必须被某个可用目标声明且与该目标的兼容 operation 匹配；若所选供应商只针对另一个
operation 接受该 option，则拒绝而不是投影掉。
没有匹配 options 的供应商仍以空集合运行并采用自己的默认行为；依赖 options 选择路由的驱动仍按自己的
契约拒绝请求。`Provider::accepted_options` 暴露某个 operation 下驱动声明的 option 名字，
`Options::retain_accepted` 与 `Provider::project_options` 则为直接尝试供应商的调用方执行同样的投影；
直接调用 `Provider` 仍保持严格：驱动不声明的 option 依然在 `options.<id>` 上报 `Invalid`。
`ProviderOptions::requires_hosted_web_search` 回答一组 option 是否要求供应商自带的网络搜索，
`Options::requires_hosted_web_search` 采用任意一项为真的语义。Router 对每个候选按其供应商和调用种类投影后的
option 集合求值，所以为某个供应商携带的网络搜索 option 不会过滤无关的 fallback；options 从不用于推断
operation。

`Auth`、`config`、`frames`、`model` 与 `transport` 都在供应商那一行之上：header 的名字属于凭据，不属于收下它的
host，而配置形状、流循环、模型引用规则、URL 拼接和 HTTP 规则不随供应商改变。`config` 用供应商自己的
`extra` 类型做泛型，而不是并集所有供应商的字段，所以任何驱动都不会背上它的 host 用不到的旋钮。
模型 id 可以包含斜杠，所以 `model` 分别用供应商标签和模型名构造引用，而不是从格式化后的字符串里
重新解析出这两半。`transport` 收下 URL 拼接、客户端、每次调用的截止期限、响应 header 的读法与传输失败的归类，
让第二个驱动不会悄悄偏离第一个。

依赖只有一个方向：

```text
error ← message ← inference ← tool
             ↖     ↙  sandbox ←┘
              ↖  search  skill ←┘
```

除了应用自己的代码，没有东西依赖 `tool`，所以它下面的每一层都能脱离它使用。一个只嵌入
文本的程序不需要注册表。

`search` 在 `inference`、`skill` 与 `tool` 之下，并且不依赖任何东西：它只给文本排序，不知道这段
文本描述的是什么。`inference::router` 把路由目标的名字和描述借进一个 `Document` 给候选排序，
`skill` 把目录册条目的名字和描述借进去，`tool::Lexical` 也用同样的方式借进工具的名字和描述——
这就是排序器是一个独立模块、而不是 `skill/index/` 的私有细节的原因。它同时在三者之下，`tool`
才不必为了一个排序去依赖 `skill`，路由也不必再带第二份排序器。

工具索引排序的是名字和描述，**不**是工具接受的参数。参数名是工具目录里重复最多的词——`id`、
`limit`、`query`、`name`——索引它们会撑大每个文档，却分不开任意两个工具，而一个工具的契约就是它的
描述。这是一项选择，而不是文本本身的属性；它放弃的召回率写在代码说它的地方：能被找到的描述，才是
查询能落到的东西。

## 类型放哪

### 声明式类型放 `message`，可执行代码放 `tool`

`ToolDefinition` 和 `ToolName` 放在 `message` 里。定义不是消息，但两者都是模型读的输入。
放在这里还避免了一个循环依赖：`inference` 需要 `ToolDefinition`，而工具可能会调模型，
如果从 `tool` 里指名它，两个模块就会互相依赖。

`MediaSource::Inline` 把 `bytes` 序列化为带 padding 的 RFC 4648 base64 字符串，而不是 JSON 的字节
数字数组：数字数组在线上每个字节要占三到四个字符，而媒体载荷正是消息里最大的字段。核心自己编解码这
一个字段并严格校验，因此这套紧凑表示不会给驱动层以下增加依赖。

## 依赖只向下

`inference` 指名模型调用，但不知道谁在调。`sandbox` 指名边界，但不知道工具是什么。
`skill` 指名说明，但不知道自己从哪里挂载。

下层一旦调用上层，上层就无法再被替换。

## 不包含什么

**循环。** 允许几轮、工具调用是否并行、什么时候停，都是应用的策略。用 `ModelRequest`、
`GenerateResponse`、`ToolResult` 拼出循环只需要几十行。

**存储。** purr-kit 什么都不留。对话放在哪里由调用方决定。

**会话与权限。** 这里没有 tenant、principal、envelope、budget。需要它们的应用自己搭。

**核心里的供应商客户端。** `inference` 定义 trait，实现它的驱动放在 `inference/driver/`，
藏在一个 feature 后面。缺席的是那种"不管调用方要不要都会到来"的客户端，因为那样每个构建都要背着
某个供应商的接口，每次审计也要把它算进去。今天有四个：`openai`，答一个文本回合（走
`POST /responses`，一次性或流式）、生成或修改一张图（`/images/generations` 与 `/images/edits`）、
合成语音、转写一段录音（`/audio/speech` 与 `/audio/transcriptions`）、把一批文档变成向量
（`POST /embeddings`），以及把一批带类型的问题变成判定（`POST /decisions`）；以及 `anthropic`，
走 `POST /v1/messages` 答一次对话（一次性或流式），带工具调用，也带回放所需的思考——只有一个路由，
因为这条线上只有它是「一次对话」；以及 `dashscope`，只走它自己的原生 `/api/v1`：每个对话回合——
文本、图片、音频、视频或文件——都走 `POST /services/aigc/multimodal-generation/generation`，支持整段或
流式。同步图片和 Qwen-TTS 复用这个资源但有自己的请求形状；Qwen-Audio-TTS 走
`POST /services/audio/tts/SpeechSynthesizer`；短音频同步转写复用对话资源；文本向量和多模态向量各有
自己的资源。operation 由调用方写下的 options 决定，不由模型名决定；选中的 operation 写不出的内容
会在花钱之前被拒绝。重排、异步任务、Filetrans、向量批处理和 Realtime 不在这个范围内。
以及 `minimax`，只做这家供应商的媒体面，刻意不做对话面：H3 文生图和图片编辑走
`POST /v1/images/generations` 与 `POST /v1/images/edits`，T2A 语音走 `POST /v1/t2a_v2`，两者都支持
整段或流式。`MiniMax::provider` 只提供 `Generator`，因为这家 host 在范围内没有媒体向量或带类型判定
操作。它的对话由 `anthropic` 兼容驱动负责；视频是任务 API，这个 crate 没有建模，所以
`PartKind::Video` 返回 `Unsupported`，而不是在 `generate` 里偷偷轮询。Voice Clone、Files、音色管理、
音乐、重排、异步任务与 WebSocket 会话都不在范围内，答案返回的 URL 也从不由这里下载。

**`utils` 模块。** 不存在这个模块。没有判断什么该放进去的标准，也就什么都挡不住。小工具
跟着它服务的类型走。

## 内容形状与任务种类，以及门口的检查

`PartKind` 命名内容形状：消息里的 part、模型声明的 `Capabilities::inputs` 与 `Capabilities::outputs`，
以及生成调用的 `ModelRequest::output`。四个生成形状——文本、图像、音频、视频——是请求可以要求的
输出。其余种类——文件、数据、工具调用、工具结果、推理——是消息可以携带的 part，不是
`ModelRequest::output` 可以要求的输出形状。`PartKind::ToolCall` 仍然出现在 `Capabilities::outputs`
里，作为“支持工具调用”的声明型能力：它描述 assistant turn 可以携带的内容，不是请求可以索取的形状。

`Operation` 命名模型服务的任务：一次对话回合、转写、语音合成、图片生成、视频生成、向量或带类型的判定。它只在
`Capabilities::operations` 里声明；operation 从不从 `inputs`、`outputs` 或 `embedding_dimensions`
推断，一个音频输入的对话模型与一个转写模型可以声明相同的内容形状，只在 `Operation` 上不同。

因为 `ModelRequest::output` 是 `PartKind`，它可以写出不是生成形状的种类，所以 `Provider` 在派发前
拒绝文本、图像、音频、视频以外的每一种输出（`None` 仍然表示文本）。检查放在 `Provider` 而不是每
个驱动里，理由和它放在 `sandbox` 而不是每个后端里一样：一个忘了问的驱动，和一个问了并通过的驱动，
从外面看不出区别。

`Provider` 持有可选的 generator、embedder 与 decider 能力，且至少有一个由构造函数指名：
`Provider::new` 接一个 generator，`Provider::from_embedder` 与 `Provider::from_decider` 构造没有
生成操作的供应商（`Provider::generator()` 返回 `Option<&dyn Generator>`）。对没有 generator 的供应商，
合法的生成请求通过任一条生成门——带不带 operation、整段或流式——都会在现有对话与输出形状校验之后
于 `operation` 上报 `Unsupported`（畸形请求仍先报 `Invalid`）；`embed` 与 `decide` 不需要占位
generator，Router 的目标也可以只指向 embedder 或 decider。

一次调用指定的模型是调用的参数，而不是请求结构里的字段：`Provider::generate`、`generate_stream`、
`embed` 与 `decide`，以及它们背后的 trait，都在请求旁边接收一个 `&ModelRef`。同一份对话因此可以不改请求
就发给第二个模型，驱动检查的是传进来的参数属于哪个供应商，而不是从请求结构里读字段。这里没有配置里的
默认模型：每次调用自己指名模型。

`RequestMeasurement` 随 `ModelRequest`、`EmbedRequest` 与 `DecisionRequest` 同行：驱动忽略它，Router
只在目标声明了对应的 `Limits` 字段时才读取它。它的值是调用方的断言，而不是 crate 的测量：crate 既不统计
token，也不解析或下载 URL 来测量字节数；`max_input_bytes` 是调用方解析 URL 后最大的单个二进制输入，
而不是总和。`None` 表示未测量，不是零。

`Details` 用消息那套 `PartKind` 来拆分一次调用的账目。它曾经有一个更窄的 `Modality` 枚举——同样
五个变体，两者之间没有任何联系——往一边加一个类型，另一边会静默地少统计一项。

## OpenAI Responses 媒体 wire 契约

`openai/responses` 只在官方 Responses wire 明确给出的形状里承载媒体；以下内容没有从其他供应商
推断。核对来源：[Responses create API 参考](https://developers.openai.com/api/reference/resources/responses/methods/create)、
[Images and vision 指南](https://developers.openai.com/api/docs/guides/images-vision)、
[File inputs 指南](https://developers.openai.com/api/docs/guides/file-inputs)、
[OpenAPI 规范](https://raw.githubusercontent.com/openai/openai-openapi/master/openapi.yaml)，
以及官方 SDK 的 [`src/openai/types/responses`](https://github.com/openai/openai-python/tree/main/src/openai/types/responses)。

用户消息里的图片无论 URL 还是内联字节都用 `image_url`：

```json
{
  "role": "user",
  "content": [
    { "type": "input_image", "image_url": "https://example.com/a.png", "detail": "auto" },
    { "type": "input_image", "image_url": "data:image/png;base64,AA==", "detail": "auto" }
  ]
}
```

`image_url` 是 `format: uri`；内联字节是 `data:<media-type>;base64,<base64>` 形式的 data URL，
不是单独的裸 base64 字段。`type` 固定为 `input_image`。消息 schema 把 `detail` 标为必填，默认
`auto`（取值 `low`、`high`、`auto`、`original`）；官方 Python 与 curl 指南示例省略它，SDK 回放
校验只允许 `user` 角色省略或传 null。`file_id` 是可选来源，但 `MediaSource` 没有 `file_id`，
驱动不得猜测或发送。`prompt_cache_breakpoint` 可选，本驱动不建模。

用户消息里的文件：URL 用 `file_url`，内联用 `file_data`，后者是 data URL：

```json
{
  "role": "user",
  "content": [
    { "type": "input_file", "file_url": "https://example.com/a.pdf" },
    { "type": "input_file", "filename": "a.pdf", "file_data": "data:application/pdf;base64,AA==" }
  ]
}
```

`file_data` 是 `data:<media-type>;base64,<base64>` 形式的 data URL，File inputs 指南所有内联
示例都这样写。schema 把 `filename` 标为可选（只有 `type` 必填）；内联示例带它，`file_url` 与
`file_id` 示例不带。`filename` 只来自 `Part::File.name`，驱动不得从 `media_type` 编造。
`MediaSource` 无法表达 `file_id`，不得猜。`detail` 可选（`auto`、`low`、`high`，默认 `auto`）。

`function_call_output.output` 是纯字符串或内容块数组：

```json
{
  "type": "function_call_output",
  "call_id": "call_1",
  "output": "plain text"
}
```

```json
{
  "type": "function_call_output",
  "call_id": "call_1",
  "output": [
    { "type": "input_text", "text": "see screenshot" },
    { "type": "input_image", "image_url": "https://example.com/a.png", "detail": "original" },
    { "type": "input_image", "image_url": "data:image/png;base64,AA==", "detail": "original" }
  ]
}
```

`POST /responses` 的 input item schema 在该数组里允许 `input_text`、`input_image`、`input_file`；
官方 SDK 的联合类型还列出 `input_audio`（`ResponseFunctionCallOutputItemParam`），本契约不映射
它，遇到时保持显式 `Unsupported`。数组里的 `input_image` 与用户消息共用 `image_url` 字段，
同样可以是 URL 或 base64 data URL；其 `detail` 可选或可为 null（`low`、`high`、`auto`、
`original`），`image_url` 带 `maxLength: 20971520`。`input_file` 字段名相同；其 schema 把
`file_data` 描述为 base64 编码数据。

`include: ["message.input_image.image_url"]` 属于响应侧附加输出数据，不是请求侧图片字段：官方
说明是 "Include image urls from the input message"，列在 model response 的 additional output
data 下。它不改变 `input_image`，不触发 URL 下载，也不会被自动加入。一旦请求真的发出
`input_image`，离线 body 断言必须证明它不再悬空：断言 body 带有该 `input_image` 块，并且调用方
设置 `Include::MessageInputImageImageUrl` 时 `include` 恰好包含
`"message.input_image.image_url"`，选项缺席或存在都不改变图片块。

消息 schema 没有按 role 限制这些块：`EasyInputMessage` 允许 `user`、`assistant`、`system`、
`developer`，API 参考把它的 content 描述为 "Text, image, or file input"；官方指南示例都是
`user`。SDK 回放校验把省略/null 的 `detail` 与 null 的 `file_data`/`file_url`/`filename` 视为
`user` 专用，非 user 携带这些块时需要这些字段缺席或非 null。

即使 schema 允许某些 assistant 输入媒体块，本驱动仍选择显式的应用层契约：响应把 `Image`、
`Audio`、`Video` 或 `File` part 放在 assistant 消息中，而调用方希望模型再次看到这些媒体时，
应用必须构造一条新的 `Role::User` 消息并携带需要的 `Part`。驱动不会擅自把 assistant 媒体改成
user 内容，也不会把它拼成描述文本。本里程碑不支持原生 assistant 媒体回放；assistant 媒体 part
仍以显式 `Unsupported` 在其精确的 `messages[index].content[part]` 坐标上拒绝。

`Reasoning` 的厂商原生回放是独立例外：只有 `source` 缺席或指向当前供应商、且 `id` 与
`signature` 都在时才回放，否则丢弃并给出 `reasoning_not_replayable` 警告。工具返回图片走
`Role::Tool` 消息，其 `ToolResult` 经上文的 `function_call_output` 块数组承载，同样不属于
assistant 媒体回放。URL 从不下载，未覆盖的 part 或 wire 形状都在其消息坐标上以显式
`Unsupported` 拒绝，不静默丢弃、不扁平化。

## 引用、转写与字幕

引用与转写元数据挂在 `Part::Text` 上，字幕挂在 `Part::Audio` 上。不新增 `Part`、`PartKind`
或 `StreamEvent` 变体：`PartKind` 仍是 9 个，`Part::kind()`、`Capabilities`、Router 与 Lua
`WireName` 都不变。这些类型位于 `message` 模块：`src/message/citation.rs` 放 `TextRange`、
`Citation` 与 `CitationLocation`，`src/message/transcript.rs` 放 `TimedSpan` 与 `TranscriptMeta`。

### 引用

`Part::Text` 新增 `citations: Vec<Citation>`（serde `default`，空则跳过）与
`transcript: Option<TranscriptMeta>`（serde `default`，`None` 则跳过）。`Citation` 携带：

| 字段         | 类型                | serde                    | 含义                                                                                      |
| ------------ | ------------------- | ------------------------ | ----------------------------------------------------------------------------------------- |
| `span`       | `Option<TextRange>` | `default`，`None` 则跳过 | 引用在回答文本内的区间；只有 OpenAI Responses 的 `url_citation` 提供，其他情况为 `None`。 |
| `cited_text` | `Option<String>`    | `default`，`None` 则跳过 | 来源侧被引用的文字；Anthropic 必填，OpenAI 不提供。                                       |
| `location`   | `CitationLocation`  | 必填                     | 来源内部的定位，与回答内的 `span` 分开。                                                  |
| `source`     | `Option<String>`    | `default`，`None` 则跳过 | 用于回放的供应商标签；`None` 表示厂商中立。                                               |

`TextRange { start: u64, end: u64 }` 的字段必填，没有 `default` 也不跳过：偏移从 0 起始，
`start` 含端点、`end` 不含端点。OpenAI Responses 按 Unicode 码点计数；其他供应商的索引按原始
`u64` 携带，不做编码单位转换，也不假设可以据此切片。`TextRange { start: 0, end: 0 }` 是合法的
空区间，不等同于 `None`。`CitationLocation` 以 `at` 为 tag，变体名用 `snake_case`：

| 变体            | 字段                                                                                                                                 | 含义                                                                                                                                                                                                                        |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Url`           | `url: String`、`title: Option<String>`、`encrypted_index: Option<String>`                                                            | Web URL 来源（OpenAI `url_citation`、Anthropic `web_search_result_location`，或只带 `url`/`title` 的 DashScope 搜索结果）；`url` 必须非空；`encrypted_index` 是 Anthropic 的不透明回放句柄，OpenAI 与 DashScope 为 `None`。 |
| `DocumentChars` | `document_index: u64`、`document_title: Option<String>`、`file_id: Option<String>`、`start_char_index: u64`、`end_char_index: u64`   | Anthropic `char_location`：文档索引从 0 起始；字符偏移从 0 起始，`start` 含端点、`end` 不含端点；Anthropic 未规定其编码，所以只按原始 `u64` 携带，从不切片。                                                                |
| `DocumentPages` | `document_index: u64`、`document_title: Option<String>`、`file_id: Option<String>`、`start_page_number: u64`、`end_page_number: u64` | Anthropic `page_location`：文档索引从 0 起始；页码从 1 起始，`end` 不含端点。                                                                                                                                               |
| `Unknown`       | `wire_type: Option<String>`、`raw: serde_json::Value`                                                                                | 无法识别的供应商 citation 对象、`type` 缺失/非字符串的对象，或带 `Url` 无法承载字段的 DashScope 搜索结果，整对象保留而不是丢弃。                                                                                            |

这些变体中的可选字段用 serde `default` 并在 `None` 时跳过；必填字段不跳过。
`Unknown.wire_type` 在 wire 的 `type` 是字符串时为该字符串，否则为 `None`，而 `raw` 始终保留
整个对象。`Unknown` 是供应商对象的回退，不是 purr 自身 serde 形状的 catch-all：未来新增的
`at` 标签仍会反序列化失败。

解析做校验而不是截断（clamp）。OpenAI `url_citation` 要求非空 `url`、非负整数
`start_index`/`end_index` 且 `start <= end <= text.chars().count()`，否则在对应注解字段上报
`Unusable`；`title` 缺失或为 `null` 时是 `None`。Anthropic `char_location` 要求 `cited_text`
且 `start_char_index <= end_char_index`；`page_location` 要求 `cited_text`、
`start_page_number >= 1` 且 `end_page_number > start_page_number`；
`web_search_result_location` 要求 `cited_text`、非空 `url` 与 `encrypted_index`。无法识别或
缺少 `type` 的对象变成 `Unknown { wire_type, raw }`，其 `span: None`、`cited_text: None`、
`source: Some(vendor)`。`Url` 引用只保存 URL，不下载它。Chat Completions 不在范围内，也不从
Responses 推断其索引单位。

DashScope 把搜索来源放在 `output.search_info.search_results`。每个条目必须是对象，带非空
`url` 字符串和可选字符串 `title`；`search_info` 必须是对象、`search_results` 必须是数组，形状
非法时在其 `output.search_info` 坐标上报 `Unusable`。只含 `url` 与 `title` 的条目映射为
`CitationLocation::Url`；带任何其他字段的条目（文档示例中的 `index`、`icon`、`site_name` 或未
识别键）整对象保留为 `CitationLocation::Unknown { wire_type, raw }`，绝不丢字段，也不会把数字
`index` 塞进 `encrypted_index`。`span` 为 `None`，`cited_text` 为 `None`（已核实的 wire 形状没有
引文文本），`source` 为配置的 vendor。`[1]`、`[ref_1]` 等引用角标原样留在 `Part::Text.text`
中。来源是 turn 级的：回合恰有一个 `Text` part 时附到它上，否则新建一个 `text: ""`、
`transcript: None` 的独立 `Text` part 承载，不任意选择正文也不伪造区间。流式 `result()` 在终帧
采用同一规则，不新增 `StreamEvent`。`enable_source` 才向宿主请求这些来源；`enable_citation` 与
`citation_format` 只选择正文角标的拼写，不决定原始来源是否保留。

### 转写、字幕与额外 wire 字段

`TranscriptMeta` 携带 `language: Option<String>`、`emotion: Option<String>`、
`segments: Option<Vec<TimedSpan>>`、`words: Option<Vec<TimedSpan>>`、
`additional_annotations: Vec<serde_json::Value>`（serde `default`，空则跳过）与
`additional_fields: BTreeMap<String, serde_json::Value>`（serde `default`，空则跳过）。
`TimedSpan` 携带 `text: String`、`start_millis: Option<f64>`、`end_millis: Option<f64>`、
`text_start: Option<u64>`、`text_end: Option<u64>`、`words: Option<Vec<TimedSpan>>` 与
`additional_fields: BTreeMap<String, serde_json::Value>`；每个 `Option` 与 map 字段都有 serde
`default`，并在 `None` 或空 map 时跳过。单位与缺席规则：

- `start_millis` 与 `end_millis` 单位是毫秒。MiniMax 原值即毫秒；OpenAI verbose 转写按秒报告，
  映射为 `seconds * 1000.0`，不取整。`None`（未报告）不等于 `Some(0.0)`。
- `text_start` 与 `text_end` 是 MiniMax 提供的字符偏移：`text_start` 含端点、`text_end`
  不含端点。流式中间条目可能只带 `text_start`：它保留 `Some(start)` 和 `text_end: None`，
  而不是丢掉起点。与 `DocumentChars` 一样，编码未规定，所以只按原始 `u64` 携带，不切片。
- `segments`、`words` 与 `Part::Audio.subtitles` 都是 `Option<Vec<TimedSpan>>`：`None` 表示
  未报告，`Some(vec![])` 表示明确报告空列表，两者在 serde 与结构上都不同。
  `Part::Audio.subtitles` 在未返回内嵌字幕时为 `None`——包括只给出 `subtitle_file` URL 的回答——
  只在明确空列表时为 `Some(vec![])`；serde 为 `default` 并在 `None` 时跳过。流式
  `Chunk.template` 仍携带 `subtitles: None`；最终字幕只出现在最终的 `Part::Audio` 上，不新增
  实时字幕 `StreamEvent`。
- wire 明确给出空字符串时，`language` 与 `emotion` 保留 `Some("")`；只有未报告时才是 `None`。

`additional_fields` 与 `additional_annotations` 记录的是不同事实。`additional_fields` 是当前
span 或 transcript 对象自身未建模的键值集合，按原始 wire 键名保存在有序的 `BTreeMap` 中——
例如 transcript 上的 OpenAI `task`/`duration`，以及 segment 或 word 上的
`id`/`seek`/`tokens`/`temperature`/`avg_logprob`/`compression_ratio`/`no_speech_prob`。
`additional_annotations` 是未建模的供应商 annotation 对象的有序异构列表（DashScope 中除
`audio_info` 外的 annotation），按到达顺序保留，允许重复。两者不能互相替代，也不会互相重复
保存。驱动只写入未被 typed 字段消费的键：OpenAI segment 不重复 `text`/`start`/`end`，word
不重复 `word`/`start`/`end`，transcript 不重复
`text`/`language`/`segments`/`words`/`usage`；DashScope 的 `audio_info` annotation 被提取进
`language`/`emotion`，即使更高优先级的来源已经给出这些 typed 字段，它也绝不再次进入
`additional_annotations`。调用方手工构造的 map 里出现已知键不算错误：typed 字段始终权威，
map 原样往返。消息类型不增加自定义校验，也不加 `deny_unknown_fields`。DashScope 转写元数据住在
`Part::Text.transcript`，不再生成 `Part::Data` sidecar；MiniMax 的 `extra_info` 仍留在
`Part::Data`，且不重复 `subtitles`。

旧 JSON 保持可读：`{"kind":"text","text":"hi"}` 与旧的 `Part::Audio` 反序列化后得到默认的新
字段，而被跳过的默认值重新序列化回旧形状。`Some(TranscriptMeta::default())` 序列化为
`"transcript":{}`，不会被归一化成 `None`。`Content::text` 构造默认值，`Content::as_text()`
仍只拼接 `Part::Text.text`，所以引用、转写元数据与字幕从不进入正文。不需要自定义
`PartialEq`：由于 `None`、`Some(empty)` 与 `Some(default)` 保持可区分，派生实现与 serde 往返
一致。

### 引用回放

OpenAI Responses 的 `input_text` 没有 `annotations` 字段，所以任何 `citations` 非空的
`Part::Text` 只发送正文，并为每个这样的 part 产生一条
`Warning { field: Field::Messages, code: "citations_not_replayable", .. }`——即使 `source`
写的是 `openai`，覆盖 assistant 历史、user/system 输入、instructions 与工具结果正文。
`citations` 为空时不告警，请求也不会被阻塞。`transcript` 与 `subtitles` 是响应侧元数据，从不
上行，也不产生警告。assistant 媒体回放仍遵循上文的用户重发契约。

Anthropic 把 `Part::Text.citations` 回放到 text block 的 `citations` 上；`transcript` 与
`span` 不发送，也不产生警告。引用先按 `source` 过滤：`None` 或当前驱动的 vendor 可回放，
来自其他厂商的引用被跳过并报告为 `citations_not_replayable`。`cited_text: Some` 存在时，
`DocumentChars` 映射为 `char_location`，`DocumentPages` 映射为 `page_location`；同时有
`encrypted_index: Some` 与 `cited_text: Some` 的 `Url` 映射为 `web_search_result_location`；
缺少回放必填字段的引用被跳过并计入数量，而不是伪造；每个 `Part::Text` 汇总一条警告，携带被
跳过的数量。`source` 通过过滤的 `Unknown` 原样回放其 `raw` 对象。`encrypted_index` 只往返
citation 字段本身：完整的 hosted web search 回放还需要 `web_search_tool_result.encrypted_content`
server block 与 hosted tool 请求选项，而驱动仍拒绝这些 server block 或尚未实现该请求能力，
所以这不代表已经支持 hosted web search。

Anthropic 响应的 `text` block citations 映射进 `Part::Text.citations`（旧的
`citations_dropped` 警告被移除），流式 `citations_delta` 对象累积到最终的
`GenerateResponse`，不新增 `StreamEvent`。

DashScope 的消息 content 是字符串，没有 citations 字段，所以任何 `citations` 非空的
`Part::Text` 只发送正文，并为每个这样的 part 产生一条
`Warning { field: Field::Messages, code: "citations_not_replayable", .. }`，message 包含坐标与
引用数量。该规则覆盖 instructions、system/user 内容、assistant 正文与工具结果正文；正文和
`Data` 的 Paragraph 拼接逻辑不变。`citations` 为空时不告警，`transcript` 不上行也不产生警告。
请求警告排在响应警告之前。

## 流式回答

流式生成在同一个 part 索引空间里发出 `StreamEvent`：`Text`、`Reasoning`、`ToolCall`、`Part` 与
`Chunk` 都按内容 part 从 0 开始的位置寻址，`PartEnd` 在该 part 最后一个内容事件之后、`End` 之前
关闭它。每个真正流式传输过的 part 恰好发出一个 `PartEnd`，包括自身没有任何内容事件的 part（整块
到达的 part 或被遮盖的块）；驱动在终帧一并关闭多个由增量构建的 part 时按索引升序发出，整块 part 则在
其 `Part` 事件之后立即关闭。格式错误、失败或截断的流不会为未完成的 part 发出 `PartEnd`。对工具调用
而言，`PartEnd` 表示其参数已经组装并校验完毕，完整的 `ToolArguments` 仍然来自 `Stream::result`，
而不是增量事件。

## 依赖

一直存在的，就这三个：

| crate         | 为什么                                                                                                                                                                                         |
| ------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `serde`       | 凡是要传输的形状都得能编码。                                                                                                                                                                   |
| `serde_json`  | `ToolArguments` 要保留模型发来的字节。                                                                                                                                                         |
| `async-trait` | 在固定的工具链上，trait 里的 `async fn` 不是对象安全的，而 `Provider`、`SkillIndex` 与 `ToolIndex` 持有 boxed 或动态的 trait 值；替代方案是在每个驱动和索引实现里手写 `Pin<Box<dyn Future>>`。 |

实现自己的依赖单独一行，藏在 feature 后面；`dep:` 让没启用的实现根本不在依赖图里。

| Feature                                                                                                                                       | Crate            | 为什么                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| --------------------------------------------------------------------------------------------------------------------------------------------- | ---------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `skill-directory`                                                                                                                             | `yaml_serde`     | `SKILL.md` 的 frontmatter 是 YAML，而目录索引是唯一必须解析它的东西。核心从不读文件，所以不启用这个 feature 的调用方不会背上一个 YAML 解析器。                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `openai`、`anthropic`、`dashscope`、`minimax`、`mcp`、`sandbox-remote`                                                                        | `reqwest`        | 一个供应商的 HTTP 面，是 MCP Streamable HTTP 传输下面的客户端，也是远端宿主说沙箱协议用的那个客户端。默认 features 关掉：默认那组会选 native-tls，而一个二进制链接哪套 TLS 是这个二进制的决定。它要的是 `rustls-no-provider`，所以 provider 由链接它的那一方决定——看下一行。`rmcp` 指名的是同一个 crate 而不是第二个 HTTP 客户端，所以一个构建里只有一份，不是两份。                                                                                                                                                                                                                |
| `openai`、`anthropic`、`dashscope`、`minimax`、`mcp`、`sandbox-remote`                                                                        | `rustls`         | provider 由这里链接，而不是由 `reqwest` 挑。`reqwest` 0.13 没有 ring 这个 feature：它的 `rustls` feature 展开成 aws-lc-rs，一个 C + CMake 的构建，一个库会因此要求每台编译它的机器都有工具链——而 0.12 上这个 crate 用的是 ring，现在也是。所以 manifest 要 `rustls-no-provider`，只开一个 provider——ring——并在建客户端的地方安装它，因为 `reqwest` 读的是**已安装**的默认值，而不是从 crate features 推导一个。信任库仍然是平台的，经 `rustls-platform-verifier`，所以"不打包根证书列表"那条规则没有被碰。                                                                          |
| `mcp`                                                                                                                                         | `rmcp`           | MCP 协议，以客户端身份。一个走线协议的来源需要那套协议的解码器，手写一个就是每个边角情形一个 bug。默认 features 关掉，因为里面有 `server`：一个连服务器的库不该编译进一个服务器。                                                                                                                                                                                                                                                                                                                                                                                                   |
| `openai`、`anthropic`、`dashscope`、`minimax`                                                                                                 | `sse-stream`     | server-sent events 是一个有边角情形的线格式（CRLF、多行 `data:`、跨读边界的分片、跨读边界的前导 BOM），手写解析就是每个边角一个 bug。0.2.6 正是 `rmcp` 3.x 的 `^0.2.4` 已经解析到的版本，所以驱动与 MCP 来源在一个构建里共用同一份解析器；0.3 在 `rmcp` 4 之前只会多出第二份。它的解析器只在首行原生移除前导 BOM，字段解析也是严格的：未知字段、缺少 `:` 的行、重复的 `event`/`id`/`retry` 行以及无法解析的 `retry` 值都算错误而不是忽略。只带 metadata 的块没有 data，作为 keep-alive 跳过。0.2.6 的默认 feature 集为空，这个 crate 只用它解码。                                   |
| `openai`、`anthropic`、`dashscope`、`minimax`                                                                                                 | `futures-util`   | 在 `sse-stream` 产出的流上取 `.next()`。                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `openai`、`anthropic`、`dashscope`、`minimax`、`mcp`、`sandbox-remote`、`sandbox-serve`                                                       | `base64`         | 内联媒体按 data URL 走，答案里的字节也是 base64 回来的，沙箱的一页也这样带着一块输出的字节——包括 MCP 一块里的载荷，那套协议上没有别的编码。                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `sandbox-bwrap`、`sandbox-seatbelt`、`sandbox-serve`                                                                                          | `hyper`          | 出站代理的 HTTP/1.1 那一半，也是回答远端宿主的那个沙箱端点的 HTTP/1.1 那一半。手写一个解析器就是每个边角情形一个 bug，而守住边界的那几个判断——令牌先于规则、规则先于白名单、白名单先于拨号——本来就是这份代码自己的，与解析器无关。只开 `http1` 加上它需要的 `client` 与 `server`：沙箱的流量不说 HTTP/2，默认那组还带着这个 crate 的宿主不会跑的机器。藏在 `dep:` 后面，所以不启用代理的构建不背一套 HTTP 栈。                                                                                                                                                                      |
| `sandbox-bwrap`、`sandbox-seatbelt`、`sandbox-serve`                                                                                          | `hyper-util`     | `TokioIo`，hyper 的 IO trait 与 tokio 之间的适配器，正是它让同一份代理代码既能对 `bwrap` 桥接转发来的 `UnixStream` 说话，也能对 `seatbelt` 的环回端口或上游代理的 `TcpStream` 说话。只要了 `tokio` 这一块；hyper-util 另外带的客户端与服务端辅助是这个 crate 不用的。                                                                                                                                                                                                                                                                                                               |
| `sandbox-bwrap`、`sandbox-seatbelt`、`sandbox-serve`                                                                                          | `http-body-util` | body 的适配器：`Limited` 在拨号之前就把请求体限制住，`Full` 是这个代理自己写的那页回答。                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `openai`、`anthropic`、`dashscope`、`minimax`、`sandbox-local`、`sandbox-bwrap`、`sandbox-seatbelt`、`sandbox-remote`、`sandbox-serve`、`mcp` | `tokio`          | 对驱动来说是 `time` 模块：一个不出声的流就是超时，而自己造这座钟是生态里已经有的轮子。对远端客户端来说，`time` 是 `wait` 轮询时用的退避。对宿主来说：`process` 与 `io-util` 给管道，`rt` 给读管道的任务，`sync` 给停住的读等的那次唤醒，`macros` 给「子进程退出」与「一次 kill」之间的竞速，`net` 给让 `AllowList` 与 `Proxy` 真正成立的出站代理：`bwrap` 走 Unix socket，`seatbelt` 走环回端口。对 MCP 来源来说：`process` 启动服务器，`sync` 是它连接状态后面那把锁。cargo 会合并 feature，所以只开 `openai` 的构建也会编译进进程相关的机器——一个 crate 服务十个 feature 的代价。 |
| `router-lua`                                                                                                                                  | `mlua`           | `LuaPolicy` 后面的 Lua 5.4 VM。`vendored` 构建自带的 Lua，所以不需要系统 Lua；`lua54` 固定语言版本；`send` 让 VM 及其句柄满足 `Send + Sync`，这样 `Router` 可以跨线程共享。默认 feature 关掉，不会顺带引入 async 或 serde 桥接。                                                                                                                                                                                                                                                                                                                                                    |
| `tracing`                                                                                                                                     | `tracing`        | 这个 crate 对自身工作发出的事件。默认特性关闭、只开 `std`：属性宏和 `log` 桥接是库不需要的东西，订阅者是应用的。`dep:` 让它不进入没有要求它的构建，核心因此仍是三个 crate。                                                                                                                                                                                                                                                                                                                                                                                                         |

`tests/core_dependencies.rs` 同时守住这两半：必需依赖就是上面那三个，而每个可选依赖都必须被某个
feature 以 `dep:` 指名，这样就没有哪个能躺在 manifest 里无人可达。

`tokio` 也是开发依赖，用于 `#[tokio::test]`；`async-trait` 重复一份，供集成测试实现这个 crate 的异步
trait。另外四个也只是开发依赖：`tests/remote_tls.rs` 需要一个它能观察到、而不是只能构建出来的握手，
所以它在自己的监听器上终止 TLS，并签出那个监听器出示的证书；`rmcp` 与 `axum` 为 MCP 测试提供环回端点。

| crate（dev）   | 为什么                                                                                                                                                                  |
| -------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `async-trait`  | 集成测试是独立的 crate，只看得到 `[dev-dependencies]`；手写 `Pin<Box<dyn Future>>` 测的是脱糖而不是 seam。                                                              |
| `tokio`        | `#[tokio::test]`、异步测试的运行时，以及示例里那条接受多线程运行时连接并响应 `SIGTERM` 的监听器。                                                                       |
| `tokio-rustls` | `tests/remote_tls.rs` 的服务端那一半。默认 features 关掉，因为那组会链接 aws-lc-rs，而测试只需要 `rustls` 已经指名的那个 provider。                                     |
| `rcgen`        | 那个测试出示并信任的证书。提交进仓库的 fixture 就是仓库里的一把私钥和一个将来会到的过期时间；每次运行签一张，两者都不必存在。这两个 crate 都不是这个 crate 的生产依赖。 |
| `rmcp`         | MCP 测试的服务端那一半：同一个 crate 的 `server` 构建，跑在一对流和环回 socket 上；发布的代码不带它。                                                                   |
| `axum`         | 那些测试里环回端点的服务端。`rmcp` 自己的测试也用它，而一个比测试本身大一个数量级的测试依赖，本身就是一种事故。                                                         |

其余的依赖都随实现而来，由一个 feature 指名，只有开启那个 feature 时才编译：这个 crate 里没有
一个实现是只要核心构建就会背上的。

缺少某个实现不是疏忽，已经有的实现的形状也不是。`local` 是进程宿主，不是沙箱：它守不住的
每一条边界都声明为 `false`，所以 `Sandbox::open` —— 以及宿主自己的 `Backend::open`——会拒绝一个它
只能假装强制执行的边界。宿主只在它能
做到自己声称的事情、并且是在它声称的平台上时出现；`local` 这个名字既说明了是哪个平台，也说明了
它不做什么。第二个宿主 `bwrap` 声称得更多，因为它把工作交给 bubblewrap：挂载按边界只读或可写，
网络命名空间是真的，两个代理模式则走这个 crate 自己持有的宿主侧代理。第三个宿主 `seatbelt` 只在
macOS 上编译，它把边界交给 `sandbox-exec` 和一份由边界生成的策略。

代理的 HTTP/1.1 那一半交给 `hyper`，而不是这个 crate 自己的解析器：要守住的是一条策略——先令牌，
再规则，再白名单，三者都过了才拨号——而手写解析器只带来每个边角情形一个 bug，对这条策略本身什么也
没说。请求由 `hyper` 读入、头部由它限量、body 由它分帧、响应由它中继；`hyper-util` 的 `TokioIo` 让
同一份代码既能对 `bwrap` 转发来的 `UnixStream` 说话，也能对 `seatbelt` 抵达的环回端口说话；
`http-body-util` 在拨号之前就把请求体限制住。一条连接一个请求是故意保住的：keep-alive 关掉，所以
第一个请求之后流水线过来的字节仍然不会被转发，`CONNECT` 也仍然是把 socket 交出去，而不是去猜它的
字节到哪里为止。

## 错误

一个 `Error` 类型，四个字段：

- `kind`：程序分支判断的依据，封闭集合，看板可以按它分组
- `field`：指向请求中具体位置的点分路径，调用方据此定位
- `message`：给人读的
- `retry_after_millis`：失败自带延迟时，调用方应当等待的毫秒数。调用方读一个字段，而不
  是从 `message` 里解析数字。

模型必须读到的失败是带 `is_error` 的 `ToolResult`。那段文字就是恢复信息，模型读的是内容，
不是状态码。

## 稳定性

从 `0.1.0` 起，`0.1.x` 内公开 API 保持源码兼容，持久化形状保持可读；此前的候选版本可能破坏
兼容。破坏性变化留到 `0.2.0` 并在 changelog 中明确写出。安全修复仍可以拒绝本来就不该接受的输入。沙箱协议有独立的显式版本，会拒绝版本
不匹配的两端，而不是重新解释它们的数据。这些是兼容承诺，不代表 crate 冻结：新能力与新实现仍可以
以兼容方式进入 `0.1.x`。

给公开 enum 的 struct variant 加字段（`Part::Text` 增加 `citations` 与 `transcript`，
`Part::Audio` 增加 `subtitles`）是 Rust 源码破坏性变更，属于 `0.2.0`。构造变体或不带 `..`
地解构其字段会编译失败（模式中是 `E0027`），而 `Part::Text { text, .. }`、`Part::Audio { .. }`
以及对九个 `PartKind` 变体的穷举匹配仍可编译。旧 JSON 保持可读，因为新字段有默认值并在默认时
跳过；`0.1.0` 读取新 JSON 时没有 `deny_unknown_fields`，会忽略新增字段，如果经它往返就会丢失
引用、转写元数据与字幕。
