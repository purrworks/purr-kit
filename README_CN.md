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

一个 crate：核心是你总会拿到的那部分，实现由你选择开启。实现放在它服务的能力内部——
`inference/driver/`、`inference/router/`、`sandbox/host/`、`sandbox/proto/` 与 `sandbox/serve/`、
`skill/index/`、`tool/mcp/`——所以驱动绑的是供应商，路由策略绑的是一段脚本，沙箱宿主绑的是平台，
互不渗漏。

| Feature            | 绑定什么                                          | 增加什么                                                                                                                                                                                                      |
| ------------------ | ------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `skill-directory`  | 一个装着 `SKILL.md` 的目录                        | `skill::index::Directory`：从 frontmatter 解析、用 BM25 排序的目录册；以及 `Live`，同一份目录册在锁外重建、整体换掉                                                                                           |
| `router-lua`       | 一段 Lua 脚本，跑在自带的 Lua 5.4 VM 上           | `inference::router::LuaPolicy`：用 Lua 写的 `RoutingPolicy`，只带纯标准库——没有 `os`、`io`、`package`、`debug`、受保护调用、字符串模式匹配、文件加载或网络——从安全的请求摘要返回 provider、model 与 operation |
| `openai`           | 某个供应商的 HTTP 端点                            | `inference::driver::openai`：responses 面上的一个文本回合（整段或流式，支持用户图片/文件与工具图片结果）、图像、语音与转写、向量、判定                                                                        |
| `anthropic`        | 某个供应商的对话端点                              | `inference::driver::anthropic`：`POST /v1/messages`，整段或流式，带工具调用和回放所需的思考                                                                                                                   |
| `dashscope`        | 某个供应商的原生 `/api/v1` 接口                   | `inference::driver::dashscope`：原生对话（文本或媒体，整段或流式，带工具、思考、搜索和逐内容项媒体参数）、同步图片、Qwen-TTS 与 Qwen-Audio-TTS、短音频转写，以及文本/多模态向量                               |
| `minimax`          | 某个供应商的媒体接口                              | `inference::driver::minimax`：H3 文生图与图片编辑（`ImagesOptions`），以及 T2A 语音合成（`SpeechOptions`），整段或流式；对话仍归 `anthropic`，视频返回 `Unsupported`                                          |
| `sandbox-local`    | 这台机器上的一个进程                              | 一个宿主：启动真实进程，给它白名单环境变量，按游标读输出，也能杀掉它——但它不限制任何东西，而这它是说出来的，不是装出来的                                                                                      |
| `sandbox-bwrap`    | Linux 命名空间、挂载与 `bwrap` 二进制             | 一个宿主：把读、写挂载、空根文件系统和一个网络命名空间交给 bubblewrap，并通过 Unix socket 上的宿主侧代理实现 `AllowList` 与 `Proxy`；读或写列表留空就是整个宿主，只读或可写                                   |
| `sandbox-seatbelt` | 由 `sandbox-exec` 执行的 macOS Seatbelt 策略      | 一个宿主：把 `(deny default)` 加读写子路径交给 `sandbox-exec`，并让同一个代理走一个环回端口和每个边界自己抽的令牌                                                                                             |
| `sandbox-remote`   | 一条连到替边界作答的端点的连接                    | 远端这一对的客户端那一半：`Backend`、`SessionManager` 与 `Session`，工作是连接另一头的请求                                                                                                                    |
| `sandbox-serve`    | 一条被接受的字节流，在上面回答 HTTP/1.1           | 远端这一对的服务端那一半：`sandbox::serve::Endpoint`，一个 `Sandbox` 回答的那些路由，每条连接为一种 `Identity` 作答                                                                                           |
| `mcp`              | 一个 MCP 服务器：子进程、一对流或 Streamable HTTP | `tool::Mcp`：一个服务器的工具作为 `Source`；结果逐块映射，或者拒绝；`http_with_client` 接受调用方自己的 `reqwest::Client`，用于认证、TLS 与 proxy 配置                                                        |
| `tracing`          | `tracing` crate，订阅者留给应用                   | 这个 crate 对自己工作发出的事件：时长、线上过了什么、派发之前做的决定，以及安静地成功了的工作                                                                                                                 |

一个 feature 就是一个你亲手写下的名字：`default = []` 意味着核心只需要三个依赖，而没写下的实现
根本不在你的依赖图里。

`sandbox-bwrap` 需要外部的 `bwrap` 二进制，`AllowList` 与 `Proxy` 模式还需要边界内有 `socat`
和一个 shell；它只为 Linux 目标编译。`sandbox-seatbelt` 需要平台自己的 `sandbox-exec`，打开边界
时会先探测它，只为 macOS 编译。平台不对的构建不会带上一个拒绝每一次会话的宿主，而是什么都不带。

`sandbox-serve` 是端点那一半，不是宿主：它编译的是 `sandbox-remote` 连过去的那台 HTTP/1.1
服务器，所以只调模型的构建不会背上一个服务器。`tracing` 不启用任何实现；它打开这个 crate
对自己工作发出的事件，没有它时不发事件、不对字段求值，也不为它们读时钟。

## 快速开始

加入 crate、一个实现 feature，以及应用自己选择的运行时：

```toml
[dependencies]
purr-kit = { version = "0.1.0", features = ["openai"] }
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
```

下面是一次完整的模型调用，密钥从 `OPENAI_API_KEY` 读取。其他 driver 也返回同一个 `Provider`
入口；对话以及之后的工具往返仍由应用自己拥有。

```rust
use purr_kit::inference::driver::openai::{Auth, Config, Driver, Extra};
use purr_kit::inference::{ModelRef, ModelRequest};
use purr_kit::Message;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let driver = Driver::new(Config::new(
        Auth::Bearer(std::env::var("OPENAI_API_KEY")?),
        Extra::default(),
    ))?;
    let response = driver
        .provider()
        .generate(
            &ModelRef::new("openai/gpt-5")?,
            ModelRequest {
                messages: vec![Message::user("Say hello in one sentence.")].into(),
                ..ModelRequest::default()
            },
        )
        .await?;
    println!("{}", response.message.content.as_text());
    Ok(())
}
```

能力受限的工具见 `examples/tools`，operation-aware 路由见 `examples/router`，应用自己拥有的
Agent loop 见 `examples/persona`。技能与沙箱示例列在下方。

## 模块

| 模块        | 里面是什么                                                                                                                                                                                                                                                                                                                                            |
| ----------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `error`     | 一种错误形状，带一个指向请求具体位置的坐标。                                                                                                                                                                                                                                                                                                          |
| `message`   | `Message`、`Content`、`Part`、`ToolCall`、`ToolResult`、`ToolName`、`ToolDefinition`、`Citation`、`CitationLocation`、`TextRange`、`TimedSpan`、`TranscriptMeta`。                                                                                                                                                                                    |
| `inference` | 模型身份、能力、上限与生命周期、调用形状、请求测量、流式事件、随答案返回的账目，以及路由：过滤并排序已注册目标、分类并选中一个、通过选中的供应商派发。                                                                                                                                                                                                |
| `sandbox`   | 边界及其四个维度、后端能强制执行什么，以及它跑的那些会话。在 `sandbox-serve` 与 `sandbox-remote` 后面，是端点与客户端共说的那套协议，以及端点为每条连接作答所用的 `Identity`。                                                                                                                                                                        |
| `tool`      | `Tool`、`Registry`、`Binding`、`CapSet`、`CapabilitySlot`：真正执行的那一半。`Progress`、`ToolProgressSink`：工具运行时上报的 `Part`，不进入对话。`ToolIndex`、`Lexical`：目录大到放不进 prompt 时怎么找一个。`Source`、`Refresh`：这些工具从哪来。`Described`：描述由调用方自己写的工具。`Mcp`：一个作为来源的 MCP 服务器，藏在 `mcp` feature 后面。 |
| `search`    | `Query`、`Document`、`Bm25`：一个问题、一个待排序的东西，以及名字与描述上的 Okapi BM25。                                                                                                                                                                                                                                                              |
| `skill`     | `Skill`、`SkillName`、`SkillMeta`、`SkillIndex`、`Sources`：小而可发现的说明。                                                                                                                                                                                                                                                                        |
| `tracing`   | 遥测层，crate 内部使用：`event!` 与 `span!` 两个宏，以及决定什么能成为一条事件的三条规则。`tracing` 特性关闭时不发事件、返回单位 span，且不对字段求值。                                                                                                                                                                                               |

路由会在分类器或策略运行之前硬过滤已注册目标；生成调用的 `RoutingPolicy` 负责选择 `Operation`，该 operation 会通过按 operation 工作的 `Provider`/`Generator` seam 传给按 operation 声明支持种类和接受 options 的驱动（不带 operation 的直接 `Provider` 方法保留为兼容包装）。路由后的响应必须匹配选中的规范模型、已声明的输出种类和已声明的 token 上限；目标的 `max_output_tokens` 上限只会填入 `Chat` 请求，不会注入图片、语音或转写请求形状。请求测量是调用方的断言——crate 既不统计 token 也不解析 URL。直接调用 `Provider` 不会获得 Router 的可用性过滤、模型目录或响应检查。

`Provider` 组合可选的 generator、embedder 与 decider 能力：`Provider::new` 接一个 generator，`Provider::from_embedder` 与 `Provider::from_decider` 构造只提供对应操作的供应商，而没有 generator 时，合法生成请求会在现有请求形状校验之后于 `operation` 上报 `Unsupported`（畸形请求仍先报 `Invalid`）。`SkillIndex` 与 `ToolIndex` 是异步的，好让远程索引等待自己的 I/O；这些 trait 不创建 runtime、线程或后台任务，本地快照保持同步。

依赖只有一个方向：

```text
error ← message ← inference ← tool
             ↖     ↙  sandbox ←┘
              ↖  search  skill ←┘
```

除了你自己的代码，没有东西依赖 `tool`，所以它下面的每一层都能脱离它使用。`search` 在所有模块之下，
不依赖任何东西：它只给一个名字和一段描述排序，并不知道它们描述的是什么。

## 不包含什么

没有循环、没有存储、没有会话服务，也没有工具：工具是你自己的代码，这个 crate 提供跑工具的机制而
不提供任何工具。驱动有四个——`openai`，覆盖一个供应商的几个端点；`anthropic`，覆盖那个
供应商唯一算得上「一次对话」的端点；`dashscope`，覆盖该供应商原生的对话、图片、语音、转写和向量操作；
以及 `minimax`，覆盖该供应商的图片生成与编辑，以及语音合成——都藏在 feature 后面，代码属于
`inference/driver/`，挨着它们实现的那些 trait。沙箱宿主有四个——`sandbox-local`，启动一个进程、不限制任何东西；`sandbox-bwrap`，把读、写根
目录和一个网络命名空间交给 bubblewrap；`sandbox-seatbelt`，把读、写子路径交给一份 macOS
Seatbelt 策略；以及 `sandbox-remote`，自己什么也不限制，端点报什么它就报什么——各自藏在自己的
feature 后面，因为跑一个会话需要 tokio 运行时。工具来源也有一个——`mcp`：它通过
子进程、一对流或一个 Streamable HTTP 端点连到一个服务器，并用应用自己的来源所用的同一个 `Source`
接缝把它的工具列出来。

`openai` 驱动不包含原生 assistant 媒体回放。当响应把图片、音频、视频或文件放在 assistant
消息中，而应用希望模型再次看到这些媒体时，应用要新建一条 `Role::User` 消息并携带需要的
`Part`；驱动不会擅自把 assistant 媒体改成 user 内容，也不会拼成文本，而是以其精确坐标上的
`Unsupported` 拒绝。即使 OpenAI schema 允许某些 assistant 输入媒体块，本驱动仍选择这条显式的
应用层契约。`Reasoning` 回放遵循各自的厂商原生 `source`/`id`/`signature` 规则，工具返回的图片走
`Tool` 消息的 `function_call_output`；两者都不属于 assistant 媒体回放。

## 类型放哪

**声明式类型放 `message`，可执行代码放 `tool`。** `ToolDefinition` 和 `ToolName` 和消息放在
一起，因为两者都是模型读的输入。放在这里还避免了一个循环依赖：`inference` 需要
`ToolDefinition`，而工具可能会调模型，如果从 `tool` 里指名它，两个模块就会互相依赖。

**依赖只向下。** `inference` 不知道谁在调它，`sandbox` 不知道工具是什么，`skill` 不知道
自己从哪里挂载。

## 为什么没有循环

允许几轮、工具调用是否并行、什么时候停，这些都是应用的策略。用 `ModelRequest`、
`GenerateResponse`、`ToolResult` 拼出循环只需要几十行，而每个应用对这些问题的答案都不同。

## 示例

`examples/` 下的每个目录都是一个程序，各自带 README。检查会编译每一个目标，`make examples`
还会实际运行 `tools`、`router`、`skills` 和 `persona`，因为它们不需要密钥或网络。需要真实密钥或外部安装包
的示例只编译，不在检查中运行。

| 示例                     | 命令                                                                                                                                  | 展示什么                                                                                                                                                                      |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `openai`                 | `cargo run --example openai --features openai`                                                                                        | 一个文本回合、工具的往返、一次流式回答、一张图、一段合成语音、一段转写、两个向量和一个选择题；需要真实密钥。                                                                  |
| `anthropic`              | `cargo run --example anthropic --features anthropic`                                                                                  | 一个端点、三次调用：一个文本回合、工具的往返，以及由帧拼装出的流式回答；需要真实密钥。                                                                                        |
| `dashscope`              | `cargo run --example dashscope --features dashscope`                                                                                  | 各自独立的调用：文本、工具往返、流式回答、原生多候选、内联图片回合、向量、生成图片、TTS 与 ASR；需要真实密钥。                                                                |
| `minimax`                | `cargo run --example minimax --features minimax`                                                                                      | 一张整段和一张流式的 H3 图片，以及一段整段和一段流式的 T2A 语音（带字幕）；需要真实密钥。                                                                                     |
| `persona`                | `cargo run --example persona --features sandbox-local,skill-directory`                                                                | 验收示例：一个 persona、三个应用侧工具和一个四步循环，跑在脚本化的 provider 上，不需要密钥也不需要网络。                                                                      |
| `router`                 | `cargo run --example router`                                                                                                          | 混合 provider 的脚本化路由示例：目标别名、按 provider 投影 options，以及应用自己负责的 fallback。                                                                             |
| `serve` + `serve-client` | `cargo run --example serve --features sandbox-local,sandbox-serve`，然后 `cargo run --example serve-client --features sandbox-remote` | 一个通过 Unix socket 作答的沙箱，每条连接一种身份；以及一个客户端：打开边界，在上面跑一个会话。给客户端加 `-- --confined`，就是要求服务端宿主必须守住一条边界——守不住就拒绝。 |
| `skills`                 | `cargo run --example skills --features skill-directory`                                                                               | 一个装着 `SKILL.md` 的目录读成目录册：名字、描述、警告，以及每段正文在哪。                                                                                                    |
| `tools`                  | `cargo run --example tools`                                                                                                           | 两个工具和一个注册表，不用任何 feature：类型声明的能力、装配时发现的缺口、把失败的调用变成 `is_error` 内容，以及通过 sink 上报的进度。                                        |
| `mcp`                    | `cargo run --example mcp --features mcp`                                                                                              | 一个作为子进程启动的 MCP 服务器，工具通过 `Source` 列出；需要 `PATH` 上有 Node.js 和 `npx`。                                                                                  |

## 延伸阅读

完整布局与这样划分的理由见
[docs/CN/architecture.md](https://github.com/purrworks/purr-kit/blob/main/docs/CN/architecture.md)，
它指向各子系统的文档：
[docs/CN/sandbox.md](https://github.com/purrworks/purr-kit/blob/main/docs/CN/sandbox.md)、
[docs/CN/tools.md](https://github.com/purrworks/purr-kit/blob/main/docs/CN/tools.md)、
[docs/CN/skills.md](https://github.com/purrworks/purr-kit/blob/main/docs/CN/skills.md) 与
[docs/CN/telemetry.md](https://github.com/purrworks/purr-kit/blob/main/docs/CN/telemetry.md)。
各版本之间的变化见 [CHANGELOG.md](https://github.com/purrworks/purr-kit/blob/main/CHANGELOG.md)。

## 状态

`0.1.0`，首个公开版本。`0.1.0` 之前的候选版本可能破坏兼容。从 `0.1.0` 起，`0.1.x`
内公开 API 与持久化线路形状保持兼容；破坏性变化留到 `0.2.0`，并记录在 changelog。沙箱协议另有
显式版本，不兼容的两端会被拒绝，而不会被悄悄按另一种含义解释。

由 [purrworks](https://github.com/purrworks) 构建。
