# Computer-Use Agent (CUA)

OS-independent Computer-Use Agent (PFA) built around screenshot-based perception and simulated human mouse/keyboard interaction.

## Setup (Windows PowerShell)

From a fresh clone:
<div align="center">

<img src="https://api.iconify.design/lucide/monitor-smartphone.svg?color=%236366F1" width="64" height="64" alt="CUA logo" />

# Cross-Platform Computer-Use Agent

### See the screen. Understand the context. Act like a human. Verify the result.

A modular, OS-independent **Computer-Use Agent (CUA)** that operates desktop applications through visual observation and human-like mouse and keyboard interaction.

<p>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/Models-OpenRouter-6366F1?style=flat-square&logo=openai&logoColor=white" alt="OpenRouter" />
  <img src="https://img.shields.io/badge/Schemas-Pydantic-E92063?style=flat-square&logo=pydantic&logoColor=white" alt="Pydantic" />
  <img src="https://img.shields.io/badge/Tests-pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white" alt="pytest" />
  <img src="https://img.shields.io/badge/Lint-Ruff-D7FF64?style=flat-square&logo=ruff&logoColor=black" alt="Ruff" />
  <img src="https://img.shields.io/badge/Platforms-Windows%20%7C%20Linux%20%7C%20macOS-0F9D8A?style=flat-square" alt="Cross-platform" />
  <img src="https://img.shields.io/badge/Status-Research%20%26%20Development-F59E0B?style=flat-square" alt="Status" />
</p>

<sub>Research project &nbsp;·&nbsp; Computer Use &nbsp;·&nbsp; Visual Agents &nbsp;·&nbsp; Desktop Automation</sub>

</div>

---

## <img src="https://api.iconify.design/lucide/book-open.svg?color=%236366F1" width="26" height="26" align="center" /> Overview

This project explores an intelligent agent that interacts with desktop applications the way a human user does.

Instead of using application-specific integrations, the agent observes the screen, understands the visible interface, reasons about the request, performs mouse and keyboard actions, and checks whether those actions worked.

The goal is a **reusable, modular and operating-system-independent architecture** that can be adapted to different desktop environments and applications.

### <img src="https://api.iconify.design/lucide/target.svg?color=%238B5CF6" width="22" height="22" align="center" /> Main objective

Build an agent that can:

- Understand natural-language instructions.
- Interpret desktop interfaces using **screenshots only**.
- Discover files and interface elements visually, without predefined paths or coordinates.
- Plan and execute mouse and keyboard actions.
- Verify actions and recover from failures.
- Run with cloud models or, where hardware and model support permit, locally.

> [!IMPORTANT]
> **Core principle:** the agent interacts with the target application through the same visible interface available to a human. It must not inspect the application's internal structure or bypass its graphical interface.

---

## <img src="https://api.iconify.design/lucide/workflow.svg?color=%236366F1" width="26" height="26" align="center" /> Functional architecture

The target workflow follows this sequence:

```mermaid
flowchart TD
    A([User Request]) --> B[Screen Capture]
    B --> C[Image Processing]
    C --> D[Context Understanding · VLM]
    D --> E[Reasoning · LLM]
    E --> F[Action Decision]
    F --> G[Mouse & Keyboard Execution]
    G --> H[Visual Verification]
    H --> I{Expected result achieved?}
    I -- Yes --> J[Update task state]
    I -- No --> K[Recover / Re-plan]
    K --> B
    J --> L{Task complete?}
    L -- No --> B
    L -- Yes --> M([Report result])

    classDef input fill:#6366F1,stroke:#4F46E5,color:#fff;
    classDef ai fill:#8B5CF6,stroke:#7C3AED,color:#fff;
    classDef act fill:#0F9D8A,stroke:#0B7A6B,color:#fff;
    classDef check fill:#F59E0B,stroke:#D97706,color:#fff;
    classDef fail fill:#EF4444,stroke:#DC2626,color:#fff;
    class A,M input;
    class D,E,F ai;
    class B,C,G act;
    class H,I,L check;
    class K fail;
```

### <img src="https://api.iconify.design/lucide/puzzle.svg?color=%238B5CF6" width="22" height="22" align="center" /> Component responsibilities

| | Component | Responsibility |
|:-:|---|---|
| <img src="https://api.iconify.design/lucide/camera.svg?color=%236366F1" width="20" /> | **Screen Capture** | Capture the visible desktop as an image. |
| <img src="https://api.iconify.design/lucide/crop.svg?color=%236366F1" width="20" /> | **Image Processing** | Prepare screenshots, for example by resizing or cropping. |
| <img src="https://api.iconify.design/lucide/eye.svg?color=%238B5CF6" width="20" /> | **VLM — Visual Understanding** | Interpret screenshots and identify visible interface elements and their locations. |
| <img src="https://api.iconify.design/lucide/brain.svg?color=%238B5CF6" width="20" /> | **LLM — Reasoning Engine** | Understand instructions, create plans, select actions and re-plan when needed. |
| <img src="https://api.iconify.design/lucide/shield-check.svg?color=%230F9D8A" width="20" /> | **Decision & Validation** | Convert decisions into structured actions and reject invalid or unsafe actions. |
| <img src="https://api.iconify.design/lucide/mouse-pointer-click.svg?color=%230F9D8A" width="20" /> | **Action Executor** | Send mouse and keyboard input through the platform adapter. |
| <img src="https://api.iconify.design/lucide/scan-search.svg?color=%23F59E0B" width="20" /> | **Verification** | Observe the new screen and assess whether the expected result was reached. |
| <img src="https://api.iconify.design/lucide/git-fork.svg?color=%236366F1" width="20" /> | **Orchestrator** | Coordinate the loop, maintain task state, handle limits and record outcomes. |

The LLM and VLM are separate **logical responsibilities**. They may use different models, or a single multimodal model may provide both capabilities behind separate interfaces.

---

## <img src="https://api.iconify.design/lucide/layers.svg?color=%236366F1" width="26" height="26" align="center" /> OS-independent design

The agent's reasoning, perception, task state, action schemas and orchestration must not depend on a particular operating system.

Low-level desktop operations differ between operating systems. These differences are isolated behind interchangeable **platform adapters**:

```mermaid
flowchart TB
    subgraph CORE[OS-independent CUA core]
      O[Orchestrator]
      P[Perception · VLM]
      R[Reasoning · LLM]
      V[Action validation & verification]
      O <--> P
      O <--> R
      O <--> V
    end
    CORE <--> API[Platform adapter interface]
    API <--> W[Windows adapter]
    API <--> L[Linux adapter]
    API <--> M[macOS adapter]
    W <--> WD[Desktop environment]
    L <--> LD[Desktop environment]
    M <--> MD[Desktop environment]

    classDef core fill:#6366F1,stroke:#4F46E5,color:#fff;
    classDef adapter fill:#0F9D8A,stroke:#0B7A6B,color:#fff;
    class O,P,R,V core;
    class API,W,L,M adapter;
```

Every adapter exposes the same generic capabilities:

- Capture the screen and report screen dimensions.
- Click and double-click at coordinates.
- Type text and press keys or shortcuts.
- Scroll and, if required, perform drag operations.

The core agent calls only this common interface. Platform-specific details stay inside the matching adapter.

### <img src="https://api.iconify.design/lucide/ban.svg?color=%23EF4444" width="22" height="22" align="center" /> Interaction boundaries

The target applications must be understood through visual information only.

| <img src="https://api.iconify.design/lucide/circle-check.svg?color=%2316A34A" width="18" align="center" /> Allowed | <img src="https://api.iconify.design/lucide/circle-x.svg?color=%23EF4444" width="18" align="center" /> Not allowed for target-application understanding or interaction |
|---|---|
| Screenshots and image processing | DOM inspection |
| OCR performed on screenshot pixels, if needed | Accessibility tree or semantic UI inspection |
| Visual identification of controls | Application or business APIs |
| Mouse and keyboard simulation | Direct application database access |
| Visual verification after actions | Direct filesystem operations that bypass the file manager |

> [!NOTE]
> Native OS mechanisms may be required to capture pixels and send mouse or keyboard input. This does **not** authorize using accessibility information or application-specific semantics to understand the target interface.

---

## <img src="https://api.iconify.design/lucide/cloud-cog.svg?color=%236366F1" width="26" height="26" align="center" /> AI model integration — OpenRouter

OpenRouter is the planned gateway for cloud-based LLM and VLM inference. The project talks to its API directly with **HTTPX**; the OpenAI Python SDK is not required.

```text
                    CUA Core
                       │
             ┌─────────┴─────────┐
             │                   │
        LLM Provider         VLM Provider
        (reasoning)          (perception)
             │                   │
             └─────────┬─────────┘
                       │
                     HTTPX
                       │
                  OpenRouter
                       │
             ┌─────────┴─────────┐
             │                   │
        LLM model           Vision model
```

The selected VLM must support image input. Model names are configuration values, not hard-coded dependencies, so models can be compared without changing the CUA core.

### <img src="https://api.iconify.design/lucide/key-round.svg?color=%238B5CF6" width="22" height="22" align="center" /> Environment configuration

Create a `.env` file in the project root:

```env
OPENROUTER_API_KEY=your_openrouter_api_key
OPENROUTER_LLM_MODEL=your_reasoning_model
OPENROUTER_VLM_MODEL=your_vision_model
```

Keep secrets out of source control. Add `.env` to `.gitignore` and commit only a placeholder such as `.env.example`.

> [!NOTE]
> **Local execution:** OpenRouter is a cloud API gateway. Local inference is a separate option that should be implemented through interchangeable model-provider interfaces. Using OpenRouter does not mean the models run locally.

---

## <img src="https://api.iconify.design/lucide/folder-tree.svg?color=%236366F1" width="26" height="26" align="center" /> Proposed project structure

This is the **target structure**. Directories can be added step by step as the implementation grows.

```text
computer-use-agent/
│
├── README.md
├── requirements.txt
├── requirements-dev.txt
├── .env.example
├── .gitignore
│
├── config/
│   ├── settings.yaml
│   ├── models.yaml
│   └── safety.yaml
│
├── src/
│   └── cua/
│       ├── main.py
│       ├── orchestrator.py
│       ├── core/
│       │   ├── agent.py
│       │   ├── state.py
│       │   ├── task.py
│       │   └── action_schema.py
│       ├── perception/
│       │   ├── screenshot_capture.py
│       │   ├── image_processor.py
│       │   ├── vlm_observer.py
│       │   └── visual_grounding.py
│       ├── reasoning/
│       │   ├── llm_planner.py
│       │   ├── action_controller.py
│       │   └── prompts/
│       ├── providers/
│       │   ├── llm_provider.py
│       │   ├── vlm_provider.py
│       │   ├── openrouter/
│       │   └── local/
│       ├── platforms/
│       │   ├── base.py
│       │   ├── windows/
│       │   ├── linux/
│       │   └── macos/
│       ├── execution/
│       │   ├── executor.py
│       │   ├── mouse.py
│       │   └── keyboard.py
│       ├── verification/
│       │   ├── action_verifier.py
│       │   └── task_verifier.py
│       ├── safety/
│       │   ├── permissions.py
│       │   ├── action_validator.py
│       │   ├── approval_manager.py
│       │   └── privacy.py
│       └── utils/
│           ├── logger.py
│           └── screenshot_manager.py
│
├── scenarios/
│   ├── local_files/
│   ├── email/
│   └── erp/
│
├── evaluation/
│   ├── benchmark.py
│   ├── metrics.py
│   └── reports.py
│
├── experiments/
│   ├── configurations/
│   └── results/
│
└── tests/
    ├── test_planner.py
    ├── test_perception.py
    ├── test_execution.py
    └── test_verification.py
```

---

## <img src="https://api.iconify.design/lucide/briefcase.svg?color=%236366F1" width="26" height="26" align="center" /> Initial use cases

The architecture is meant to be reusable across desktop applications. Initial scenarios:

| | Scenario | Example instruction | Main capabilities tested |
|:-:|---|---|---|
| <img src="https://api.iconify.design/lucide/folder-open.svg?color=%23F59E0B" width="20" /> | **Local files** | “Find the mechanical invoice from November and move it to the Finance folder.” | Visual navigation, file discovery, document inspection, folder organization and verification. |
| <img src="https://api.iconify.design/lucide/mail.svg?color=%236366F1" width="20" /> | **Email** | “Find the email containing the supplier's invoice and open it.” | Browser navigation, visual search and content inspection. |
| <img src="https://api.iconify.design/lucide/building-2.svg?color=%230F9D8A" width="20" /> | **ERP** | “Find the purchase order for this supplier and check its status.” | Application navigation, visual context understanding and multi-step interaction. |

For local-file tasks, the agent must discover file and folder locations through the graphical file manager. It must not use `os`, `pathlib`, `shutil`, shell commands or direct filesystem queries to do the task. A separate evaluation script may inspect the final filesystem state after the run, as long as it is not exposed to the agent as an action tool.

---

## <img src="https://api.iconify.design/lucide/download.svg?color=%236366F1" width="26" height="26" align="center" /> Installation

### Requirements

- Python **3.11 or 3.12** recommended.
- A desktop environment where screen capture and mouse/keyboard input are permitted.
- An OpenRouter API key for cloud model inference.
- An LLM for reasoning and a vision-capable model for screenshot understanding.
- Platform-specific system dependencies or permissions may be needed by desktop interaction libraries.

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd computer-use-agent
```

### 2. Create a virtual environment

**Windows — PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

## Running Tests

Unit tests (mocked, safe — no real desktop actions):

```powershell
python -m pytest tests/unit -v
```

Coverage report:

```powershell
python -m pytest --cov=cua
```

Linter:

```powershell
ruff check .
```

## Manual Smoke Test (Windows)

Captures the primary screen, verifies dimensions, and moves the cursor to the center of the screen without clicking or typing:

```powershell
python tests/manual_smoke_test.py
```
```

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For development and testing tools:

```bash
pip install -r requirements-dev.txt
```

### 4. Configure environment variables

Create `.env` using the example above and add your OpenRouter API key and model identifiers. Never commit the real `.env` file.

> [!WARNING]
> **Implementation status:** installing dependencies only prepares the development environment. It does not mean the complete agent is implemented or ready to run. The entry point and modules will be added as the project progresses.

---

## <img src="https://api.iconify.design/lucide/package.svg?color=%236366F1" width="26" height="26" align="center" /> Dependencies

| Library | Purpose |
|---|---|
| <img src="https://api.iconify.design/lucide/monitor.svg?color=%236366F1" width="16" align="center" /> `mss` | Cross-platform screenshot capture. |
| <img src="https://api.iconify.design/lucide/image.svg?color=%236366F1" width="16" align="center" /> `Pillow` | Image loading and processing. |
| <img src="https://api.iconify.design/lucide/mouse-pointer-2.svg?color=%236366F1" width="16" align="center" /> `PyAutoGUI` | Mouse and keyboard simulation. |
| <img src="https://api.iconify.design/lucide/globe.svg?color=%236366F1" width="16" align="center" /> `httpx` | HTTP communication with OpenRouter and other model endpoints. |
| <img src="https://api.iconify.design/lucide/shield-check.svg?color=%236366F1" width="16" align="center" /> `pydantic` | Typed schemas and action validation. |
| <img src="https://api.iconify.design/lucide/file-key.svg?color=%236366F1" width="16" align="center" /> `python-dotenv` | Load environment variables from `.env`. |
| <img src="https://api.iconify.design/lucide/file-cog.svg?color=%236366F1" width="16" align="center" /> `PyYAML` | Read YAML configuration files. |
| <img src="https://api.iconify.design/lucide/refresh-cw.svg?color=%236366F1" width="16" align="center" /> `tenacity` | Retry handling for transient failures. |
| <img src="https://api.iconify.design/lucide/flask-conical.svg?color=%230F9D8A" width="16" align="center" /> `pytest` | Automated tests. |
| <img src="https://api.iconify.design/lucide/chart-pie.svg?color=%230F9D8A" width="16" align="center" /> `pytest-cov` | Test coverage reports. |
| <img src="https://api.iconify.design/lucide/spell-check.svg?color=%230F9D8A" width="16" align="center" /> `ruff` | Linting and code-quality checks. |

Model-specific local inference libraries should be added only after the models are selected and the hardware experiments are defined. This avoids installing large, unnecessary dependencies too early.

---

## <img src="https://api.iconify.design/lucide/shield.svg?color=%23EF4444" width="26" height="26" align="center" /> Safety, privacy and reliability

The agent can affect real applications and user data. Safety must be part of the architecture, not an afterthought.

| | Principle | What it means |
|:-:|---|---|
| <img src="https://api.iconify.design/lucide/lock.svg?color=%23EF4444" width="18" /> | **Permission boundaries** | Restrict the agent to explicitly authorized tasks and environments. |
| <img src="https://api.iconify.design/lucide/user-check.svg?color=%23EF4444" width="18" /> | **Human approval** | Require confirmation before destructive, irreversible or externally visible actions, such as deleting files or sending messages. |
| <img src="https://api.iconify.design/lucide/list-checks.svg?color=%23EF4444" width="18" /> | **Action validation** | Validate every model-proposed action against an explicit action schema and policy. |
| <img src="https://api.iconify.design/lucide/scan-eye.svg?color=%23EF4444" width="18" /> | **Visual verification** | Do not treat a dispatched click or keystroke as proof of success. |
| <img src="https://api.iconify.design/lucide/life-buoy.svg?color=%23EF4444" width="18" /> | **Failure handling** | Support timeouts, retries, re-observation and replanning with a bounded action count. |
| <img src="https://api.iconify.design/lucide/database.svg?color=%23EF4444" width="18" /> | **Data minimization** | Avoid sending screenshots or documents to cloud models unless needed and authorized. |
| <img src="https://api.iconify.design/lucide/key-round.svg?color=%23EF4444" width="18" /> | **Secret protection** | Keep API keys out of source code, logs and screenshots. |
| <img src="https://api.iconify.design/lucide/test-tubes.svg?color=%23EF4444" width="18" /> | **Experiment isolation** | Begin with synthetic data and dedicated test folders or virtual machines. |
| <img src="https://api.iconify.design/lucide/scroll-text.svg?color=%23EF4444" width="18" /> | **Auditability** | Record actions, timestamps, model identifiers and verification outcomes while avoiding unnecessary sensitive content. |

> [!CAUTION]
> Cloud inference sends the relevant prompt and image data to the selected provider. For confidential work, evaluate local inference and the applicable data-handling terms before using real business information.

---

## <img src="https://api.iconify.design/lucide/flask-conical.svg?color=%236366F1" width="26" height="26" align="center" /> Testing and evaluation

The project should be evaluated through repeatable scenarios, not demonstrations alone.

| Metric | What it measures |
|---|---|
| Task success rate | Percentage of tasks completed correctly. |
| End-to-end execution time | Time from instruction to verified completion. |
| Number of actions | Mouse and keyboard actions required per task. |
| Perception accuracy | Correct identification of relevant visible elements. |
| Action success rate | Percentage of actions that produce the expected visual state. |
| Recovery rate | Percentage of induced failures from which the agent recovers. |
| Resource consumption | CPU, RAM, GPU and model-inference usage. |
| Cross-platform consistency | Performance differences across supported operating systems and desktop environments. |

Each experiment should record:

- Scenario and initial environment.
- Operating system, version, display resolution and scaling.
- LLM/VLM provider and exact model identifiers.
- Prompt and configuration versions.
- Number of actions, retries and verification outcomes.
- Execution time and resource measurements.
- Final result and relevant error logs.

Run the same scenario with controlled initial conditions when comparing models or platforms.

### Development checks

```bash
pytest
pytest --cov=src/cua --cov-report=term-missing
ruff check .
```

These commands become applicable as the matching test modules and package are implemented.

---

## <img src="https://api.iconify.design/lucide/map.svg?color=%236366F1" width="26" height="26" align="center" /> Development roadmap

- [ ] **Phase 1 — Platform abstraction:** define the common desktop adapter interface and implement one platform adapter.
- [ ] **Phase 2 — Visual perception:** capture screenshots and connect a vision-capable model through OpenRouter.
- [ ] **Phase 3 — Reasoning:** connect the LLM planner and define structured task and action schemas.
- [ ] **Phase 4 — Execution:** implement validated mouse and keyboard actions.
- [ ] **Phase 5 — Closed-loop agent:** connect observation, reasoning, execution and verification in the orchestrator.
- [ ] **Phase 6 — Safety and recovery:** add approval policies, timeouts, retries and replanning.
- [ ] **Phase 7 — Local-file benchmark:** evaluate discovery and organization tasks in an isolated test environment.
- [ ] **Phase 8 — Cross-platform evaluation:** implement and compare additional platform adapters.
- [ ] **Phase 9 — Local inference study:** measure feasibility, resource use and performance of local LLM/VLM execution.
- [ ] **Phase 10 — Application scenarios:** extend the validated core to email and ERP workflows.

---

## <img src="https://api.iconify.design/lucide/graduation-cap.svg?color=%236366F1" width="26" height="26" align="center" /> Research direction

The project focuses on the practical challenges of visual computer use:

1. Understanding unfamiliar interfaces from pixels.
2. Grounding model decisions in visible screen coordinates.
3. Maintaining context across multi-step tasks.
4. Handling uncertainty and unexpected interface states.
5. Verifying actions instead of assuming success.
6. Measuring portability, reliability, latency and resource requirements.

Useful starting points for research and benchmarking:

- <img src="https://api.iconify.design/lucide/external-link.svg?color=%236366F1" width="14" align="center" /> [Windows Agent Arena — Microsoft Research](https://github.com/microsoft/WindowsAgentArena)
- <img src="https://api.iconify.design/lucide/file-text.svg?color=%236366F1" width="14" align="center" /> [Windows Agent Arena paper](https://arxiv.org/abs/2409.08264)
- <img src="https://api.iconify.design/lucide/external-link.svg?color=%236366F1" width="14" align="center" /> [UFO — A UI-Focused Agent for Windows OS Interaction](https://github.com/microsoft/UFO)
- <img src="https://api.iconify.design/lucide/external-link.svg?color=%236366F1" width="14" align="center" /> [OSWorld — Benchmark for Computer-Use Agents](https://os-world.github.io/)

These projects are references for study and evaluation; they are not dependencies of this implementation.

---

## <img src="https://api.iconify.design/lucide/users.svg?color=%236366F1" width="26" height="26" align="center" /> Contribution and code conventions

- Keep modules focused and responsibilities explicit.
- Use type hints and clear docstrings for public interfaces.
- Keep OS-specific behavior inside platform adapters.
- Keep model-provider details behind provider interfaces.
- Use structured, validated model outputs; never execute arbitrary model-generated code.
- Add tests for new behavior and failure cases.
- Document configuration changes and record experiment settings.

---

## <img src="https://api.iconify.design/lucide/scale.svg?color=%236366F1" width="26" height="26" align="center" /> License

No license has been selected yet. Add a `LICENSE` file before publishing or distributing the project so that reuse permissions are clear.

---

<div align="center">

<img src="https://api.iconify.design/lucide/eye.svg?color=%236366F1" width="20" align="center" /> **Observe** &nbsp;·&nbsp;
<img src="https://api.iconify.design/lucide/brain.svg?color=%238B5CF6" width="20" align="center" /> **Reason** &nbsp;·&nbsp;
<img src="https://api.iconify.design/lucide/mouse-pointer-click.svg?color=%230F9D8A" width="20" align="center" /> **Act** &nbsp;·&nbsp;
<img src="https://api.iconify.design/lucide/scan-search.svg?color=%23F59E0B" width="20" align="center" /> **Verify**

**A modular approach to portable, visual computer-use agents.**

</div>
